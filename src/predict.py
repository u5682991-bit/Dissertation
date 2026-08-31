from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.modeling import LSTMAttentionAnomalyNet, LSTMAnomalyNet
from src.utils import ensure_dir, load_config
from src.decision_logic import DecisionConfig, decide_video_anomaly, fused_pooling, topk_pooling


def smooth_1d(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) == 0:
        return values
    kernel = np.ones(window, dtype=np.float32) / float(window)
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    padded = np.pad(values, (pad_left, pad_right), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def apply_temperature_scaling(scores: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """应用温度缩放降低模型过度自信度
    
    原理：
    - temperature > 1.0: 分数接近 0.5（更不自信）
    - temperature = 1.0: 无缩放（原始分数）
    - temperature < 1.0: 分数更极端（更自信）
    
    采用公式：score_temp = score ** (1 / temperature)
    - 温度越高，指数越小，分数越平缓
    - 温度越低，指数越大，分数越陡峭
    """
    if temperature <= 0:
        raise ValueError(f"Temperature must be > 0, got {temperature}")
    if temperature == 1.0:
        return scores
    
    exponent = 1.0 / temperature
    return np.power(scores, exponent, dtype=np.float32)


def to_windows(arr: np.ndarray, seq_len: int, input_size: int) -> np.ndarray:
    if arr.shape[0] < seq_len:
        pad_count = seq_len - arr.shape[0]
        pad = np.repeat(arr[-1:, :], pad_count, axis=0) if arr.shape[0] > 0 else np.zeros((seq_len, input_size), dtype=np.float32)
        arr = np.concatenate([arr, pad], axis=0)

    windows = []
    for start in range(0, max(1, arr.shape[0] - seq_len + 1), seq_len):
        end = start + seq_len
        if end > arr.shape[0]:
            chunk = arr[-seq_len:, :]
        else:
            chunk = arr[start:end, :]
        windows.append(chunk)
    return np.stack(windows, axis=0).astype(np.float32)


def resolve_feature_paths(df: pd.DataFrame, output_root: Path) -> pd.DataFrame:
    df = df.copy()
    df["feature_path"] = df["feature_path"].apply(
        lambda p: str(Path(p)) if Path(p).is_absolute() else str(output_root / Path(p))
    )
    return df


def infer_input_size(df: pd.DataFrame, ckpt: dict) -> int:
    if "input_size" in ckpt:
        return int(ckpt["input_size"])
    if "feature_dim" in df.columns and df["feature_dim"].notna().any():
        return int(df["feature_dim"].dropna().iloc[0])
    for fp in df["feature_path"]:
        arr = np.load(fp)["features"]
        if arr.ndim == 2 and arr.shape[1] > 0:
            return int(arr.shape[1])
    raise RuntimeError("Could not infer feature dimension.")


def topk_pooling(scores: np.ndarray, k_percent: float = 0.1) -> float:
    """
    使用 Top-K pooling 计算视频级分数（解决标签噪声问题）
    
    原理：
    - 不使用全部窗口的平均分数（容易被大量正常窗口压低）
    - 而是取最高的 k% 窗口的平均分数
    - 这样异常行为产生的"尖峰"分数更容易被检测出来
    
    参数：
        scores: 窗口级分数数组 (num_windows,)
        k_percent: top-k 的百分比 (0.0-1.0)，默认 10%
    
    返回：
        top-k 平均分数
    """
    if len(scores) == 0:
        return 0.5
    
    k = max(1, int(len(scores) * k_percent))
    top_scores = np.partition(scores, -k)[-k:]
    return float(np.mean(top_scores))


def fused_pooling(
    scores: np.ndarray,
    k_percent: float,
    w_topk: float,
    w_mean: float,
    w_max: float,
) -> float:
    if len(scores) == 0:
        return 0.5

    weight_sum = float(w_topk + w_mean + w_max)
    if weight_sum <= 0:
        w_topk, w_mean, w_max = 0.6, 0.3, 0.1
        weight_sum = 1.0

    w_topk /= weight_sum
    w_mean /= weight_sum
    w_max /= weight_sum

    return float(
        w_topk * topk_pooling(scores, k_percent)
        + w_mean * float(np.mean(scores))
        + w_max * float(np.max(scores))
    )


def max_consecutive_exceed(scores: np.ndarray, threshold: float) -> int:
    best = 0
    curr = 0
    for s in scores:
        if float(s) >= threshold:
            curr += 1
            if curr > best:
                best = curr
        else:
            curr = 0
    return int(best)


def main(
    config_path: str,
    split: str,
    aggregation: str | None = None,
    topk_percent: float | None = None,
    fusion_topk_weight: float | None = None,
    fusion_mean_weight: float | None = None,
    fusion_max_weight: float | None = None,
    window_threshold_enter: float | None = None,
    window_threshold_exit: float | None = None,
    min_consecutive_enter: int | None = None,
    min_consecutive_exit: int | None = None,
    video_threshold: float | None = None,
    short_video_max_windows: int | None = None,
    short_video_threshold: float | None = None,
    short_video_min_consecutive: int | None = None,
    temperature: float | None = None,
    smoothing_alpha: float | None = None,
    feature_index: str | None = None,
    checkpoint: str | None = None,
    prediction_dir: str | None = None,
) -> None:
    cfg = load_config(config_path)
    paths = cfg["paths"]
    tr_cfg = cfg["train"]
    ev_cfg = cfg["eval"]

    output_root = Path(paths["output_root"])
    index_path = Path(feature_index) if feature_index else output_root / "indices" / "feature_index.csv"
    ckpt_path = Path(checkpoint) if checkpoint else output_root / "checkpoints" / "best_lstm.pt"

    if not index_path.exists() or not ckpt_path.exists():
        raise FileNotFoundError(f"Need feature index and checkpoint before prediction: {index_path}, {ckpt_path}")

    df = resolve_feature_paths(pd.read_csv(index_path), output_root)
    run_df = df[df["split"] == split].reset_index(drop=True)
    if len(run_df) == 0:
        raise RuntimeError(f"No rows found for split={split}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device)
    input_size = infer_input_size(df, ckpt)

    model_cls = LSTMAttentionAnomalyNet if ckpt.get("model_type") == "lstm_attention" else LSTMAnomalyNet
    model = model_cls(
        input_size=input_size,
        hidden_size=int(tr_cfg["hidden_size"]),
        num_layers=int(tr_cfg["num_layers"]),
        dropout=float(tr_cfg["dropout"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"[INFO] Feature index: {index_path}")
    print(f"[INFO] Checkpoint: {ckpt_path}")
    print(f"[INFO] Input feature dim: {input_size}")

    seq_len = int(tr_cfg["seq_len"])
    threshold = float(ev_cfg["threshold"])
    smoothing_window = int(ev_cfg["smoothing_window"])
    temp = float(temperature) if temperature is not None else 1.0
    smooth_alpha = float(smoothing_alpha) if smoothing_alpha is not None else 1.0

    if aggregation is None:
        aggregation = str(ev_cfg.get("score_aggregation", "fused"))
    aggregation = aggregation.lower()
    if aggregation not in {"fused", "topk", "mean", "max"}:
        raise ValueError(f"Unsupported aggregation mode: {aggregation}")

    if topk_percent is None:
        topk_percent = float(ev_cfg.get("topk_percent", 0.1))

    fusion_cfg = ev_cfg.get("fusion_weights", {})
    if fusion_topk_weight is None:
        fusion_topk_weight = float(fusion_cfg.get("topk", 0.6))
    if fusion_mean_weight is None:
        fusion_mean_weight = float(fusion_cfg.get("mean", 0.3))
    if fusion_max_weight is None:
        fusion_max_weight = float(fusion_cfg.get("max", 0.1))

    # 双阈值迟滞参数
    if window_threshold_enter is None:
        window_threshold_enter = float(ev_cfg.get("window_threshold_enter", threshold))
    if window_threshold_exit is None:
        window_threshold_exit = float(ev_cfg.get("window_threshold_exit", 0.55))
    
    # 进入/退出持续性约束
    if min_consecutive_enter is None:
        min_consecutive_enter = int(ev_cfg.get("min_consecutive_enter", 2))
    min_consecutive_enter = max(1, int(min_consecutive_enter))
    
    if min_consecutive_exit is None:
        min_consecutive_exit = int(ev_cfg.get("min_consecutive_exit", 2))
    min_consecutive_exit = max(1, int(min_consecutive_exit))
    
    # 视频级阈值
    if video_threshold is None:
        video_threshold = float(ev_cfg.get("video_threshold", threshold))

    if short_video_max_windows is None:
        short_video_max_windows = int(ev_cfg.get("short_video_max_windows", 0))
    short_video_max_windows = max(0, int(short_video_max_windows))

    if short_video_threshold is None:
        short_video_threshold = float(ev_cfg.get("short_video_threshold", 0.0))

    if short_video_min_consecutive is None:
        short_video_min_consecutive = int(ev_cfg.get("short_video_min_consecutive", 1))
    short_video_min_consecutive = max(1, int(short_video_min_consecutive))

    print(f"\n使用视频级分数策略: {aggregation}")
    if aggregation == "fused":
        print(
            "融合权重: "
            f"topk={fusion_topk_weight:.3f}, mean={fusion_mean_weight:.3f}, max={fusion_max_weight:.3f}"
        )
    print(f"Top-K 百分比: {topk_percent:.3f}")
    print(f"\n双阈值迟滞:")
    print(f"  进入异常: 窗口分数 >= {window_threshold_enter:.2f}")
    print(f"  退出异常: 窗口分数 < {window_threshold_exit:.2f}")
    print(f"\n持续性约束:")
    print(f"  进入异常: 至少 {min_consecutive_enter} 个连续窗口")
    print(f"  退出异常: 至少 {min_consecutive_exit} 个连续正常窗口")
    print(f"\n视频级阈值: {video_threshold:.2f}")

    if short_video_max_windows > 0:
        print("\nShort-video rescue:")
        print(f"  num_windows <= {short_video_max_windows}")
        print(f"  video_score >= {short_video_threshold:.3f}")
        print(f"  max_consecutive_anomaly >= {short_video_min_consecutive}")

    pred_dir = ensure_dir(Path(prediction_dir) if prediction_dir else output_root / "predictions")

    window_rows = []
    video_rows = []

    with torch.no_grad():
        for _, row in run_df.iterrows():
            fpath = row["feature_path"]
            label = int(row["label"])
            video_path = row["video_path"]
            anomaly_type = str(row.get("anomaly_type", "Anomaly" if label == 1 else "Normal"))
            source_dir = str(row.get("source_dir", Path(video_path).parent.name))
            video_name = str(row.get("video_name", Path(video_path).name))

            arr = np.load(fpath)["features"].astype(np.float32)
            if arr.ndim != 2 or arr.shape[0] == 0:
                probs = np.array([0.5], dtype=np.float32)
            else:
                windows = to_windows(arr, seq_len, input_size)
                x = torch.from_numpy(windows).to(device)
                logits = model(x)
                probs = torch.sigmoid(logits).cpu().numpy().astype(np.float32)

            # 应用温度缩放
            if temp != 1.0:
                probs = apply_temperature_scaling(probs, temp)
            
            # 应用自适应平滑（可调节强度）
            smoothing_window_adj = max(1, int(smoothing_window * smooth_alpha))
            probs_sm = smooth_1d(probs, smoothing_window_adj)
            
            if aggregation == "fused":
                video_score_raw = fused_pooling(
                    probs,
                    topk_percent,
                    fusion_topk_weight,
                    fusion_mean_weight,
                    fusion_max_weight,
                )
                video_score_sm = fused_pooling(
                    probs_sm,
                    topk_percent,
                    fusion_topk_weight,
                    fusion_mean_weight,
                    fusion_max_weight,
                )
            elif aggregation == "topk":
                video_score_raw = topk_pooling(probs, topk_percent)
                video_score_sm = topk_pooling(probs_sm, topk_percent)
            elif aggregation == "max":
                video_score_raw = float(np.max(probs))
                video_score_sm = float(np.max(probs_sm))
            else:
                video_score_raw = float(np.mean(probs))
                video_score_sm = float(np.mean(probs_sm))

            # 使用新的决策逻辑
            decision_cfg = DecisionConfig(
                window_threshold_enter=window_threshold_enter,
                window_threshold_exit=window_threshold_exit,
                min_consecutive_enter=min_consecutive_enter,
                min_consecutive_exit=min_consecutive_exit,
                video_threshold=video_threshold,
                w_topk=fusion_topk_weight,
                w_mean=fusion_mean_weight,
                w_max=fusion_max_weight,
                short_video_max_windows=short_video_max_windows,
                short_video_threshold=short_video_threshold,
                short_video_min_consecutive=short_video_min_consecutive,
            )
            decision = decide_video_anomaly(probs_sm, video_score_sm, decision_cfg)

            video_rows.append(
                {
                    "video_path": video_path,
                    "video_name": video_name,
                    "label": label,
                    "anomaly_type": anomaly_type,
                    "source_dir": source_dir,
                    "score_raw": video_score_raw,
                    "score_smoothed": video_score_sm,
                    "pred_label": decision.pred_label,
                    "aggregation": aggregation,
                    "video_score": decision.video_score,
                    "confidence": decision.confidence,
                    "window_threshold_enter": window_threshold_enter,
                    "window_threshold_exit": window_threshold_exit,
                    "video_threshold": video_threshold,
                    "min_consecutive_enter": min_consecutive_enter,
                    "min_consecutive_exit": min_consecutive_exit,
                    "max_consecutive_anomaly": decision.details['max_consecutive_anomaly'],
                    "base_pred_label": decision.details["base_pred_label"],
                    "short_video_rescue": decision.details["short_video_rescue"],
                    "short_video_max_windows": decision.details["short_video_max_windows"],
                    "short_video_threshold": decision.details["short_video_threshold"],
                    "short_video_min_consecutive": decision.details["short_video_min_consecutive"],
                    "num_windows": int(len(probs)),
                }
            )

            for i, (p, ps) in enumerate(zip(probs, probs_sm)):
                window_rows.append(
                    {
                        "video_path": video_path,
                        "video_name": video_name,
                        "label": label,
                        "anomaly_type": anomaly_type,
                        "source_dir": source_dir,
                        "window_idx": i,
                        "score_raw": float(p),
                        "score_smoothed": float(ps),
                    }
                )

    pd.DataFrame(video_rows).to_csv(pred_dir / f"{split}_video_scores.csv", index=False)
    pd.DataFrame(window_rows).to_csv(pred_dir / f"{split}_window_scores.csv", index=False)
    print(f"[OK] Saved prediction files to: {pred_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--aggregation", type=str, default=None, choices=["fused", "topk", "mean", "max"],
                        help="视频级分数聚合方式，默认读取配置 eval.score_aggregation")
    parser.add_argument("--topk-percent", type=float, default=None,
                        help="Top-K 的百分比，默认读取配置 eval.topk_percent")
    parser.add_argument("--fusion-topk-weight", type=float, default=None,
                        help="融合策略中 topk 权重")
    parser.add_argument("--fusion-mean-weight", type=float, default=None,
                        help="融合策略中 mean 权重")
    parser.add_argument("--fusion-max-weight", type=float, default=None,
                        help="融合策略中 max 权重")
    parser.add_argument("--window-threshold-enter", type=float, default=None,
                        help="进入异常的窗口阈值（较高），默认读取 eval.window_threshold_enter")
    parser.add_argument("--window-threshold-exit", type=float, default=None,
                        help="退出异常的窗口阈值（较低），默认读取 eval.window_threshold_exit")
    parser.add_argument("--min-consecutive-enter", type=int, default=None,
                        help="进入异常所需连续窗口数，默认读取 eval.min_consecutive_enter")
    parser.add_argument("--min-consecutive-exit", type=int, default=None,
                        help="退出异常所需连续正常窗口数，默认读取 eval.min_consecutive_exit")
    parser.add_argument("--video-threshold", type=float, default=None,
                        help="视频级分数阈值，默认读取 eval.video_threshold")
    parser.add_argument("--short-video-max-windows", type=int, default=None)
    parser.add_argument("--short-video-threshold", type=float, default=None)
    parser.add_argument("--short-video-min-consecutive", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None,
                        help="温度缩放因子（>1 降低过度自信），默认 1.0（无缩放）")
    parser.add_argument("--smoothing-alpha", type=float, default=None,
                        help="平滑强度倍数（<1 减弱平滑，>1 增强平滑），默认 1.0（无调整）")
    parser.add_argument("--feature-index", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--prediction-dir", type=str, default=None)
    args = parser.parse_args()
    main(
        args.config,
        args.split,
        aggregation=args.aggregation,
        topk_percent=args.topk_percent,
        fusion_topk_weight=args.fusion_topk_weight,
        fusion_mean_weight=args.fusion_mean_weight,
        fusion_max_weight=args.fusion_max_weight,
        window_threshold_enter=args.window_threshold_enter,
        window_threshold_exit=args.window_threshold_exit,
        min_consecutive_enter=args.min_consecutive_enter,
        min_consecutive_exit=args.min_consecutive_exit,
        video_threshold=args.video_threshold,
        short_video_max_windows=args.short_video_max_windows,
        short_video_threshold=args.short_video_threshold,
        short_video_min_consecutive=args.short_video_min_consecutive,
        temperature=args.temperature,
        smoothing_alpha=args.smoothing_alpha,
        feature_index=args.feature_index,
        checkpoint=args.checkpoint,
        prediction_dir=args.prediction_dir,
    )
