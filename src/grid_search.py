"""
高级网格搜索：融合权重 + 双阈值联合优化
目标：Recall >= 目标值（默认 0.75），同时最小化 FP 或最大化 F2
"""
from __future__ import annotations

import argparse
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    confusion_matrix, f1_score, fbeta_score, 
    precision_score, recall_score, roc_auc_score
)
from tqdm import tqdm

from src.modeling import LSTMAttentionAnomalyNet, LSTMAnomalyNet
from src.utils import ensure_dir, load_config, set_seed
from src.decision_logic import (
    DecisionConfig, decide_video_anomaly,
    fused_pooling, topk_pooling
)


def smooth_1d(values: np.ndarray, window: int) -> np.ndarray:
    """1D 平滑"""
    if window <= 1 or len(values) == 0:
        return values
    kernel = np.ones(window, dtype=np.float32) / float(window)
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    padded = np.pad(values, (pad_left, pad_right), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def to_windows(arr: np.ndarray, seq_len: int, input_size: int) -> np.ndarray:
    """转为窗口格式"""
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


def compute_video_score(
    window_scores: np.ndarray,
    aggregation: str,
    topk_percent: float,
    w_topk: float,
    w_mean: float,
    w_max: float,
) -> float:
    """计算视频级分数"""
    if len(window_scores) == 0:
        return 0.5
    
    if aggregation == "fused":
        return fused_pooling(window_scores, topk_percent, w_topk, w_mean, w_max)
    elif aggregation == "topk":
        return topk_pooling(window_scores, topk_percent)
    elif aggregation == "max":
        return float(np.max(window_scores))
    else:
        return float(np.mean(window_scores))


def evaluate_config(
    window_scores_list: list[np.ndarray],
    labels_list: list[int],
    config: DecisionConfig,
    aggregation: str,
    topk_percent: float,
) -> dict:
    """评估单个配置"""
    preds = []
    
    for window_scores, label in zip(window_scores_list, labels_list):
        video_score = compute_video_score(
            window_scores,
            aggregation,
            topk_percent,
            config.w_topk,
            config.w_mean,
            config.w_max,
        )
        decision = decide_video_anomaly(window_scores, video_score, config)
        preds.append(decision.pred_label)
    
    preds = np.array(preds)
    labels = np.array(labels_list)
    
    # 计算指标
    if len(np.unique(labels)) < 2:
        auc = 0.5
    else:
        auc = roc_auc_score(labels, preds)
    
    prec = float(precision_score(labels, preds, zero_division=0))
    rec = float(recall_score(labels, preds, zero_division=0))
    f1 = float(f1_score(labels, preds, zero_division=0))
    fbeta = float(fbeta_score(labels, preds, beta=2.0, zero_division=0))
    
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    
    return {
        'auc': auc,
        'precision': prec,
        'recall': rec,
        'f1': f1,
        'fbeta': fbeta,
        'tp': int(tp),
        'fp': int(fp),
        'fn': int(fn),
        'tn': int(tn),
    }


def main(
    config_path: str,
    split: str = "val",
    target_recall: float = 0.75,
    feature_index: str | None = None,
    checkpoint: str | None = None,
    output_dir: str | None = None,
) -> None:
    cfg = load_config(config_path)
    set_seed(int(cfg["seed"]))
    
    paths = cfg["paths"]
    tr_cfg = cfg["train"]
    ev_cfg = cfg["eval"]
    
    output_root = Path(paths["output_root"])
    index_path = Path(feature_index) if feature_index else output_root / "indices" / "feature_index.csv"
    ckpt_path = Path(checkpoint) if checkpoint else output_root / "checkpoints" / "best_lstm.pt"
    
    if not index_path.exists() or not ckpt_path.exists():
        raise FileNotFoundError(f"Need feature index and checkpoint before grid search: {index_path}, {ckpt_path}")
    
    df = resolve_feature_paths(pd.read_csv(index_path), output_root)
    val_df = df[df["split"] == split].reset_index(drop=True)
    if len(val_df) == 0:
        raise RuntimeError(f"No rows found for split={split}")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔧 Using device: {device}")
    
    ckpt = torch.load(ckpt_path, map_location=device)
    input_size = infer_input_size(df, ckpt)
    print(f"Feature index: {index_path}")
    print(f"Checkpoint: {ckpt_path}")
    print(f"Input feature dim: {input_size}")
    
    model_cls = LSTMAttentionAnomalyNet if ckpt.get("model_type") == "lstm_attention" else LSTMAnomalyNet
    model = model_cls(
        input_size=input_size,
        hidden_size=int(tr_cfg["hidden_size"]),
        num_layers=int(tr_cfg["num_layers"]),
        dropout=float(tr_cfg["dropout"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    
    seq_len = int(tr_cfg["seq_len"])
    smoothing_window = int(ev_cfg["smoothing_window"])
    topk_percent = float(ev_cfg.get("topk_percent", 0.1))
    aggregation = str(ev_cfg.get("score_aggregation", "fused"))
    
    print(f"\n📊 Extracting window scores from {len(val_df)} videos...\n")
    
    # 提取所有窗口分数
    window_scores_list = []
    labels_list = []
    
    with torch.no_grad():
        for _, row in tqdm(val_df.iterrows(), total=len(val_df)):
            fpath = row["feature_path"]
            label = int(row["label"])
            
            arr = np.load(fpath)["features"].astype(np.float32)
            if arr.ndim != 2 or arr.shape[0] == 0:
                probs = np.array([0.5], dtype=np.float32)
            else:
                windows = to_windows(arr, seq_len, input_size)
                x = torch.from_numpy(windows).to(device)
                logits = model(x)
                probs = torch.sigmoid(logits).cpu().numpy().astype(np.float32)
            
            probs_sm = smooth_1d(probs, smoothing_window)
            window_scores_list.append(probs_sm)
            labels_list.append(label)
    
    print(f"✅ Extracted {len(window_scores_list)} videos\n")
    
    # 定义搜索空间
    # 融合权重搜索范围
    topk_weights = [0.4, 0.5, 0.6, 0.7]
    mean_weights = [0.2, 0.3, 0.4]
    max_weights = [0.05, 0.1, 0.15]
    
    # 双阈值搜索范围
    window_enter_thresholds = [0.65, 0.70, 0.75]
    window_exit_thresholds = [0.45, 0.50, 0.55]
    video_thresholds = [0.55, 0.60, 0.65]
    
    # 持续性约束
    min_consecutive_enter_list = [1, 2, 3]
    min_consecutive_exit_list = [1, 2]
    
    print("🔍 Grid search parameters:")
    print(f"  Fusion weights (TopK): {topk_weights}")
    print(f"  Fusion weights (Mean): {mean_weights}")
    print(f"  Fusion weights (Max): {max_weights}")
    print(f"  Window enter thresholds: {window_enter_thresholds}")
    print(f"  Window exit thresholds: {window_exit_thresholds}")
    print(f"  Video thresholds: {video_thresholds}")
    print(f"  Min consecutive enter: {min_consecutive_enter_list}")
    print(f"  Min consecutive exit: {min_consecutive_exit_list}")
    print(f"  Target Recall: >= {target_recall:.2f}\n")
    
    # 网格搜索
    results = []
    total_configs = (
        len(topk_weights) * len(mean_weights) * len(max_weights) *
        len(window_enter_thresholds) * len(window_exit_thresholds) *
        len(video_thresholds) * len(min_consecutive_enter_list) *
        len(min_consecutive_exit_list)
    )
    
    print(f"📈 Testing {total_configs} configurations...\n")
    
    pbar = tqdm(total=total_configs, desc="Grid search")
    
    for w_topk in topk_weights:
        for w_mean in mean_weights:
            for w_max in max_weights:
                # 归一化权重
                weight_sum = w_topk + w_mean + w_max
                w_topk_norm = w_topk / weight_sum
                w_mean_norm = w_mean / weight_sum
                w_max_norm = w_max / weight_sum
                
                for w_enter in window_enter_thresholds:
                    for w_exit in window_exit_thresholds:
                        for v_thresh in video_thresholds:
                            for min_cons_enter in min_consecutive_enter_list:
                                for min_cons_exit in min_consecutive_exit_list:
                                    config = DecisionConfig(
                                        window_threshold_enter=w_enter,
                                        window_threshold_exit=w_exit,
                                        min_consecutive_enter=min_cons_enter,
                                        min_consecutive_exit=min_cons_exit,
                                        video_threshold=v_thresh,
                                        w_topk=w_topk_norm,
                                        w_mean=w_mean_norm,
                                        w_max=w_max_norm,
                                    )
                                    
                                    metrics = evaluate_config(
                                        window_scores_list,
                                        labels_list,
                                        config,
                                        aggregation,
                                        topk_percent,
                                    )
                                    
                                    # 检查是否满足 Recall 约束
                                    meets_recall_target = metrics['recall'] >= target_recall
                                    
                                    results.append({
                                        'w_topk': w_topk_norm,
                                        'w_mean': w_mean_norm,
                                        'w_max': w_max_norm,
                                        'window_enter': w_enter,
                                        'window_exit': w_exit,
                                        'video_threshold': v_thresh,
                                        'min_cons_enter': min_cons_enter,
                                        'min_cons_exit': min_cons_exit,
                                        'auc': metrics['auc'],
                                        'precision': metrics['precision'],
                                        'recall': metrics['recall'],
                                        'f1': metrics['f1'],
                                        'fbeta': metrics['fbeta'],
                                        'tp': metrics['tp'],
                                        'fp': metrics['fp'],
                                        'fn': metrics['fn'],
                                        'tn': metrics['tn'],
                                        'meets_target': int(meets_recall_target),
                                    })
                                    
                                    pbar.update(1)
    
    pbar.close()
    
    # 后处理：按约束条件筛选
    results_df = pd.DataFrame(results)
    
    # 满足 Recall 约束的配置
    meets_target_df = results_df[results_df['meets_target'] == 1].copy()
    
    print(f"\n{'='*100}")
    print(f"Grid search completed!")
    print(f"Total configurations tested: {len(results_df)}")
    print(f"Configurations meeting Recall >= {target_recall:.2f}: {len(meets_target_df)}")
    print(f"{'='*100}\n")
    
    if len(meets_target_df) > 0:
        # 在满足 Recall 约束的配置中，找 FP 最少的
        best_constrained = meets_target_df.loc[meets_target_df['fp'].idxmin()]
        
        print(f"🏆 BEST CONFIG (Recall >= {target_recall:.2f}, minimize FP):")
        print(f"  Fusion weights: TopK={best_constrained['w_topk']:.3f}, "
              f"Mean={best_constrained['w_mean']:.3f}, Max={best_constrained['w_max']:.3f}")
        print(f"  Window thresholds: enter={best_constrained['window_enter']:.2f}, "
              f"exit={best_constrained['window_exit']:.2f}")
        print(f"  Video threshold: {best_constrained['video_threshold']:.2f}")
        print(f"  Min consecutive: enter={best_constrained['min_cons_enter']}, "
              f"exit={best_constrained['min_cons_exit']}")
        print(f"  Metrics: Recall={best_constrained['recall']:.3f}, "
              f"Precision={best_constrained['precision']:.3f}, "
              f"F1={best_constrained['f1']:.3f}, F2={best_constrained['fbeta']:.3f}")
        print(f"  Confusion: TP={best_constrained['tp']}, FP={best_constrained['fp']}, "
              f"FN={best_constrained['fn']}, TN={best_constrained['tn']}\n")
    else:
        print(f"⚠️  No configuration meets Recall >= {target_recall:.2f}")
        print(f"   Showing top F2 configurations instead:\n")
        best_f2 = results_df.loc[results_df['fbeta'].idxmax()]
        print(f"🏆 BEST CONFIG (highest F2):")
        print(f"  Fusion weights: TopK={best_f2['w_topk']:.3f}, "
              f"Mean={best_f2['w_mean']:.3f}, Max={best_f2['w_max']:.3f}")
        print(f"  Window thresholds: enter={best_f2['window_enter']:.2f}, "
              f"exit={best_f2['window_exit']:.2f}")
        print(f"  Video threshold: {best_f2['video_threshold']:.2f}")
        print(f"  Min consecutive: enter={best_f2['min_cons_enter']}, "
              f"exit={best_f2['min_cons_exit']}")
        print(f"  Metrics: Recall={best_f2['recall']:.3f}, "
              f"Precision={best_f2['precision']:.3f}, "
              f"F1={best_f2['f1']:.3f}, F2={best_f2['fbeta']:.3f}\n")
    
    # 保存所有结果
    search_dir = ensure_dir(Path(output_dir) if output_dir else output_root / "grid_search")
    results_df.to_csv(search_dir / f"grid_search_results_{split}.csv", index=False)
    
    print(f"✅ Full results saved to: {search_dir / f'grid_search_results_{split}.csv'}")
    
    # 保存 Top-10
    if len(meets_target_df) > 0:
        top10 = meets_target_df.nlargest(10, 'f1')[
            ['w_topk', 'w_mean', 'w_max', 'window_enter', 'window_exit', 
             'video_threshold', 'min_cons_enter', 'min_cons_exit',
             'recall', 'precision', 'f1', 'fbeta', 'fp']
        ]
    else:
        top10 = results_df.nlargest(10, 'fbeta')[
            ['w_topk', 'w_mean', 'w_max', 'window_enter', 'window_exit', 
             'video_threshold', 'min_cons_enter', 'min_cons_exit',
             'recall', 'precision', 'f1', 'fbeta', 'fp']
        ]
    
    print(f"\n📋 Top 10 configurations:\n")
    print(top10.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="融合权重 + 双阈值网格搜索")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    parser.add_argument("--target-recall", type=float, default=0.75,
                        help="目标 Recall（校准约束），默认 0.75")
    parser.add_argument("--feature-index", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()
    main(
        args.config,
        args.split,
        target_recall=args.target_recall,
        feature_index=args.feature_index,
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
    )
