"""
Transformer异常检测推理脚本
- 处理可变长序列
- 生成帧级异常分数
- 应用时间平滑、双阈值迟滞、融合池化
- 输出预测结果到 outputs/transformer/predictions/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.modeling import TransformerAnomalyNet
from src.decision_logic import DecisionConfig, compute_window_anomaly_with_hysteresis
from src.utils import ensure_dir, load_config


def smooth_1d(values: np.ndarray, window: int = 5) -> np.ndarray:
    """1D时间平滑（卷积）"""
    if window <= 1 or len(values) == 0:
        return values
    kernel = np.ones(window, dtype=np.float32) / float(window)
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    padded = np.pad(values, (pad_left, pad_right), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def topk_pooling(scores: np.ndarray, k_percent: float = 0.1) -> float:
    """Top-K池化"""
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
    """融合池化：Top-K + Mean + Max"""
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


def predict_video(
    model: torch.nn.Module,
    feature_path: str,
    device: torch.device,
) -> dict:
    """
    对单个视频进行预测
    
    返回：
    {
        "frame_scores": np.ndarray (T,)，帧级原始分数
        "smoothed_scores": np.ndarray (T,)，平滑后分数
        "is_anomaly_frames": np.ndarray (T,)，帧级异常掩码
    }
    """
    # 加载特征
    features = np.load(feature_path)["features"].astype(np.float32)  # (T, 512)
    
    if features.shape[0] == 0:
        return {
            "frame_scores": np.array([]),
            "smoothed_scores": np.array([]),
            "is_anomaly_frames": np.array([]),
            "num_frames": 0,
        }
    
    # 如果序列太长，下采样
    max_len = 512
    original_len = features.shape[0]
    if features.shape[0] > max_len:
        indices = np.linspace(0, features.shape[0] - 1, max_len, dtype=int)
        features = features[indices, :]
    
    # 转为张量
    features_tensor = torch.from_numpy(features).unsqueeze(0).to(device)  # (1, T, 512)
    
    # 模型推理：逐帧预测
    model.eval()
    with torch.no_grad():
        # 对每一帧及之前的所有帧进行滑动窗口推理
        frame_scores = []
        for t in range(1, features_tensor.shape[1] + 1):
            # 使用前t帧的序列进行预测
            input_seq = features_tensor[:, :t, :]  # (1, t, 512)
            logit = model(input_seq)  # (1,)
            score = torch.sigmoid(logit).item()
            frame_scores.append(score)
        
        frame_scores = np.array(frame_scores, dtype=np.float32)
    
    # 时间平滑
    smoothed_scores = smooth_1d(frame_scores, window=5)
    
    return {
        "frame_scores": frame_scores,
        "smoothed_scores": smoothed_scores,
        "original_length": original_len,
        "downsampled_length": features.shape[0],
    }


def main(
    config_path: str,
    split: str = "test",
    w_topk: float | None = None,
    w_mean: float | None = None,
    w_max: float | None = None,
    window_threshold_enter: float | None = None,
    window_threshold_exit: float | None = None,
    min_consecutive_enter: int | None = None,
    min_consecutive_exit: int | None = None,
    video_threshold: float | None = None,
) -> None:
    """
    Transformer推理主流程
    
    参数可通过命令行覆盖配置文件
    """
    
    cfg = load_config(config_path)
    paths = cfg["paths"]
    eval_cfg = cfg["eval"]
    
    # 使用Transformer专用输出目录
    output_root = Path(paths["output_root"]).parent / "outputs" / "transformer"
    ensure_dir(output_root)
    
    # 从配置或参数读取推理参数
    w_topk = w_topk or float(eval_cfg["fusion_weights"]["topk"])
    w_mean = w_mean or float(eval_cfg["fusion_weights"]["mean"])
    w_max = w_max or float(eval_cfg["fusion_weights"]["max"])
    window_threshold_enter = window_threshold_enter or float(eval_cfg["window_threshold_enter"])
    window_threshold_exit = window_threshold_exit or float(eval_cfg["window_threshold_exit"])
    min_consecutive_enter = min_consecutive_enter or int(eval_cfg["min_consecutive_enter"])
    min_consecutive_exit = min_consecutive_exit or int(eval_cfg["min_consecutive_exit"])
    video_threshold = video_threshold or float(eval_cfg["video_threshold"])
    k_percent = float(eval_cfg.get("topk_percent", 0.1))
    
    # 决策配置
    decision_cfg = DecisionConfig(
        window_threshold_enter=window_threshold_enter,
        window_threshold_exit=window_threshold_exit,
        min_consecutive_enter=min_consecutive_enter,
        min_consecutive_exit=min_consecutive_exit,
        video_threshold=video_threshold,
        w_topk=w_topk,
        w_mean=w_mean,
        w_max=w_max,
    )
    
    # 加载数据索引
    index_path = Path(paths["output_root"]) / "indices" / "feature_index.csv"
    if not index_path.exists():
        raise FileNotFoundError(f"feature_index.csv not found at {index_path}")
    
    df_index = pd.read_csv(index_path)
    df_split = df_index[df_index["split"] == split].reset_index(drop=True)
    
    print(f"\n{'='*70}")
    print(f"[INFO] Transformer 推理 ({split.upper()}集)")
    print(f"{'='*70}")
    print(f"样本数: {len(df_split)}")
    print(f"异常: {(df_split['label']==1).sum()}, 正常: {(df_split['label']==0).sum()}")
    print(f"融合权重: TopK={w_topk:.3f}, Mean={w_mean:.3f}, Max={w_max:.3f}")
    print(f"双阈值: enter={window_threshold_enter:.2f}, exit={window_threshold_exit:.2f}")
    print(f"视频阈值: {video_threshold:.2f}")
    print(f"{'='*70}\n")
    
    # 加载模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = output_root / "checkpoints" / "best_transformer.pt"
    
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found at {ckpt_path}")
    
    model = TransformerAnomalyNet().to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    
    print(f"模型已加载: {ckpt_path}\n")
    
    # 推理
    results = []
    
    for idx, row in df_split.iterrows():
        video_name = Path(row["video_path"]).stem
        feature_path = row["feature_path"]
        true_label = int(row["label"])
        
        # 预测
        pred_result = predict_video(model, feature_path, device)
        frame_scores = pred_result["frame_scores"]
        smoothed_scores = pred_result["smoothed_scores"]
        
        if len(smoothed_scores) == 0:
            pred_label = 0
            video_score = 0.0
            confidence = 0.0
        else:
            # 双阈值迟滞（在帧级应用）
            window_mask = compute_window_anomaly_with_hysteresis(
                smoothed_scores,
                decision_cfg,
            )
            is_anomaly = window_mask.is_anomaly
            max_consecutive = window_mask.max_consecutive
            
            # 检查连续性约束
            has_valid_anomaly = max_consecutive >= decision_cfg.min_consecutive_enter
            
            # 融合池化
            video_score = fused_pooling(
                smoothed_scores,
                k_percent=k_percent,
                w_topk=w_topk,
                w_mean=w_mean,
                w_max=w_max,
            )
            
            # 最终决策
            pred_label = 1 if (video_score >= video_threshold and has_valid_anomaly) else 0
            
            # 置信度：基于最大异常得分
            max_score = float(np.max(smoothed_scores))
            confidence = max(0.0, min(1.0, (max_score - 0.5) * 2))  # 规范化到[0,1]
        
        results.append({
            "video_name": video_name,
            "video_path": row["video_path"],
            "true_label": true_label,
            "pred_label": pred_label,
            "video_score": video_score,
            "confidence": confidence,
            "num_frames": pred_result.get("original_length", len(frame_scores)),
        })
        
        status = "✓" if pred_label == true_label else "✗"
        print(f"{status} {video_name:45s} | True={true_label} Pred={pred_label} | "
              f"Score={video_score:.3f} | Conf={confidence:.2f}")
    
    print()
    
    # 计算指标
    results_df = pd.DataFrame(results)
    true_labels = results_df["true_label"].values
    pred_labels = results_df["pred_label"].values
    
    from sklearn.metrics import (
        confusion_matrix,
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
    )
    
    tn, fp, fn, tp = confusion_matrix(true_labels, pred_labels).ravel()
    acc = accuracy_score(true_labels, pred_labels)
    precision = precision_score(true_labels, pred_labels, zero_division=0)
    recall = recall_score(true_labels, pred_labels, zero_division=0)
    f1 = f1_score(true_labels, pred_labels, zero_division=0)
    
    print(f"{'='*70}")
    print(f"[结果] {split.upper()}集评估")
    print(f"{'='*70}")
    print(f"混淆矩阵:")
    print(f"  True Positive:  {tp:3d}  |  False Positive: {fp:3d}")
    print(f"  False Negative: {fn:3d}  |  True Negative:  {tn:3d}")
    print(f"\n指标:")
    print(f"  Accuracy:  {acc:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1:        {f1:.4f}")
    print(f"{'='*70}\n")
    
    # 保存结果
    pred_dir = ensure_dir(output_root / "predictions")
    
    results_csv = pred_dir / f"{split}_video_scores.csv"
    results_df.to_csv(results_csv, index=False)
    print(f"✓ 视频级预测已保存: {results_csv}")
    
    # 保存指标
    metrics_csv = pred_dir / f"{split}_metrics.csv"
    metrics_df = pd.DataFrame({
        "metric": ["accuracy", "precision", "recall", "f1", "TP", "FP", "FN", "TN"],
        "value": [acc, precision, recall, f1, tp, fp, fn, tn],
    })
    metrics_df.to_csv(metrics_csv, index=False)
    print(f"✓ 评估指标已保存: {metrics_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Transformer异常检测推理")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/transformer_config.yaml",
        help="配置文件路径",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "val", "test"],
        help="数据集分割",
    )
    parser.add_argument("--w-topk", type=float, help="TopK融合权重")
    parser.add_argument("--w-mean", type=float, help="Mean融合权重")
    parser.add_argument("--w-max", type=float, help="Max融合权重")
    parser.add_argument("--window-threshold-enter", type=float, help="窗口进入阈值")
    parser.add_argument("--window-threshold-exit", type=float, help="窗口退出阈值")
    parser.add_argument("--min-consecutive-enter", type=int, help="最少连续异常窗口数")
    parser.add_argument("--min-consecutive-exit", type=int, help="最少连续正常窗口数")
    parser.add_argument("--video-threshold", type=float, help="视频级阈值")
    
    args = parser.parse_args()
    
    main(
        config_path=args.config,
        split=args.split,
        w_topk=args.w_topk,
        w_mean=args.w_mean,
        w_max=args.w_max,
        window_threshold_enter=args.window_threshold_enter,
        window_threshold_exit=args.window_threshold_exit,
        min_consecutive_enter=args.min_consecutive_enter,
        min_consecutive_exit=args.min_consecutive_exit,
        video_threshold=args.video_threshold,
    )
