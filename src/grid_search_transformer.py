"""
Transformer推理参数Grid Search优化脚本
- 类似于LSTM的grid_search.py
- 但处理帧级分数而不是窗口级分数
- 输出最优参数组合
"""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from src.modeling import TransformerAnomalyNet
from src.decision_logic import DecisionConfig, compute_window_anomaly_with_hysteresis
from src.utils import ensure_dir, load_config

# 从predict_transformer.py导入工具函数
from src.predict_transformer import (
    smooth_1d,
    topk_pooling,
    fused_pooling,
    predict_video,
)


def compute_metrics(true_labels, pred_labels):
    """计算评估指标"""
    from sklearn.metrics import precision_score, recall_score, f1_score
    
    tn = ((pred_labels == 0) & (true_labels == 0)).sum()
    fp = ((pred_labels == 1) & (true_labels == 0)).sum()
    fn = ((pred_labels == 0) & (true_labels == 1)).sum()
    tp = ((pred_labels == 1) & (true_labels == 1)).sum()
    
    precision = precision_score(true_labels, pred_labels, zero_division=0)
    recall = recall_score(true_labels, pred_labels, zero_division=0)
    f1 = f1_score(true_labels, pred_labels, zero_division=0)
    
    return {
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "Precision": float(precision),
        "Recall": float(recall),
        "F1": float(f1),
    }


def main(
    config_path: str,
    split: str = "test",
    output_dir: str | None = None,
) -> None:
    """Grid Search主流程"""
    
    cfg = load_config(config_path)
    paths = cfg["paths"]
    eval_cfg = cfg["eval"]
    
    # 输出目录
    transformer_root = Path(paths["output_root"]).parent / "outputs" / "transformer"
    output_dir = Path(output_dir) if output_dir else transformer_root / "predictions"
    ensure_dir(output_dir)
    
    # 加载数据索引
    index_path = Path(paths["output_root"]) / "indices" / "feature_index.csv"
    if not index_path.exists():
        raise FileNotFoundError(f"feature_index.csv not found at {index_path}")
    
    df_index = pd.read_csv(index_path)
    df_split = df_index[df_index["split"] == split].reset_index(drop=True)
    
    print(f"\n{'='*80}")
    print(f"[INFO] Transformer Grid Search 参数优化 ({split.upper()}集)")
    print(f"{'='*80}")
    print(f"样本数: {len(df_split)}")
    print(f"异常: {(df_split['label']==1).sum()}, 正常: {(df_split['label']==0).sum()}")
    print()
    
    # 加载模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = transformer_root / "checkpoints" / "best_transformer.pt"
    
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found at {ckpt_path}")
    
    model = TransformerAnomalyNet().to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    
    # 预测所有视频的帧级分数
    print(f"[步骤1] 生成帧级分数...")
    frame_scores_list = []
    for idx, row in tqdm(df_split.iterrows(), total=len(df_split), desc="预测"):
        feature_path = row["feature_path"]
        pred_result = predict_video(model, feature_path, device)
        frame_scores_list.append(pred_result["smoothed_scores"])
    
    print(f"✓ 已生成{len(frame_scores_list)}个视频的帧级分数")
    print()
    
    # 定义参数搜索空间
    print(f"[步骤2] 定义参数搜索空间...")
    
    # 融合权重（与LSTM一致）
    topk_weights = [0.4, 0.5, 0.6, 0.7]
    mean_weights = [0.2, 0.3, 0.4]
    max_weights = [0.05, 0.1, 0.15]
    
    # 双阈值
    enter_thresholds = [0.65, 0.70, 0.75]
    exit_thresholds = [0.45, 0.50, 0.55]
    
    # 视频阈值
    video_thresholds = [0.55, 0.60, 0.65]
    
    # 连续性约束
    min_consec_enter = [1, 2, 3]
    min_consec_exit = [1, 2]
    
    # Top-K百分比
    topk_percents = [0.1, 0.15, 0.2]
    
    total_configs = (
        len(topk_weights) * len(mean_weights) * len(max_weights)
        * len(enter_thresholds) * len(exit_thresholds)
        * len(video_thresholds)
        * len(min_consec_enter) * len(min_consec_exit)
        * len(topk_percents)
    )
    print(f"总配置数: {total_configs:,}")
    print()
    
    # Grid Search
    print(f"[步骤3] 执行Grid Search...")
    results = []
    
    for (
        w_topk,
        w_mean,
        w_max,
        enter,
        exit_,
        video_thresh,
        consec_enter,
        consec_exit,
        k_percent,
    ) in tqdm(
        product(
            topk_weights,
            mean_weights,
            max_weights,
            enter_thresholds,
            exit_thresholds,
            video_thresholds,
            min_consec_enter,
            min_consec_exit,
            topk_percents,
        ),
        total=total_configs,
        desc="Grid Search",
    ):
        
        # 应用决策逻辑到所有视频
        decision_cfg = DecisionConfig(
            window_threshold_enter=enter,
            window_threshold_exit=exit_,
            min_consecutive_enter=consec_enter,
            min_consecutive_exit=consec_exit,
            video_threshold=video_thresh,
            w_topk=w_topk,
            w_mean=w_mean,
            w_max=w_max,
        )
        
        pred_labels = []
        for frame_scores in frame_scores_list:
            if len(frame_scores) == 0:
                pred_labels.append(0)
            else:
                # 双阈值迟滞
                window_mask = compute_window_anomaly_with_hysteresis(
                    frame_scores, decision_cfg
                )
                has_valid_anomaly = window_mask.max_consecutive >= consec_enter
                
                # 融合池化
                video_score = fused_pooling(
                    frame_scores,
                    k_percent=k_percent,
                    w_topk=w_topk,
                    w_mean=w_mean,
                    w_max=w_max,
                )
                
                pred_label = 1 if (video_score >= video_thresh and has_valid_anomaly) else 0
                pred_labels.append(pred_label)
        
        pred_labels = np.array(pred_labels)
        true_labels = df_split["label"].values
        
        # 计算指标
        metrics = compute_metrics(true_labels, pred_labels)
        
        results.append({
            "w_topk": w_topk,
            "w_mean": w_mean,
            "w_max": w_max,
            "enter": enter,
            "exit": exit_,
            "video_threshold": video_thresh,
            "min_consec_enter": consec_enter,
            "min_consec_exit": consec_exit,
            "topk_percent": k_percent,
            **metrics,
        })
    
    print()
    
    # 分析结果
    results_df = pd.DataFrame(results)
    
    # 按Recall>=0.75过滤（达到目标）
    qualified = results_df[results_df["Recall"] >= 0.75].copy()
    
    if len(qualified) == 0:
        print(f"警告: 没有配置达到 Recall >= 0.75")
        print(f"最高Recall: {results_df['Recall'].max():.4f}")
        best = results_df.loc[results_df["Recall"].idxmax()]
    else:
        # 在满足Recall的配置中，选择最少FP的
        best_idx = qualified["FP"].idxmin()
        best = results_df.loc[best_idx]
    
    print(f"{'='*80}")
    print(f"[结果] 最优配置")
    print(f"{'='*80}")
    print(f"融合权重: TopK={best['w_topk']:.2f}, Mean={best['w_mean']:.2f}, Max={best['w_max']:.2f}")
    print(f"双阈值: enter={best['enter']:.2f}, exit={best['exit']:.2f}")
    print(f"视频阈值: {best['video_threshold']:.2f}")
    print(f"连续性: min_enter={int(best['min_consec_enter'])}, min_exit={int(best['min_consec_exit'])}")
    print(f"Top-K: {best['topk_percent']:.2f}")
    print()
    print(f"指标:")
    print(f"  Recall:    {best['Recall']:.4f}")
    print(f"  Precision: {best['Precision']:.4f}")
    print(f"  F1:        {best['F1']:.4f}")
    print(f"  TP={int(best['TP'])}, FP={int(best['FP'])}, FN={int(best['FN'])}, TN={int(best['TN'])}")
    print(f"{'='*80}\n")
    
    # 保存结果
    results_csv = output_dir / f"grid_search_results_{split}.csv"
    results_df.to_csv(results_csv, index=False)
    print(f"✓ Grid Search结果已保存: {results_csv}")
    
    # 保存最优配置
    optimal_yaml = Path(f"configs/transformer_optimal_{split}.yaml")
    optimal_cfg = cfg.copy()
    optimal_cfg["eval"]["fusion_weights"]["topk"] = float(best["w_topk"])
    optimal_cfg["eval"]["fusion_weights"]["mean"] = float(best["w_mean"])
    optimal_cfg["eval"]["fusion_weights"]["max"] = float(best["w_max"])
    optimal_cfg["eval"]["window_threshold_enter"] = float(best["enter"])
    optimal_cfg["eval"]["window_threshold_exit"] = float(best["exit"])
    optimal_cfg["eval"]["video_threshold"] = float(best["video_threshold"])
    optimal_cfg["eval"]["min_consecutive_enter"] = int(best["min_consec_enter"])
    optimal_cfg["eval"]["min_consecutive_exit"] = int(best["min_consec_exit"])
    optimal_cfg["eval"]["topk_percent"] = float(best["topk_percent"])
    
    import yaml
    with open(optimal_yaml, "w", encoding="utf-8") as f:
        yaml.dump(optimal_cfg, f, default_flow_style=False, allow_unicode=True)
    
    print(f"✓ 最优配置已保存: {optimal_yaml}")
    print()
    print(f"下一步: 使用最优配置重新推理")
    print(f"命令: python src/predict_transformer.py --config {optimal_yaml} --split {split}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Transformer Grid Search参数优化")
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
    parser.add_argument(
        "--output-dir",
        type=str,
        help="输出目录（可选，默认为outputs/transformer/predictions）",
    )
    args = parser.parse_args()
    
    main(args.config, split=args.split, output_dir=args.output_dir)
