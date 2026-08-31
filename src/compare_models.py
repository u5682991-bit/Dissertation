"""
LSTM vs Transformer 结果对比分析脚本
- 加载两个模型的预测结果
- 计算对比指标
- 可视化对比
- 找出改善和恶化的样本
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main(
    split: str = "test",
    lstm_dir: str = "outputs/predictions",
    transformer_dir: str = "outputs/transformer/predictions",
) -> None:
    """对比LSTM和Transformer的结果"""
    
    lstm_dir = Path(lstm_dir)
    transformer_dir = Path(transformer_dir)
    
    # 加载预测结果
    lstm_csv = lstm_dir / f"{split}_video_scores.csv"
    transformer_csv = transformer_dir / f"{split}_video_scores.csv"
    
    if not lstm_csv.exists():
        print(f"❌ LSTM结果不存在: {lstm_csv}")
        return
    
    if not transformer_csv.exists():
        print(f"❌ Transformer结果不存在: {transformer_csv}")
        return
    
    df_lstm = pd.read_csv(lstm_csv)
    df_transformer = pd.read_csv(transformer_csv)
    
    # 合并两个数据框
    df_comparison = df_lstm[["video_name", "true_label", "pred_label"]].copy()
    df_comparison = df_comparison.rename(
        columns={"pred_label": "lstm_pred", "true_label": "true_label"}
    )
    df_comparison["transformer_pred"] = df_transformer["pred_label"].values
    df_comparison["lstm_score"] = df_lstm["video_score"].values
    df_comparison["transformer_score"] = df_transformer["video_score"].values
    
    print(f"\n{'='*90}")
    print(f"[对比分析] LSTM vs Transformer ({split.upper()}集)")
    print(f"{'='*90}\n")
    
    # 计算基础指标
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    from sklearn.metrics import confusion_matrix
    
    true_labels = df_comparison["true_label"].values
    
    lstm_pred = df_comparison["lstm_pred"].values
    transformer_pred = df_comparison["transformer_pred"].values
    
    print(f"{'Metric':<15} {'LSTM':<12} {'Transformer':<15} {'差异':<12}")
    print("-" * 60)
    
    metrics_names = ["Accuracy", "Precision", "Recall", "F1"]
    metrics_funcs = [accuracy_score, precision_score, recall_score, f1_score]
    
    lstm_metrics = {}
    transformer_metrics = {}
    
    for name, func in zip(metrics_names, metrics_funcs):
        lstm_val = func(true_labels, lstm_pred, zero_division=0)
        transformer_val = func(true_labels, transformer_pred, zero_division=0)
        diff = transformer_val - lstm_val
        
        lstm_metrics[name] = lstm_val
        transformer_metrics[name] = transformer_val
        
        diff_str = f"{diff:+.4f}" if diff != 0 else "—"
        print(f"{name:<15} {lstm_val:<12.4f} {transformer_val:<15.4f} {diff_str:<12}")
    
    print()
    
    # 混淆矩阵
    print(f"混淆矩阵 (LSTM):")
    tn, fp, fn, tp = confusion_matrix(true_labels, lstm_pred).ravel()
    print(f"  TP={tp:3d}  FP={fp:3d} | Precision={tp/(tp+fp) if tp+fp>0 else 0:.4f}")
    print(f"  FN={fn:3d}  TN={tn:3d} | Recall   ={tp/(tp+fn) if tp+fn>0 else 0:.4f}")
    
    print()
    print(f"混淆矩阵 (Transformer):")
    tn_t, fp_t, fn_t, tp_t = confusion_matrix(true_labels, transformer_pred).ravel()
    print(f"  TP={tp_t:3d}  FP={fp_t:3d} | Precision={tp_t/(tp_t+fp_t) if tp_t+fp_t>0 else 0:.4f}")
    print(f"  FN={fn_t:3d}  TN={tn_t:3d} | Recall   ={tp_t/(tp_t+fn_t) if tp_t+fn_t>0 else 0:.4f}")
    
    print()
    
    # 分类对比
    df_comparison["lstm_correct"] = (df_comparison["lstm_pred"] == df_comparison["true_label"])
    df_comparison["transformer_correct"] = (df_comparison["transformer_pred"] == df_comparison["true_label"])
    df_comparison["improved"] = (~df_comparison["lstm_correct"]) & (df_comparison["transformer_correct"])
    df_comparison["degraded"] = (df_comparison["lstm_correct"]) & (~df_comparison["transformer_correct"])
    df_comparison["same"] = df_comparison["lstm_correct"] == df_comparison["transformer_correct"]
    
    num_improved = df_comparison["improved"].sum()
    num_degraded = df_comparison["degraded"].sum()
    num_same = df_comparison["same"].sum()
    
    print(f"样本级对比:")
    print(f"  改善 (LSTM错 → Transformer对): {num_improved} 个")
    print(f"  恶化 (LSTM对 → Transformer错): {num_degraded} 个")
    print(f"  保持一致: {num_same} 个")
    
    print()
    print(f"{'='*90}\n")
    
    # 详细列表
    if num_improved > 0:
        print(f"📈 改善的样本 (Transformer修正了LSTM的错误):")
        print("-" * 90)
        improved_df = df_comparison[df_comparison["improved"]][
            ["video_name", "true_label", "lstm_pred", "lstm_score", "transformer_pred", "transformer_score"]
        ]
        print(improved_df.to_string(index=False))
        print()
    
    if num_degraded > 0:
        print(f"📉 恶化的样本 (Transformer引入了新错误):")
        print("-" * 90)
        degraded_df = df_comparison[df_comparison["degraded"]][
            ["video_name", "true_label", "lstm_pred", "lstm_score", "transformer_pred", "transformer_score"]
        ]
        print(degraded_df.to_string(index=False))
        print()
    
    # 分数差异分析
    print(f"{'='*90}")
    print(f"[分数分析]")
    print(f"{'='*90}\n")
    
    score_diff = df_comparison["transformer_score"] - df_comparison["lstm_score"]
    
    print(f"异常视频 (true_label=1):")
    anomaly_diff = score_diff[true_labels == 1]
    if len(anomaly_diff) > 0:
        print(f"  平均分数差: {anomaly_diff.mean():+.4f}")
        print(f"  中位数差:  {anomaly_diff.median():+.4f}")
        print(f"  分数提升:  {(anomaly_diff > 0).sum()}/{len(anomaly_diff)}")
    
    print()
    print(f"正常视频 (true_label=0):")
    normal_diff = score_diff[true_labels == 0]
    if len(normal_diff) > 0:
        print(f"  平均分数差: {normal_diff.mean():+.4f}")
        print(f"  中位数差:  {normal_diff.median():+.4f}")
        print(f"  分数降低:  {(normal_diff < 0).sum()}/{len(normal_diff)}")
    
    print()
    print(f"{'='*90}\n")
    
    # 保存对比结果
    output_path = Path(transformer_dir) / f"{split}_vs_lstm_comparison.csv"
    df_comparison.to_csv(output_path, index=False)
    print(f"✓ 对比结果已保存: {output_path}\n")
    
    # 总结
    print(f"{'='*90}")
    print(f"[总结]")
    print(f"{'='*90}\n")
    
    if transformer_metrics["F1"] > lstm_metrics["F1"]:
        improvement = (transformer_metrics["F1"] - lstm_metrics["F1"]) / lstm_metrics["F1"] * 100
        print(f"✅ Transformer 整体性能更优")
        print(f"   F1 提升: {improvement:.1f}%")
        if num_degraded <= num_improved:
            print(f"   且改善数 ({num_improved}) ≥ 恶化数 ({num_degraded})")
            print(f"   建议: 可以考虑切换到Transformer作为生产模型")
    else:
        degradation = (lstm_metrics["F1"] - transformer_metrics["F1"]) / lstm_metrics["F1"] * 100
        print(f"⚠️  LSTM 目前仍然更优")
        print(f"   F1 下降: {degradation:.1f}%")
        print(f"   建议: 调整Transformer参数或尝试更大的模型")
    
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LSTM vs Transformer 对比分析")
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "val", "test"],
        help="数据集分割",
    )
    parser.add_argument(
        "--lstm-dir",
        type=str,
        default="outputs/predictions",
        help="LSTM预测结果目录",
    )
    parser.add_argument(
        "--transformer-dir",
        type=str,
        default="outputs/transformer/predictions",
        help="Transformer预测结果目录",
    )
    
    args = parser.parse_args()
    
    main(
        split=args.split,
        lstm_dir=args.lstm_dir,
        transformer_dir=args.transformer_dir,
    )
