"""
阈值扫一遍脚本：对 0.2~0.6 范围的阈值进行 F1/Recall 评估
找到最优阈值，最大化 F1 或达标 Recall 的同时控制 FP
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, fbeta_score, precision_score, recall_score, roc_auc_score

from src.utils import load_config


def evaluate_at_threshold(y_true, y_score, threshold, beta: float = 2.0):
    """在给定阈值下计算所有指标"""
    y_pred = (y_score >= threshold).astype(int)
    
    if len(np.unique(y_true)) < 2:
        auc = 0.5
    else:
        auc = float(roc_auc_score(y_true, y_score))
    
    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    fbeta = float(fbeta_score(y_true, y_pred, beta=beta, zero_division=0))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    
    return {
        'threshold': threshold,
        'auc': auc,
        'accuracy': acc,
        'f1': f1,
        'f_beta': fbeta,
        'precision': prec,
        'recall': rec,
        'tn': int(cm[0, 0]),
        'fp': int(cm[0, 1]),
        'fn': int(cm[1, 0]),
        'tp': int(cm[1, 1]),
    }


def main(config_path: str, split: str, beta: float, start: float, end: float, step: float) -> None:
    cfg = load_config(config_path)
    output_root = Path(cfg["paths"]["output_root"])
    
    pred_file = output_root / "predictions" / f"{split}_video_scores.csv"
    if not pred_file.exists():
        raise FileNotFoundError(f"Prediction file not found: {pred_file}")
    
    df = pd.read_csv(pred_file)
    y_true = df["label"].astype(int).to_numpy()
    y_score = df["score_smoothed"].astype(float).to_numpy()
    
    # 阈值范围默认覆盖更全面区间
    thresholds = np.arange(start, end + 1e-12, step)
    
    results = []
    print("\n" + "="*100)
    print(f"阈值扫描结果 (split={split})")
    if split != "val":
        print("[WARN] 建议仅在 val 集上校准阈值，test 集只用于最终一次报告")
    print("="*100)
    print(f"{'阈值':>6} | {'F1':>6} | {'Fbeta':>6} | {'Recall':>7} | {'Precision':>9} | {'Accuracy':>8} | "
          f"{'TP':>3} | {'FN':>3} | {'FP':>3} | {'TN':>3}")
    print("-"*100)
    
    for threshold in thresholds:
        metrics = evaluate_at_threshold(y_true, y_score, threshold, beta=beta)
        results.append(metrics)
        
        print(f"{metrics['threshold']:>6.2f} | "
              f"{metrics['f1']:>6.3f} | "
              f"{metrics['f_beta']:>6.3f} | "
              f"{metrics['recall']:>7.3f} | "
              f"{metrics['precision']:>9.3f} | "
              f"{metrics['accuracy']:>8.3f} | "
              f"{metrics['tp']:>3} | "
              f"{metrics['fn']:>3} | "
              f"{metrics['fp']:>3} | "
              f"{metrics['tn']:>3}")
    
    print("="*100)
    
    # 找最佳的几个
    results_df = pd.DataFrame(results)
    
    # 按 F1 与 F-beta 分别排序
    best_f1_idx = results_df['f1'].idxmax()
    best_f1_row = results_df.iloc[best_f1_idx]
    best_fbeta_idx = results_df['f_beta'].idxmax()
    best_fbeta_row = results_df.iloc[best_fbeta_idx]
    
    # 按 Recall 排序（且 FP < 原来的）
    best_recall_idx = results_df['recall'].idxmax()
    best_recall_row = results_df.iloc[best_recall_idx]
    
    print(f"\n✓ 最佳 F1 (Threshold={best_f1_row['threshold']:.2f}):")
    print(f"  F1={best_f1_row['f1']:.3f}, Recall={best_f1_row['recall']:.3f}, "
          f"Precision={best_f1_row['precision']:.3f}, FP={best_f1_row['fp']}")
    
    print(f"\n✓ 最大 Recall (Threshold={best_recall_row['threshold']:.2f}):")
    print(f"  Recall={best_recall_row['recall']:.3f}, F1={best_recall_row['f1']:.3f}, "
          f"Precision={best_recall_row['precision']:.3f}, FP={best_recall_row['fp']}")

    print(f"\n✓ 最佳 F{beta:.1f} (Threshold={best_fbeta_row['threshold']:.2f}):")
    print(f"  F{beta:.1f}={best_fbeta_row['f_beta']:.3f}, Recall={best_fbeta_row['recall']:.3f}, "
          f"Precision={best_fbeta_row['precision']:.3f}, FP={best_fbeta_row['fp']}")
    
    # 保存结果
    out_file = output_root / "predictions" / f"{split}_threshold_sweep.csv"
    results_df.to_csv(out_file, index=False)
    print(f"\n✓ 详细结果保存到: {out_file}")
    
    print(f"\n💡 建议:")
    print(f"   1. 若追求 F1 最大，使用阈值 {best_f1_row['threshold']:.2f}")
    print(f"   2. 若优先召回，推荐优先参考 F{beta:.1f} 最优阈值 {best_fbeta_row['threshold']:.2f}")
    print(f"   3. test 集仅用于最终固定阈值后的单次报告")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    parser.add_argument("--beta", type=float, default=2.0, help="F-beta 的 beta，默认 2.0")
    parser.add_argument("--start", type=float, default=0.10, help="阈值扫描起点")
    parser.add_argument("--end", type=float, default=0.95, help="阈值扫描终点")
    parser.add_argument("--step", type=float, default=0.05, help="阈值扫描步长")
    args = parser.parse_args()
    main(args.config, args.split, beta=args.beta, start=args.start, end=args.end, step=args.step)
