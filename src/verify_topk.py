"""
快速验证 Top-K pooling 的效果
使用当前模型，对比 Mean 和 TopK 两种策略
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

from src.modeling import LSTMAnomalyNet
from src.predict import smooth_1d, to_windows, topk_pooling
from src.utils import load_config


def evaluate_strategy(y_true, y_score, strategy_name, threshold=0.5):
    """在给定策略下计算所有指标"""
    y_pred = (y_score >= threshold).astype(int)
    
    if len(np.unique(y_true)) < 2:
        auc = 0.5
    else:
        auc = float(roc_auc_score(y_true, y_score))
    
    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    
    return {
        'strategy': strategy_name,
        'auc': auc,
        'accuracy': acc,
        'f1': f1,
        'precision': prec,
        'recall': rec,
        'tn': int(cm[0, 0]),
        'fp': int(cm[0, 1]),
        'fn': int(cm[1, 0]),
        'tp': int(cm[1, 1]),
    }


def main(config_path: str, split: str) -> None:
    cfg = load_config(config_path)
    paths = cfg["paths"]
    tr_cfg = cfg["train"]
    ev_cfg = cfg["eval"]

    output_root = Path(paths["output_root"])
    index_path = output_root / "indices" / "feature_index.csv"
    ckpt_path = output_root / "checkpoints" / "best_lstm.pt"

    if not index_path.exists() or not ckpt_path.exists():
        raise FileNotFoundError("Need feature_index.csv and best_lstm.pt before prediction.")

    df = pd.read_csv(index_path)
    run_df = df[df["split"] == split].reset_index(drop=True)
    if len(run_df) == 0:
        raise RuntimeError(f"No rows found for split={split}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = LSTMAnomalyNet(
        input_size=512,
        hidden_size=int(tr_cfg["hidden_size"]),
        num_layers=int(tr_cfg["num_layers"]),
        dropout=float(tr_cfg["dropout"]),
    ).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    seq_len = int(tr_cfg["seq_len"])
    threshold = float(ev_cfg["threshold"])
    smoothing_window = int(ev_cfg["smoothing_window"])

    print(f"\n{'='*100}")
    print(f"Top-K Pooling 效果验证 (split={split}, 当前阈值={threshold:.2f})")
    print(f"{'='*100}")

    # 收集预测
    all_labels = []
    mean_scores = []
    topk10_scores = []
    topk20_scores = []

    with torch.no_grad():
        for _, row in run_df.iterrows():
            fpath = row["feature_path"]
            label = int(row["label"])
            all_labels.append(label)

            arr = np.load(fpath)["features"].astype(np.float32)
            if arr.ndim != 2 or arr.shape[0] == 0:
                probs = np.array([0.5], dtype=np.float32)
            else:
                windows = to_windows(arr, seq_len)
                x = torch.from_numpy(windows).to(device)
                logits = model(x)
                probs = torch.sigmoid(logits).cpu().numpy().astype(np.float32)

            probs_sm = smooth_1d(probs, smoothing_window)
            
            # 计算三种策略的分数
            mean_score = float(np.mean(probs_sm))
            topk10_score = topk_pooling(probs_sm, 0.10)
            topk20_score = topk_pooling(probs_sm, 0.20)
            
            mean_scores.append(mean_score)
            topk10_scores.append(topk10_score)
            topk20_scores.append(topk20_score)

    y_true = np.array(all_labels)
    mean_scores = np.array(mean_scores)
    topk10_scores = np.array(topk10_scores)
    topk20_scores = np.array(topk20_scores)

    # 评估三种策略
    results = [
        evaluate_strategy(y_true, mean_scores, "Mean Pooling", threshold),
        evaluate_strategy(y_true, topk10_scores, "TopK 10%", threshold),
        evaluate_strategy(y_true, topk20_scores, "TopK 20%", threshold),
    ]

    results_df = pd.DataFrame(results)

    # 美化输出
    print(f"\n{'策略':<15} | {'AUC':>6} | {'F1':>6} | {'Recall':>7} | {'Precision':>9} | "
          f"{'Acc':>6} | {'TP':>3} | {'FN':>3} | {'FP':>3} | {'TN':>3}")
    print("-" * 100)
    
    for _, row in results_df.iterrows():
        print(f"{row['strategy']:<15} | "
              f"{row['auc']:>6.3f} | "
              f"{row['f1']:>6.3f} | "
              f"{row['recall']:>7.3f} | "
              f"{row['precision']:>9.3f} | "
              f"{row['accuracy']:>6.3f} | "
              f"{row['tp']:>3} | "
              f"{row['fn']:>3} | "
              f"{row['fp']:>3} | "
              f"{row['tn']:>3}")

    print("-" * 100)
    
    # 计算改进
    baseline_recall = results_df.iloc[0]['recall']
    topk10_recall = results_df.iloc[1]['recall']
    topk20_recall = results_df.iloc[2]['recall']
    
    print(f"\n✓ Top-K 10% 相比 Mean：")
    print(f"  Recall: {baseline_recall:.3f} → {topk10_recall:.3f} "
          f"(提升: {(topk10_recall - baseline_recall):.3f})")
    print(f"  F1: {results_df.iloc[0]['f1']:.3f} → {results_df.iloc[1]['f1']:.3f}")
    
    print(f"\n✓ Top-K 20% 相比 Mean：")
    print(f"  Recall: {baseline_recall:.3f} → {topk20_recall:.3f} "
          f"(提升: {(topk20_recall - baseline_recall):.3f})")
    print(f"  F1: {results_df.iloc[0]['f1']:.3f} → {results_df.iloc[2]['f1']:.3f}")
    
    # 保存结果
    results_df.to_csv(output_root / "predictions" / f"{split}_pooling_comparison.csv", index=False)
    
    print(f"\n✓ 详细结果保存到: {output_root / 'predictions' / f'{split}_pooling_comparison.csv'}")
    
    # 推荐
    best_idx = results_df['f1'].idxmax()
    best_strategy = results_df.iloc[best_idx]
    
    print(f"\n💡 推荐：")
    if best_idx == 0:
        print(f"   当前配置下 Mean Pooling 最优（F1={best_strategy['f1']:.3f}）")
    elif best_idx == 1:
        print(f"   建议改用 Top-K 10% Pooling（F1={best_strategy['f1']:.3f}，Recall={best_strategy['recall']:.3f}）")
        print(f"   命令: python -m src.predict --split {split} --use-topk --topk-percent 0.1")
    else:
        print(f"   建议改用 Top-K 20% Pooling（F1={best_strategy['f1']:.3f}，Recall={best_strategy['recall']:.3f}）")
        print(f"   命令: python -m src.predict --split {split} --use-topk --topk-percent 0.2")
    
    print(f"{'='*100}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    args = parser.parse_args()
    main(args.config, args.split)
