"""
阈值校准脚本：在验证集上扫描阈值和 Top-K 参数，找到最优配置
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, roc_auc_score, precision_recall_fscore_support, confusion_matrix
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.modeling import LSTMAnomalyNet, SequenceFeatureDataset
from src.utils import ensure_dir, load_config, set_seed


def smooth_1d(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) == 0:
        return values
    kernel = np.ones(window, dtype=np.float32) / float(window)
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    padded = np.pad(values, (pad_left, pad_right), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def to_windows(arr: np.ndarray, seq_len: int) -> np.ndarray:
    if arr.shape[0] < seq_len:
        pad_count = seq_len - arr.shape[0]
        pad = np.repeat(arr[-1:, :], pad_count, axis=0) if arr.shape[0] > 0 else np.zeros((seq_len, 512), dtype=np.float32)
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


def topk_pooling(scores: np.ndarray, k_percent: float = 0.1) -> float:
    """使用 Top-K pooling 计算视频级分数"""
    if len(scores) == 0:
        return 0.5
    
    k = max(1, int(len(scores) * k_percent))
    top_scores = np.partition(scores, -k)[-k:]
    return float(np.mean(top_scores))


def mean_pooling(scores: np.ndarray) -> float:
    """使用均值 pooling"""
    if len(scores) == 0:
        return 0.5
    return float(np.mean(scores))


def evaluate_config(
    video_scores: list[float],
    video_labels: list[int],
    threshold: float,
) -> dict:
    """评估给定阈值下的性能"""
    scores_np = np.array(video_scores)
    labels_np = np.array(video_labels)
    preds = (scores_np >= threshold).astype(int)
    
    if len(np.unique(labels_np)) < 2:
        auc = 0.5
    else:
        auc = roc_auc_score(labels_np, scores_np)
    
    prec, recall, f1, _ = precision_recall_fscore_support(labels_np, preds, average='binary', zero_division=0)
    
    tn, fp, fn, tp = confusion_matrix(labels_np, preds).ravel() if len(np.unique(labels_np)) > 1 else (0, 0, 0, 0)
    
    return {
        'threshold': threshold,
        'auc': float(auc),
        'f1': float(f1),
        'precision': float(prec),
        'recall': float(recall),
        'tp': int(tp),
        'fp': int(fp),
        'fn': int(fn),
        'tn': int(tn),
    }


def main(config_path: str, split: str = "val") -> None:
    cfg = load_config(config_path)
    set_seed(int(cfg["seed"]))

    paths = cfg["paths"]
    tr_cfg = cfg["train"]
    ev_cfg = cfg["eval"]

    output_root = Path(paths["output_root"])
    index_path = output_root / "indices" / "feature_index.csv"
    ckpt_path = output_root / "checkpoints" / "best_lstm.pt"

    if not index_path.exists() or not ckpt_path.exists():
        raise FileNotFoundError("Need feature_index.csv and best_lstm.pt before calibration.")

    df = pd.read_csv(index_path)
    val_df = df[df["split"] == split].reset_index(drop=True)
    if len(val_df) == 0:
        raise RuntimeError(f"No rows found for split={split}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔧 Using device: {device}")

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
    smoothing_window = int(ev_cfg["smoothing_window"])
    
    print(f"\n📊 Calibrating on {split} set ({len(val_df)} videos)")
    print(f"   seq_len={seq_len}, smoothing_window={smoothing_window}\n")

    # 第一步：生成窗口级分数
    video_data = []
    with torch.no_grad():
        for _, row in tqdm(val_df.iterrows(), total=len(val_df), desc="Extracting window scores"):
            fpath = row["feature_path"]
            label = int(row["label"])
            video_path = row["video_path"]

            arr = np.load(fpath)["features"].astype(np.float32)
            if arr.ndim != 2 or arr.shape[0] == 0:
                probs = np.array([0.5], dtype=np.float32)
            else:
                windows = to_windows(arr, seq_len)
                x = torch.from_numpy(windows).to(device)
                logits = model(x)
                probs = torch.sigmoid(logits).cpu().numpy().astype(np.float32)

            probs_sm = smooth_1d(probs, smoothing_window)
            
            video_data.append({
                'video_path': video_path,
                'label': label,
                'window_scores': probs,
                'window_scores_smooth': probs_sm,
            })

    print(f"\n✅ Extracted scores for {len(video_data)} videos")

    # 第二步：扫阈值和 Top-K 参数
    thresholds = np.arange(0.3, 0.75, 0.05)  # [0.3, 0.35, ..., 0.7]
    topk_percents = [0.05, 0.10, 0.15, 0.20, 0.30]  # 5%, 10%, 15%, 20%, 30%
    pooling_methods = ['mean', 'topk']
    
    results = []
    
    print(f"\n🔍 Scanning configurations:")
    print(f"   Thresholds: {list(thresholds)}")
    print(f"   Top-K percents: {topk_percents}")
    print(f"   Pooling methods: {pooling_methods}\n")
    
    for method in pooling_methods:
        topk_values = topk_percents if method == 'topk' else [None]
        
        for topk_p in topk_values:
            # 计算视频级分数
            video_scores = []
            video_labels = []
            
            for v_data in video_data:
                probs_sm = v_data['window_scores_smooth']
                
                if method == 'topk':
                    score = topk_pooling(probs_sm, topk_p)
                else:
                    score = mean_pooling(probs_sm)
                
                video_scores.append(score)
                video_labels.append(v_data['label'])
            
            # 扫阈值
            for thresh in thresholds:
                metrics = evaluate_config(video_scores, video_labels, thresh)
                
                if method == 'topk':
                    metrics['method'] = f'TopK({topk_p*100:.0f}%)'
                else:
                    metrics['method'] = 'Mean'
                
                results.append(metrics)
    
    # 转为 DataFrame，按 F1 排序
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('f1', ascending=False).reset_index(drop=True)
    
    # 保存所有结果
    calibration_dir = ensure_dir(output_root / "calibration")
    results_df.to_csv(calibration_dir / f"calibration_results_{split}.csv", index=False)
    
    print("📋 Top-10 configurations (sorted by F1):\n")
    print(results_df[['method', 'threshold', 'f1', 'precision', 'recall', 'tp', 'fp', 'fn', 'tn']].head(10).to_string(index=False))
    
    # 找最优配置（F1 最大）
    best_row = results_df.iloc[0]
    print(f"\n🏆 BEST CONFIGURATION (F1 最大):")
    print(f"   Method: {best_row['method']}")
    print(f"   Threshold: {best_row['threshold']:.2f}")
    print(f"   F1: {best_row['f1']:.4f}")
    print(f"   Precision: {best_row['precision']:.4f}")
    print(f"   Recall: {best_row['recall']:.4f}")
    print(f"   TP={best_row['tp']}, FP={best_row['fp']}, FN={best_row['fn']}, TN={best_row['tn']}")
    
    # 找高 Recall 的配置（Recall >= 0.85）
    high_recall_df = results_df[results_df['recall'] >= 0.85].sort_values('f1', ascending=False)
    if len(high_recall_df) > 0:
        best_recall = high_recall_df.iloc[0]
        print(f"\n📈 BEST HIGH-RECALL CONFIGURATION (Recall >= 85%):")
        print(f"   Method: {best_recall['method']}")
        print(f"   Threshold: {best_recall['threshold']:.2f}")
        print(f"   F1: {best_recall['f1']:.4f}")
        print(f"   Precision: {best_recall['precision']:.4f}")
        print(f"   Recall: {best_recall['recall']:.4f}")
        print(f"   TP={best_recall['tp']}, FP={best_recall['fp']}, FN={best_recall['fn']}, TN={best_recall['tn']}")
    
    print(f"\n✅ Calibration complete! Results saved to: {calibration_dir / f'calibration_results_{split}.csv'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="校准阈值和 Top-K 参数")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    args = parser.parse_args()
    main(args.config, args.split)
