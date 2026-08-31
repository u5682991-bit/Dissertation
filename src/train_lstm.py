from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, fbeta_score, precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.decision_logic import DecisionConfig, decide_video_anomaly, fused_pooling, topk_pooling
from src.modeling import LSTMAnomalyNet, SequenceFeatureDataset
from src.utils import ensure_dir, load_config, set_seed


def build_loader(df: pd.DataFrame, seq_len: int, batch_size: int, num_workers: int, shuffle: bool) -> DataLoader:
    ds = SequenceFeatureDataset(
        feature_paths=df["feature_path"].tolist(),
        labels=df["label"].tolist(),
        seq_len=seq_len,
    )
    if len(ds) == 0:
        raise RuntimeError("No sequence samples generated. Check feature files.")
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)


def resolve_feature_paths(df: pd.DataFrame, output_root: Path) -> pd.DataFrame:
    df = df.copy()
    df["feature_path"] = df["feature_path"].apply(
        lambda p: str(Path(p)) if Path(p).is_absolute() else str(output_root / Path(p))
    )
    return df


def infer_input_size(df: pd.DataFrame) -> int:
    if "feature_dim" in df.columns and df["feature_dim"].notna().any():
        return int(df["feature_dim"].dropna().iloc[0])
    for fp in df["feature_path"]:
        arr = np.load(fp)["features"]
        if arr.ndim == 2 and arr.shape[1] > 0:
            return int(arr.shape[1])
    raise RuntimeError("Could not infer feature dimension from feature_index.")


def smooth_1d(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) == 0:
        return values
    kernel = np.ones(window, dtype=np.float32) / float(window)
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    padded = np.pad(values, (pad_left, pad_right), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def to_windows(arr: np.ndarray, seq_len: int, input_size: int) -> np.ndarray:
    if arr.shape[0] < seq_len:
        pad_count = seq_len - arr.shape[0]
        pad = (
            np.repeat(arr[-1:, :], pad_count, axis=0)
            if arr.shape[0] > 0
            else np.zeros((seq_len, input_size), dtype=np.float32)
        )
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


def evaluate_window_level(model: torch.nn.Module, loader: DataLoader, device: torch.device, threshold: float) -> dict:
    model.eval()
    probs = []
    ys = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logit = model(x)
            p = torch.sigmoid(logit)
            probs.extend(p.cpu().numpy().tolist())
            ys.extend(y.cpu().numpy().tolist())

    probs_np = np.array(probs)
    ys_np = np.array(ys)
    pred_np = (probs_np >= threshold).astype(np.int32)

    if len(np.unique(ys_np)) < 2:
        auc = 0.5
    else:
        auc = float(roc_auc_score(ys_np, probs_np))
    
    prec, recall, f1, _ = precision_recall_fscore_support(ys_np, pred_np, average='binary', zero_division=0)
    
    return {
        "auc": auc, 
        "f1": float(f1),
        "precision": float(prec),
        "recall": float(recall),
        "n": int(len(ys_np))
    }


def evaluate_video_level(
    model: torch.nn.Module,
    df: pd.DataFrame,
    cfg: dict,
    device: torch.device,
    input_size: int,
) -> dict:
    tr_cfg = cfg["train"]
    ev_cfg = cfg["eval"]
    seq_len = int(tr_cfg["seq_len"])
    smoothing_window = int(ev_cfg.get("smoothing_window", 1))
    aggregation = str(ev_cfg.get("score_aggregation", "fused")).lower()
    topk_percent = float(ev_cfg.get("topk_percent", 0.1))
    fusion_cfg = ev_cfg.get("fusion_weights", {})
    w_topk = float(fusion_cfg.get("topk", 0.6))
    w_mean = float(fusion_cfg.get("mean", 0.3))
    w_max = float(fusion_cfg.get("max", 0.1))
    threshold = float(ev_cfg.get("threshold", 0.5))

    decision_cfg = DecisionConfig(
        window_threshold_enter=float(ev_cfg.get("window_threshold_enter", threshold)),
        window_threshold_exit=float(ev_cfg.get("window_threshold_exit", 0.55)),
        min_consecutive_enter=int(ev_cfg.get("min_consecutive_enter", 2)),
        min_consecutive_exit=int(ev_cfg.get("min_consecutive_exit", 2)),
        video_threshold=float(ev_cfg.get("video_threshold", threshold)),
        w_topk=w_topk,
        w_mean=w_mean,
        w_max=w_max,
        short_video_max_windows=int(ev_cfg.get("short_video_max_windows", 0)),
        short_video_threshold=float(ev_cfg.get("short_video_threshold", 0.0)),
        short_video_min_consecutive=int(ev_cfg.get("short_video_min_consecutive", 1)),
    )

    labels: list[int] = []
    preds: list[int] = []
    scores: list[float] = []
    rows = []

    model.eval()
    with torch.no_grad():
        for _, row in df.iterrows():
            label = int(row["label"])
            arr = np.load(row["feature_path"])["features"].astype(np.float32)
            if arr.ndim != 2 or arr.shape[0] == 0:
                probs = np.array([0.5], dtype=np.float32)
            else:
                windows = to_windows(arr, seq_len, input_size)
                logits = model(torch.from_numpy(windows).to(device))
                probs = torch.sigmoid(logits).cpu().numpy().astype(np.float32)

            probs_sm = smooth_1d(probs, smoothing_window)
            if aggregation == "fused":
                video_score = fused_pooling(probs_sm, topk_percent, w_topk, w_mean, w_max)
            elif aggregation == "topk":
                video_score = topk_pooling(probs_sm, topk_percent)
            elif aggregation == "max":
                video_score = float(np.max(probs_sm))
            elif aggregation == "mean":
                video_score = float(np.mean(probs_sm))
            else:
                raise ValueError(f"Unsupported score_aggregation: {aggregation}")

            decision = decide_video_anomaly(probs_sm, video_score, decision_cfg)
            pred = int(decision.pred_label)
            labels.append(label)
            preds.append(pred)
            scores.append(float(video_score))
            rows.append(
                {
                    "video_path": row.get("video_path", ""),
                    "video_name": row.get("video_name", Path(str(row.get("video_path", ""))).name),
                    "label": label,
                    "anomaly_type": row.get("anomaly_type", "Anomaly" if label == 1 else "Normal"),
                    "video_score": float(video_score),
                    "pred_label": pred,
                    "num_windows": int(len(probs)),
                    "max_consecutive_anomaly": decision.details["max_consecutive_anomaly"],
                    "short_video_rescue": decision.details["short_video_rescue"],
                }
            )

    y_true = np.array(labels, dtype=np.int32)
    y_pred = np.array(preds, dtype=np.int32)
    score_np = np.array(scores, dtype=np.float32)
    auc = 0.5 if len(np.unique(y_true)) < 2 else float(roc_auc_score(y_true, score_np))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        zero_division=0,
    )
    f2 = float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "auc": auc,
        "f1": float(f1),
        "f2": f2,
        "precision": float(precision),
        "recall": float(recall),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "n": int(len(y_true)),
        "rows": rows,
    }


def main(config_path: str, feature_index: str | None = None, run_dir: str | None = None) -> None:
    cfg = load_config(config_path)
    set_seed(int(cfg["seed"]))

    paths = cfg["paths"]
    tr_cfg = cfg["train"]
    ev_cfg = cfg["eval"]

    output_root = ensure_dir(paths["output_root"])
    index_path = Path(feature_index) if feature_index else Path(output_root) / "indices" / "feature_index.csv"
    if not index_path.exists():
        raise FileNotFoundError(f"feature index not found: {index_path}")

    df = resolve_feature_paths(pd.read_csv(index_path), Path(output_root))
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    input_size = infer_input_size(df)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")
    print(f"[INFO] Feature index: {index_path}")
    print(f"[INFO] Input feature dim: {input_size}")

    train_loader = build_loader(
        train_df,
        seq_len=int(tr_cfg["seq_len"]),
        batch_size=int(tr_cfg["batch_size"]),
        num_workers=int(tr_cfg["num_workers"]),
        shuffle=True,
    )
    val_loader = build_loader(
        val_df,
        seq_len=int(tr_cfg["seq_len"]),
        batch_size=int(tr_cfg["batch_size"]),
        num_workers=int(tr_cfg["num_workers"]),
        shuffle=False,
    )

    model = LSTMAnomalyNet(
        input_size=input_size,
        hidden_size=int(tr_cfg["hidden_size"]),
        num_layers=int(tr_cfg["num_layers"]),
        dropout=float(tr_cfg["dropout"]),
    ).to(device)

    # 计算类权重处理不平衡
    num_anomaly = (train_df["label"] == 1).sum()
    num_normal = (train_df["label"] == 0).sum()
    pos_weight = num_normal / max(1, num_anomaly)  # 正常样本数 / 异常样本数
    print(f"[INFO] Class balance: Normal={num_normal}, Anomaly={num_anomaly}, pos_weight={pos_weight:.2f}")
    
    # 使用加权BCE损失
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tr_cfg["learning_rate"]),
        weight_decay=float(tr_cfg["weight_decay"]),
    )
    
    # 学习率调度：当验证指标不改进时降低学习率
    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',  # F1 越大越好
        factor=0.5,
        patience=int(tr_cfg.get("lr_patience", 3)),
        min_lr=1e-6,
        verbose=True
    )
    
    # 早停参数
    early_stopping_patience = int(tr_cfg.get("early_stopping_patience", 5))
    
    run_root = ensure_dir(Path(run_dir) if run_dir else Path(output_root))
    ckpt_dir = ensure_dir(run_root / "checkpoints")
    best_path = ckpt_dir / "best_lstm.pt"

    history = []
    best_score = -1.0
    best_f1 = -1.0
    best_f2 = -1.0
    best_auc = -1.0
    epochs_no_improve = 0
    epochs = int(tr_cfg["epochs"])
    threshold = float(ev_cfg["threshold"])

    print(f"\n[INFO] Training config: epochs={epochs}, threshold={threshold}, early_stopping_patience={early_stopping_patience}")

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total = 0
        
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{epochs}")
        print(f"{'='*60}")
        sys.stdout.flush()

        num_batches = len(train_loader)
        for batch_idx, (x, y) in enumerate(train_loader, 1):
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            logit = model(x)
            loss = criterion(logit, y)
            loss.backward()
            optimizer.step()

            bs = x.size(0)
            running_loss += loss.item() * bs
            total += bs
            
            # 每10个batch或最后一个batch显示进度
            if batch_idx % 10 == 0 or batch_idx == num_batches:
                current_loss = running_loss / max(1, total)
                progress = (batch_idx / num_batches) * 100
                print(f"  Batch [{batch_idx}/{num_batches}] {progress:.1f}% | Loss: {current_loss:.4f}")
                sys.stdout.flush()

        train_loss = running_loss / max(1, total)
        val_window_metrics = evaluate_window_level(model, val_loader, device=device, threshold=threshold)
        val_video_metrics = evaluate_video_level(model, val_df, cfg, device=device, input_size=input_size)
        val_score = float(val_video_metrics["f2"])

        row = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "val_window_auc": val_window_metrics["auc"],
            "val_window_f1": val_window_metrics["f1"],
            "val_window_precision": val_window_metrics["precision"],
            "val_window_recall": val_window_metrics["recall"],
            "val_video_auc": val_video_metrics["auc"],
            "val_video_f1": val_video_metrics["f1"],
            "val_video_f2": val_video_metrics["f2"],
            "val_video_precision": val_video_metrics["precision"],
            "val_video_recall": val_video_metrics["recall"],
            "val_video_tp": val_video_metrics["tp"],
            "val_video_fp": val_video_metrics["fp"],
            "val_video_fn": val_video_metrics["fn"],
            "val_video_tn": val_video_metrics["tn"],
        }
        history.append(row)
        
        # 显示详细指标
        print(
            f"  Epoch {epoch}: loss={train_loss:.4f} | "
            f"video_F2={val_video_metrics['f2']:.4f} | video_F1={val_video_metrics['f1']:.4f} | "
            f"video_Recall={val_video_metrics['recall']:.4f} | video_Precision={val_video_metrics['precision']:.4f} | "
            f"video_AUC={val_video_metrics['auc']:.4f} | "
            f"FP={val_video_metrics['fp']} FN={val_video_metrics['fn']}"
        )
        print(
            f"  Window metrics: F1={val_window_metrics['f1']:.4f} | "
            f"Recall={val_window_metrics['recall']:.4f} | Precision={val_window_metrics['precision']:.4f} | "
            f"AUC={val_window_metrics['auc']:.4f}"
        )

        # 学习率调度
        lr_scheduler.step(val_score)
        
        # 保存最优模型（基于F1）
        if val_score > best_score:
            best_score = val_score
            best_f1 = val_video_metrics["f1"]
            best_f2 = val_video_metrics["f2"]
            best_auc = val_video_metrics["auc"]
            epochs_no_improve = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": cfg,
                    "best_val_f1": best_f1,
                    "best_val_f2": best_f2,
                    "best_val_auc": best_auc,
                    "best_val_video_metrics": {k: v for k, v in val_video_metrics.items() if k != "rows"},
                    "best_val_window_metrics": val_window_metrics,
                    "threshold": threshold,
                    "feature_index": str(index_path),
                    "input_size": input_size,
                    "selection_metric": "video_f2",
                },
                best_path,
            )
            pd.DataFrame(val_video_metrics["rows"]).to_csv(ckpt_dir / "val_video_scores_best_epoch.csv", index=False)
            print(f"  [BEST] Saved best model (video_F2={best_f2:.4f})")
        else:
            epochs_no_improve += 1
            print(f"  [WAIT] No improvement for {epochs_no_improve}/{early_stopping_patience} epochs")
        
        # 早停
        if epochs_no_improve >= early_stopping_patience:
            print(f"\n[STOP] Early stopping triggered after {epoch} epochs (no improvement for {early_stopping_patience} epochs)")
            break

    hist_df = pd.DataFrame(history)
    hist_path = ckpt_dir / "train_history.csv"
    hist_df.to_csv(hist_path, index=False)
    print(f"\n[DONE] Training complete! Best video F2={best_f2:.4f}, F1={best_f1:.4f}, AUC={best_auc:.4f}")
    print(f"[DONE] Saved checkpoint: {best_path}")
    print(f"[DONE] Saved training history: {hist_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--feature-index", type=str, default=None)
    parser.add_argument("--run-dir", type=str, default=None)
    args = parser.parse_args()
    main(args.config, feature_index=args.feature_index, run_dir=args.run_dir)
