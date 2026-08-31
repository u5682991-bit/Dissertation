from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, fbeta_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from src.modeling import LSTMAnomalyNet
from src.utils import ensure_dir, load_config, set_seed


class VideoBagDataset(Dataset):
    def __init__(self, df: pd.DataFrame, seq_len: int, max_windows: int = 512) -> None:
        self.rows = df.reset_index(drop=True)
        self.seq_len = seq_len
        self.max_windows = max_windows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows.iloc[idx]
        arr = np.load(row["feature_path"])["features"].astype(np.float32)
        feature_dim = int(row.get("feature_dim", arr.shape[1] if arr.ndim == 2 else 1))

        if arr.ndim != 2 or arr.shape[0] == 0:
            arr = np.zeros((1, feature_dim), dtype=np.float32)

        if arr.shape[0] < self.seq_len:
            pad_count = self.seq_len - arr.shape[0]
            pad = np.repeat(arr[-1:, :], pad_count, axis=0)
            arr = np.concatenate([arr, pad], axis=0)

        windows = []
        for start in range(0, max(1, arr.shape[0] - self.seq_len + 1), self.seq_len):
            end = start + self.seq_len
            if end > arr.shape[0]:
                chunk = arr[-self.seq_len :, :]
            else:
                chunk = arr[start:end, :]
            windows.append(chunk)

        x = np.stack(windows, axis=0).astype(np.float32)
        if x.shape[0] > self.max_windows:
            ids = np.linspace(0, x.shape[0] - 1, self.max_windows, dtype=np.int64)
            x = x[ids]

        return torch.from_numpy(x), torch.tensor(float(row["label"]), dtype=torch.float32), str(row["video_path"])


def collate_bags(batch):
    xs, ys, paths = zip(*batch)
    max_windows = max(x.shape[0] for x in xs)
    seq_len = xs[0].shape[1]
    feature_dim = xs[0].shape[2]
    padded = torch.zeros((len(xs), max_windows, seq_len, feature_dim), dtype=torch.float32)
    mask = torch.zeros((len(xs), max_windows), dtype=torch.bool)
    for i, x in enumerate(xs):
        n = x.shape[0]
        padded[i, :n] = x
        mask[i, :n] = True
    return padded, mask, torch.stack(list(ys)), list(paths)


class BagLSTM(torch.nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, dropout: float, topk_percent: float) -> None:
        super().__init__()
        self.window_model = LSTMAnomalyNet(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.topk_percent = topk_percent

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        bsz, max_windows, seq_len, feat_dim = x.shape
        flat = x.reshape(bsz * max_windows, seq_len, feat_dim)
        flat_logits = self.window_model(flat)
        window_logits = flat_logits.reshape(bsz, max_windows).masked_fill(~mask, -1e9)

        video_logits = []
        for logits, valid in zip(window_logits, mask):
            n_valid = int(valid.sum().item())
            k = max(1, int(math.ceil(n_valid * self.topk_percent)))
            video_logits.append(torch.topk(logits[valid], k=k).values.mean())
        return torch.stack(video_logits), window_logits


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
    raise RuntimeError("Could not infer feature dimension.")


def ranking_loss(video_logits: torch.Tensor, labels: torch.Tensor, margin: float) -> torch.Tensor:
    pos = video_logits[labels > 0.5]
    neg = video_logits[labels <= 0.5]
    if pos.numel() == 0 or neg.numel() == 0:
        return video_logits.new_tensor(0.0)
    return torch.relu(margin - pos[:, None] + neg[None, :]).mean()


def temporal_smoothness_loss(window_logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    probs = torch.sigmoid(window_logits.masked_fill(~mask, 0.0))
    losses = []
    for seq, valid in zip(probs, mask):
        n = int(valid.sum().item())
        if n > 1:
            diff = seq[:n][1:] - seq[:n][:-1]
            losses.append((diff * diff).mean())
    if not losses:
        return window_logits.new_tensor(0.0)
    return torch.stack(losses).mean()


def sparsity_loss(window_logits: torch.Tensor, mask: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    probs = torch.sigmoid(window_logits.masked_fill(~mask, 0.0))
    losses = []
    for seq, valid, label in zip(probs, mask, labels):
        if label > 0.5:
            n = int(valid.sum().item())
            losses.append(seq[:n].mean())
    if not losses:
        return window_logits.new_tensor(0.0)
    return torch.stack(losses).mean()


def metric_dict(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    preds = (scores >= threshold).astype(np.int32)
    auc = 0.5 if len(np.unique(labels)) < 2 else float(roc_auc_score(labels, scores))
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    return {
        "auc": auc,
        "accuracy": float(accuracy_score(labels, preds)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "f_beta": float(fbeta_score(labels, preds, beta=2.0, zero_division=0)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "threshold": float(threshold),
    }


def select_threshold(labels: np.ndarray, scores: np.ndarray, target_recall: float):
    rows = []
    for th in np.round(np.arange(0.01, 1.0, 0.01), 2):
        row = metric_dict(labels, scores, float(th))
        row["meets_target"] = int(row["recall"] >= target_recall)
        rows.append(row)
    df = pd.DataFrame(rows)
    meets = df[df["meets_target"] == 1]
    if len(meets) > 0:
        best = meets.sort_values(["fp", "fn", "f1", "f_beta"], ascending=[True, True, False, False]).iloc[0]
    else:
        best = df.sort_values(["f_beta", "f1"], ascending=[False, False]).iloc[0]
    return best.to_dict(), df


def predict(model: BagLSTM, loader: DataLoader, device: torch.device) -> tuple[pd.DataFrame, pd.DataFrame]:
    model.eval()
    video_rows = []
    window_rows = []
    with torch.no_grad():
        for x, mask, y, paths in loader:
            x, mask = x.to(device), mask.to(device)
            video_logits, window_logits = model(x, mask)
            video_scores = torch.sigmoid(video_logits).cpu().numpy()
            window_scores = torch.sigmoid(window_logits.masked_fill(~mask, 0.0)).cpu().numpy()
            lengths = mask.sum(1).cpu().numpy()
            for i, path in enumerate(paths):
                n = int(lengths[i])
                valid = window_scores[i, :n]
                video_rows.append(
                    {
                        "video_path": path,
                        "label": int(y[i].item()),
                        "video_score": float(video_scores[i]),
                        "num_windows": n,
                        "max_window_score": float(valid.max()) if n else 0.0,
                        "mean_window_score": float(valid.mean()) if n else 0.0,
                    }
                )
                for j in range(n):
                    window_rows.append(
                        {
                            "video_path": path,
                            "label": int(y[i].item()),
                            "window_idx": j,
                            "window_score": float(window_scores[i, j]),
                        }
                    )
    return pd.DataFrame(video_rows), pd.DataFrame(window_rows)


def make_loader(df: pd.DataFrame, seq_len: int, batch_size: int, shuffle: bool, balanced: bool) -> DataLoader:
    ds = VideoBagDataset(df, seq_len=seq_len)
    if balanced:
        labels = df["label"].to_numpy()
        class_counts = np.bincount(labels.astype(int), minlength=2)
        weights = np.array([1.0 / max(1, class_counts[int(label)]) for label in labels], dtype=np.float64)
        sampler = WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)
        return DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=0, collate_fn=collate_bags)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0, collate_fn=collate_bags)


def main(
    config_path: str,
    feature_index: str,
    run_dir: str,
    topk_percent: float,
    target_recall: float,
    ranking_weight: float,
    smoothness_weight: float,
    sparsity_weight: float,
) -> None:
    cfg = load_config(config_path)
    set_seed(int(cfg["seed"]))
    output_root = Path(cfg["paths"]["output_root"])
    tr_cfg = cfg["train"]

    run_root = ensure_dir(run_dir)
    ckpt_dir = ensure_dir(Path(run_root) / "checkpoints")
    pred_dir = ensure_dir(Path(run_root) / "predictions")

    df = resolve_feature_paths(pd.read_csv(feature_index), output_root)
    input_size = infer_input_size(df)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")
    print(f"[INFO] Feature index: {feature_index}")
    print(f"[INFO] Input dim: {input_size}")
    print(f"[INFO] Run dir: {run_root}")
    print(
        f"[INFO] Loss weights: ranking={ranking_weight}, smoothness={smoothness_weight}, "
        f"sparsity={sparsity_weight}, topk={topk_percent}"
    )

    batch_size = min(12, int(tr_cfg["batch_size"]))
    seq_len = int(tr_cfg["seq_len"])
    train_loader = make_loader(train_df, seq_len, batch_size, shuffle=True, balanced=True)
    val_loader = make_loader(val_df, seq_len, batch_size, shuffle=False, balanced=False)
    test_loader = make_loader(test_df, seq_len, batch_size, shuffle=False, balanced=False)

    model = BagLSTM(
        input_size=input_size,
        hidden_size=int(tr_cfg["hidden_size"]),
        num_layers=int(tr_cfg["num_layers"]),
        dropout=float(tr_cfg["dropout"]),
        topk_percent=topk_percent,
    ).to(device)

    num_anomaly = int((train_df["label"] == 1).sum())
    num_normal = int((train_df["label"] == 0).sum())
    pos_weight = num_normal / max(1, num_anomaly)
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(tr_cfg["learning_rate"]), weight_decay=float(tr_cfg["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=4, min_lr=1e-6)

    best_f1 = -1.0
    best_row = None
    no_improve = 0
    best_path = ckpt_dir / "best_lstm_ranking_mil.pt"
    history = []

    for epoch in range(1, int(tr_cfg["epochs"]) + 1):
        model.train()
        total_loss = 0.0
        total_count = 0
        for x, mask, y, _paths in train_loader:
            x, mask, y = x.to(device), mask.to(device), y.to(device)
            optimizer.zero_grad()
            video_logits, window_logits = model(x, mask)
            loss_bce = bce(video_logits, y)
            loss_rank = ranking_loss(video_logits, y, margin=1.0)
            loss_smooth = temporal_smoothness_loss(window_logits, mask)
            loss_sparse = sparsity_loss(window_logits, mask, y)
            loss = loss_bce + ranking_weight * loss_rank + smoothness_weight * loss_smooth + sparsity_weight * loss_sparse
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += float(loss.item()) * x.size(0)
            total_count += x.size(0)

        val_scores, _ = predict(model, val_loader, device)
        labels = val_scores["label"].to_numpy(dtype=np.int32)
        scores = val_scores["video_score"].to_numpy(dtype=np.float32)
        best, sweep = select_threshold(labels, scores, target_recall)
        scheduler.step(best["f1"])

        row = {
            "epoch": epoch,
            "train_loss": total_loss / max(1, total_count),
            "val_threshold": best["threshold"],
            "val_auc": best["auc"],
            "val_f1": best["f1"],
            "val_f2": best["f_beta"],
            "val_precision": best["precision"],
            "val_recall": best["recall"],
            "val_fp": best["fp"],
            "val_fn": best["fn"],
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d}: loss={row['train_loss']:.4f} val_auc={row['val_auc']:.4f} "
            f"val_f1={row['val_f1']:.4f} val_recall={row['val_recall']:.4f} "
            f"val_precision={row['val_precision']:.4f} val_fp={row['val_fp']} threshold={row['val_threshold']:.2f}"
        )

        if row["val_f1"] > best_f1:
            best_f1 = row["val_f1"]
            best_row = row
            no_improve = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": cfg,
                    "input_size": input_size,
                    "topk_percent": topk_percent,
                    "feature_index": feature_index,
                    "best_val": row,
                    "loss_weights": {
                        "ranking": ranking_weight,
                        "smoothness": smoothness_weight,
                        "sparsity": sparsity_weight,
                    },
                },
                best_path,
            )
            val_scores.to_csv(pred_dir / "val_video_scores_best_epoch.csv", index=False)
            sweep.to_csv(pred_dir / "val_threshold_sweep_best_epoch.csv", index=False)
            print(f"  [BEST] Saved {best_path}")
        else:
            no_improve += 1
            if no_improve >= int(tr_cfg.get("early_stopping_patience", 8)):
                print(f"[STOP] Early stopping after {epoch} epochs")
                break

    pd.DataFrame(history).to_csv(ckpt_dir / "train_history.csv", index=False)
    if best_row is None:
        raise RuntimeError("No checkpoint saved.")

    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    threshold = float(best_row["val_threshold"])

    for split_name, loader in [("val", val_loader), ("test", test_loader)]:
        scores_df, windows_df = predict(model, loader, device)
        labels = scores_df["label"].to_numpy(dtype=np.int32)
        scores = scores_df["video_score"].to_numpy(dtype=np.float32)
        result = metric_dict(labels, scores, threshold)
        scores_df["pred_label"] = (scores >= threshold).astype(np.int32)
        scores_df.to_csv(pred_dir / f"{split_name}_video_scores.csv", index=False)
        windows_df.to_csv(pred_dir / f"{split_name}_window_scores.csv", index=False)
        pd.DataFrame([{**{"split": split_name, "num_videos": len(scores_df)}, **result}]).to_csv(
            pred_dir / f"{split_name}_metrics.csv", index=False
        )
        print(f"[{split_name.upper()}] {result}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train LSTM with video-level MIL ranking loss")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--feature-index", type=str, required=True)
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--topk-percent", type=float, default=0.25)
    parser.add_argument("--target-recall", type=float, default=0.75)
    parser.add_argument("--ranking-weight", type=float, default=1.0)
    parser.add_argument("--smoothness-weight", type=float, default=0.001)
    parser.add_argument("--sparsity-weight", type=float, default=0.001)
    args = parser.parse_args()
    main(
        config_path=args.config,
        feature_index=args.feature_index,
        run_dir=args.run_dir,
        topk_percent=args.topk_percent,
        target_recall=args.target_recall,
        ranking_weight=args.ranking_weight,
        smoothness_weight=args.smoothness_weight,
        sparsity_weight=args.sparsity_weight,
    )
