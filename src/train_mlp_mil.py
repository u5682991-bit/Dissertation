from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, fbeta_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from src.utils import ensure_dir, load_config, set_seed


class VideoWindowDataset(Dataset):
    def __init__(self, df: pd.DataFrame, seq_len: int, max_windows: int = 512) -> None:
        self.rows = df.reset_index(drop=True)
        self.seq_len = seq_len
        self.max_windows = max_windows

    def __len__(self) -> int:
        return len(self.rows)

    def _to_window_features(self, arr: np.ndarray) -> np.ndarray:
        if arr.ndim != 2 or arr.shape[0] == 0:
            feature_dim = arr.shape[1] if arr.ndim == 2 and arr.shape[1] > 0 else 1
            return np.zeros((1, feature_dim), dtype=np.float32)

        windows = []
        for start in range(0, arr.shape[0], self.seq_len):
            chunk = arr[start : start + self.seq_len]
            if chunk.shape[0] == 0:
                continue
            windows.append(chunk.mean(axis=0))

        out = np.stack(windows, axis=0).astype(np.float32)
        if out.shape[0] > self.max_windows:
            idx = np.linspace(0, out.shape[0] - 1, self.max_windows, dtype=np.int64)
            out = out[idx]
        return out

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        row = self.rows.iloc[idx]
        arr = np.load(row["feature_path"])["features"].astype(np.float32)
        x = self._to_window_features(arr)
        y = torch.tensor(float(row["label"]), dtype=torch.float32)
        return torch.from_numpy(x), y, str(row["video_path"])


def collate_video_windows(batch):
    xs, ys, paths = zip(*batch)
    max_len = max(x.shape[0] for x in xs)
    feat_dim = xs[0].shape[1]
    padded = torch.zeros((len(xs), max_len, feat_dim), dtype=torch.float32)
    mask = torch.zeros((len(xs), max_len), dtype=torch.bool)

    for i, x in enumerate(xs):
        n = x.shape[0]
        padded[i, :n] = x
        mask[i, :n] = True

    return padded, mask, torch.stack(list(ys)), list(paths)


class MlpMilAnomalyNet(torch.nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 256, dropout: float = 0.4, topk_percent: float = 0.25) -> None:
        super().__init__()
        self.topk_percent = topk_percent
        self.scorer = torch.nn.Sequential(
            torch.nn.LayerNorm(input_size),
            torch.nn.Linear(input_size, hidden_size),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_size, hidden_size // 2),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        instance_logits = self.scorer(x).squeeze(-1)
        instance_logits = instance_logits.masked_fill(~mask, -1e9)

        video_logits = []
        for logits, valid in zip(instance_logits, mask):
            n_valid = int(valid.sum().item())
            k = max(1, int(math.ceil(n_valid * self.topk_percent)))
            video_logits.append(torch.topk(logits[valid], k=k).values.mean())

        return torch.stack(video_logits), instance_logits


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


def compute_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    preds = (scores >= threshold).astype(np.int32)
    if len(np.unique(labels)) < 2:
        auc = 0.5
    else:
        auc = float(roc_auc_score(labels, scores))

    cm = confusion_matrix(labels, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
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


def select_threshold(labels: np.ndarray, scores: np.ndarray, target_recall: float) -> dict:
    rows = []
    for threshold in np.round(np.arange(0.01, 1.0, 0.01), 2):
        metrics = compute_metrics(labels, scores, float(threshold))
        metrics["meets_target"] = int(metrics["recall"] >= target_recall)
        rows.append(metrics)

    df = pd.DataFrame(rows)
    meets = df[df["meets_target"] == 1].copy()
    if len(meets) > 0:
        best = meets.sort_values(
            ["fp", "fn", "f1", "f_beta", "precision"],
            ascending=[True, True, False, False, False],
        ).iloc[0]
    else:
        best = df.sort_values(["f_beta", "f1"], ascending=[False, False]).iloc[0]
    return {"best": best.to_dict(), "sweep": df}


def predict_scores(model: MlpMilAnomalyNet, loader: DataLoader, device: torch.device) -> pd.DataFrame:
    model.eval()
    rows = []
    with torch.no_grad():
        for x, mask, y, paths in loader:
            x = x.to(device)
            mask = mask.to(device)
            logits, instance_logits = model(x, mask)
            scores = torch.sigmoid(logits).cpu().numpy()
            instance_probs = torch.sigmoid(instance_logits.masked_fill(~mask, 0.0)).cpu().numpy()
            lengths = mask.sum(dim=1).cpu().numpy()

            for i, path in enumerate(paths):
                valid_scores = instance_probs[i, : int(lengths[i])]
                rows.append(
                    {
                        "video_path": path,
                        "label": int(y[i].item()),
                        "video_score": float(scores[i]),
                        "num_windows": int(lengths[i]),
                        "max_window_score": float(valid_scores.max()) if len(valid_scores) else 0.0,
                        "mean_window_score": float(valid_scores.mean()) if len(valid_scores) else 0.0,
                    }
                )
    return pd.DataFrame(rows)


def build_loader(df: pd.DataFrame, seq_len: int, batch_size: int, shuffle: bool) -> DataLoader:
    ds = VideoWindowDataset(df, seq_len=seq_len)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0, collate_fn=collate_video_windows)


def main(config_path: str, feature_index: str, run_dir: str, topk_percent: float, target_recall: float) -> None:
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

    batch_size = min(16, int(tr_cfg["batch_size"]))
    seq_len = int(tr_cfg["seq_len"])
    train_loader = build_loader(train_df, seq_len=seq_len, batch_size=batch_size, shuffle=True)
    val_loader = build_loader(val_df, seq_len=seq_len, batch_size=batch_size, shuffle=False)
    test_loader = build_loader(test_df, seq_len=seq_len, batch_size=batch_size, shuffle=False)

    model = MlpMilAnomalyNet(
        input_size=input_size,
        hidden_size=int(tr_cfg["hidden_size"]),
        dropout=max(float(tr_cfg["dropout"]), 0.4),
        topk_percent=topk_percent,
    ).to(device)

    num_anomaly = int((train_df["label"] == 1).sum())
    num_normal = int((train_df["label"] == 0).sum())
    pos_weight = num_normal / max(1, num_anomaly)
    print(f"[INFO] Class balance: Normal={num_normal}, Anomaly={num_anomaly}, pos_weight={pos_weight:.2f}")

    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tr_cfg["learning_rate"]),
        weight_decay=float(tr_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=int(tr_cfg.get("lr_patience", 5)),
        min_lr=1e-6,
    )

    best_f1 = -1.0
    best_row = None
    epochs_no_improve = 0
    patience = int(tr_cfg.get("early_stopping_patience", 8))
    history = []
    best_path = ckpt_dir / "best_mlp_mil.pt"

    for epoch in range(1, int(tr_cfg["epochs"]) + 1):
        model.train()
        total_loss = 0.0
        total_count = 0
        for x, mask, y, _paths in train_loader:
            x = x.to(device)
            mask = mask.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            logits, _ = model(x, mask)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            total_loss += float(loss.item()) * x.size(0)
            total_count += x.size(0)

        train_loss = total_loss / max(1, total_count)
        val_scores_df = predict_scores(model, val_loader, device)
        val_labels = val_scores_df["label"].to_numpy(dtype=np.int32)
        val_scores = val_scores_df["video_score"].to_numpy(dtype=np.float32)
        selected = select_threshold(val_labels, val_scores, target_recall=target_recall)
        val_metrics = selected["best"]
        scheduler.step(val_metrics["f1"])

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_threshold": val_metrics["threshold"],
            "val_auc": val_metrics["auc"],
            "val_f1": val_metrics["f1"],
            "val_f2": val_metrics["f_beta"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_fp": val_metrics["fp"],
            "val_fn": val_metrics["fn"],
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d}: loss={train_loss:.4f} "
            f"val_auc={row['val_auc']:.4f} val_f1={row['val_f1']:.4f} "
            f"val_recall={row['val_recall']:.4f} val_precision={row['val_precision']:.4f} "
            f"val_fp={row['val_fp']} threshold={row['val_threshold']:.2f}"
        )

        if row["val_f1"] > best_f1:
            best_f1 = row["val_f1"]
            best_row = row
            epochs_no_improve = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": cfg,
                    "input_size": input_size,
                    "topk_percent": topk_percent,
                    "feature_index": feature_index,
                    "best_val": row,
                },
                best_path,
            )
            val_scores_df.to_csv(pred_dir / "val_video_scores_best_epoch.csv", index=False)
            selected["sweep"].to_csv(pred_dir / "val_threshold_sweep_best_epoch.csv", index=False)
            print(f"  [BEST] Saved {best_path}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"[STOP] Early stopping after {epoch} epochs")
                break

    pd.DataFrame(history).to_csv(ckpt_dir / "train_history.csv", index=False)
    if best_row is None:
        raise RuntimeError("No best checkpoint was saved.")

    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    threshold = float(best_row["val_threshold"])
    for split_name, loader in [("val", val_loader), ("test", test_loader)]:
        scores_df = predict_scores(model, loader, device)
        labels = scores_df["label"].to_numpy(dtype=np.int32)
        scores = scores_df["video_score"].to_numpy(dtype=np.float32)
        metrics = compute_metrics(labels, scores, threshold)
        scores_df["pred_label"] = (scores >= threshold).astype(np.int32)
        scores_df.to_csv(pred_dir / f"{split_name}_video_scores.csv", index=False)
        pd.DataFrame([{**{"split": split_name, "num_videos": len(scores_df)}, **metrics}]).to_csv(
            pred_dir / f"{split_name}_metrics.csv",
            index=False,
        )
        print(f"[{split_name.upper()}] {metrics}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MLP-MIL anomaly detector on extracted video features")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--feature-index", type=str, required=True)
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--topk-percent", type=float, default=0.25)
    parser.add_argument("--target-recall", type=float, default=0.75)
    args = parser.parse_args()
    main(
        config_path=args.config,
        feature_index=args.feature_index,
        run_dir=args.run_dir,
        topk_percent=args.topk_percent,
        target_recall=args.target_recall,
    )
