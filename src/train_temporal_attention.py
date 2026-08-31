from __future__ import annotations

import argparse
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

    def __getitem__(self, idx: int):
        row = self.rows.iloc[idx]
        arr = np.load(row["feature_path"])["features"].astype(np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0:
            arr = np.zeros((1, int(row.get("feature_dim", 1))), dtype=np.float32)

        windows = []
        for start in range(0, arr.shape[0], self.seq_len):
            chunk = arr[start : start + self.seq_len]
            if chunk.shape[0] > 0:
                windows.append(chunk.mean(axis=0))
        x = np.stack(windows, axis=0).astype(np.float32)

        if x.shape[0] > self.max_windows:
            ids = np.linspace(0, x.shape[0] - 1, self.max_windows, dtype=np.int64)
            x = x[ids]
        return torch.from_numpy(x), torch.tensor(float(row["label"]), dtype=torch.float32), str(row["video_path"])


def collate(batch):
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


class TemporalAttentionNet(torch.nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 1,
        dropout: float = 0.5,
        attention_temperature: float = 1.0,
    ) -> None:
        super().__init__()
        self.attention_temperature = attention_temperature
        self.proj = torch.nn.Sequential(
            torch.nn.LayerNorm(input_size),
            torch.nn.Linear(input_size, hidden_size),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
        )
        self.encoder = torch.nn.LSTM(
            hidden_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        encoded_size = hidden_size * 2
        self.instance_head = torch.nn.Sequential(
            torch.nn.LayerNorm(encoded_size),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(encoded_size, 1),
        )
        self.attention_head = torch.nn.Sequential(
            torch.nn.LayerNorm(encoded_size),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(encoded_size, hidden_size),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden_size, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        h = self.proj(x)
        h, _ = self.encoder(h)
        instance_logits = self.instance_head(h).squeeze(-1)
        attn_logits = self.attention_head(h).squeeze(-1) / self.attention_temperature
        attn_logits = attn_logits.masked_fill(~mask, -1e9)
        attn = torch.softmax(attn_logits, dim=1)
        video_logits = (attn * instance_logits).sum(dim=1)
        return video_logits, instance_logits, attn


def resolve_feature_paths(df: pd.DataFrame, output_root: Path) -> pd.DataFrame:
    df = df.copy()
    df["feature_path"] = df["feature_path"].apply(
        lambda p: str(Path(p)) if Path(p).is_absolute() else str(output_root / Path(p))
    )
    return df


def infer_input_size(df: pd.DataFrame) -> int:
    if "feature_dim" in df.columns and df["feature_dim"].notna().any():
        return int(df["feature_dim"].dropna().iloc[0])
    arr = np.load(df.iloc[0]["feature_path"])["features"]
    return int(arr.shape[1])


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
    for threshold in np.round(np.arange(0.01, 1.0, 0.01), 2):
        row = metric_dict(labels, scores, float(threshold))
        row["meets_target"] = int(row["recall"] >= target_recall)
        rows.append(row)
    df = pd.DataFrame(rows)
    meets = df[df["meets_target"] == 1]
    if len(meets):
        best = meets.sort_values(["fp", "fn", "f1", "f_beta"], ascending=[True, True, False, False]).iloc[0]
    else:
        best = df.sort_values(["f_beta", "f1"], ascending=[False, False]).iloc[0]
    return best.to_dict(), df


def predict(model: TemporalAttentionNet, loader: DataLoader, device: torch.device) -> tuple[pd.DataFrame, pd.DataFrame]:
    model.eval()
    video_rows = []
    attention_rows = []
    with torch.no_grad():
        for x, mask, y, paths in loader:
            x, mask = x.to(device), mask.to(device)
            logits, instance_logits, attn = model(x, mask)
            video_scores = torch.sigmoid(logits).cpu().numpy()
            instance_scores = torch.sigmoid(instance_logits.masked_fill(~mask, 0.0)).cpu().numpy()
            attn_np = attn.masked_fill(~mask, 0.0).cpu().numpy()
            lengths = mask.sum(1).cpu().numpy()
            for i, path in enumerate(paths):
                n = int(lengths[i])
                video_rows.append(
                    {
                        "video_path": path,
                        "label": int(y[i].item()),
                        "video_score": float(video_scores[i]),
                        "num_windows": n,
                        "max_window_score": float(instance_scores[i, :n].max()) if n else 0.0,
                        "max_attention": float(attn_np[i, :n].max()) if n else 0.0,
                    }
                )
                for j in range(n):
                    attention_rows.append(
                        {
                            "video_path": path,
                            "label": int(y[i].item()),
                            "window_idx": j,
                            "window_score": float(instance_scores[i, j]),
                            "attention": float(attn_np[i, j]),
                        }
                    )
    return pd.DataFrame(video_rows), pd.DataFrame(attention_rows)


def loader_for(df: pd.DataFrame, seq_len: int, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(VideoWindowDataset(df, seq_len), batch_size=batch_size, shuffle=shuffle, num_workers=0, collate_fn=collate)


def attention_entropy_loss(attn: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    eps = 1e-8
    valid_attn = attn.masked_fill(~mask, 0.0)
    entropy = -(valid_attn * torch.log(valid_attn + eps)).sum(dim=1)
    denom = torch.log(mask.sum(dim=1).float().clamp_min(2.0))
    return (entropy / denom).mean()


def main(
    config_path: str,
    feature_index: str,
    run_dir: str,
    target_recall: float,
    entropy_weight: float,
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

    batch_size = min(12, int(tr_cfg["batch_size"]))
    seq_len = int(tr_cfg["seq_len"])
    train_loader = loader_for(train_df, seq_len, batch_size, True)
    val_loader = loader_for(val_df, seq_len, batch_size, False)
    test_loader = loader_for(test_df, seq_len, batch_size, False)

    model = TemporalAttentionNet(
        input_size=input_size,
        hidden_size=128,
        num_layers=1,
        dropout=0.5,
        attention_temperature=1.0,
    ).to(device)

    num_anomaly = int((train_df["label"] == 1).sum())
    num_normal = int((train_df["label"] == 0).sum())
    pos_weight = num_normal / max(1, num_anomaly)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(tr_cfg["learning_rate"]), weight_decay=float(tr_cfg["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=4, min_lr=1e-6)

    best_f1 = -1.0
    best_row = None
    no_improve = 0
    history = []
    best_path = ckpt_dir / "best_temporal_attention.pt"

    for epoch in range(1, int(tr_cfg["epochs"]) + 1):
        model.train()
        total_loss = 0.0
        total_count = 0
        for x, mask, y, _paths in train_loader:
            x, mask, y = x.to(device), mask.to(device), y.to(device)
            optimizer.zero_grad()
            logits, _instance_logits, attn = model(x, mask)
            loss = criterion(logits, y)
            if entropy_weight > 0:
                loss = loss + entropy_weight * attention_entropy_loss(attn, mask)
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
                    "feature_index": feature_index,
                    "entropy_weight": entropy_weight,
                    "best_val": row,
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

    for split_name, split_loader in [("val", val_loader), ("test", test_loader)]:
        scores_df, attention_df = predict(model, split_loader, device)
        labels = scores_df["label"].to_numpy(dtype=np.int32)
        scores = scores_df["video_score"].to_numpy(dtype=np.float32)
        result = metric_dict(labels, scores, threshold)
        scores_df["pred_label"] = (scores >= threshold).astype(np.int32)
        scores_df.to_csv(pred_dir / f"{split_name}_video_scores.csv", index=False)
        attention_df.to_csv(pred_dir / f"{split_name}_attention_scores.csv", index=False)
        pd.DataFrame([{**{"split": split_name, "num_videos": len(scores_df)}, **result}]).to_csv(
            pred_dir / f"{split_name}_metrics.csv", index=False
        )
        print(f"[{split_name.upper()}] {result}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train lightweight temporal attention anomaly detector")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--feature-index", type=str, required=True)
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--target-recall", type=float, default=0.75)
    parser.add_argument("--entropy-weight", type=float, default=0.0)
    args = parser.parse_args()
    main(args.config, args.feature_index, args.run_dir, args.target_recall, args.entropy_weight)
