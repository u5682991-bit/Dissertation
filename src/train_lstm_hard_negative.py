from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from src.modeling import LSTMAttentionAnomalyNet, LSTMAnomalyNet
from src.utils import ensure_dir, load_config, set_seed


class WeightedSequenceFeatureDataset(Dataset):
    def __init__(
        self,
        feature_paths: list[str],
        labels: list[int],
        seq_len: int,
        sample_weights: list[float] | None = None,
        hard_negative_flags: list[int] | None = None,
    ) -> None:
        self.seq_len = seq_len
        self.samples: list[tuple[np.ndarray, int, float, int, str, int]] = []
        sample_idx = 0

        for fp, y in zip(feature_paths, labels):
            arr = np.load(fp)["features"].astype(np.float32)
            if arr.ndim != 2 or arr.shape[1] == 0:
                continue

            if arr.shape[0] < seq_len:
                pad_count = seq_len - arr.shape[0]
                pad = np.repeat(arr[-1:, :], pad_count, axis=0) if arr.shape[0] > 0 else np.zeros((pad_count, arr.shape[1]), dtype=np.float32)
                arr = np.concatenate([arr, pad], axis=0)

            for start in range(0, max(1, arr.shape[0] - seq_len + 1), seq_len):
                end = start + seq_len
                chunk = arr[-seq_len:, :] if end > arr.shape[0] else arr[start:end, :]
                weight = 1.0 if sample_weights is None else float(sample_weights[sample_idx])
                hard_flag = 0 if hard_negative_flags is None else int(hard_negative_flags[sample_idx])
                self.samples.append((chunk, int(y), weight, hard_flag, fp, int(start)))
                sample_idx += 1

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x, y, weight, hard_flag, _, _ = self.samples[idx]
        return (
            torch.from_numpy(x),
            torch.tensor(float(y), dtype=torch.float32),
            torch.tensor(float(weight), dtype=torch.float32),
            torch.tensor(int(hard_flag), dtype=torch.int64),
        )


def resolve_feature_paths(df: pd.DataFrame, output_root: Path) -> pd.DataFrame:
    df = df.copy()
    df["feature_path"] = df["feature_path"].apply(
        lambda p: str(Path(p)) if Path(p).is_absolute() else str(output_root / Path(p))
    )
    return df


def infer_input_size(df: pd.DataFrame, ckpt: dict | None = None) -> int:
    if ckpt is not None and "input_size" in ckpt:
        return int(ckpt["input_size"])
    if "feature_dim" in df.columns and df["feature_dim"].notna().any():
        return int(df["feature_dim"].dropna().iloc[0])
    for fp in df["feature_path"]:
        arr = np.load(fp)["features"]
        if arr.ndim == 2 and arr.shape[1] > 0:
            return int(arr.shape[1])
    raise RuntimeError("Could not infer feature dimension.")


def build_scoring_dataset(df: pd.DataFrame, seq_len: int) -> WeightedSequenceFeatureDataset:
    return WeightedSequenceFeatureDataset(
        feature_paths=df["feature_path"].tolist(),
        labels=df["label"].tolist(),
        seq_len=seq_len,
    )


def score_training_windows(
    df: pd.DataFrame,
    cfg: dict,
    checkpoint_path: Path,
    device: torch.device,
    input_size: int,
) -> pd.DataFrame:
    tr_cfg = cfg["train"]
    ckpt = torch.load(checkpoint_path, map_location=device)
    model_cls = LSTMAttentionAnomalyNet if ckpt.get("model_type") == "lstm_attention" else LSTMAnomalyNet
    model = model_cls(
        input_size=input_size,
        hidden_size=int(tr_cfg["hidden_size"]),
        num_layers=int(tr_cfg["num_layers"]),
        dropout=float(tr_cfg["dropout"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    ds = build_scoring_dataset(df, int(tr_cfg["seq_len"]))
    loader = DataLoader(ds, batch_size=int(tr_cfg["batch_size"]), shuffle=False, num_workers=int(tr_cfg["num_workers"]))

    rows = []
    sample_offset = 0
    with torch.no_grad():
        for x, y, _, _ in loader:
            x = x.to(device)
            logits = model(x)
            scores = torch.sigmoid(logits).cpu().numpy()
            labels = y.numpy().astype(int)
            for score, label in zip(scores, labels):
                _, _, _, _, fp, start = ds.samples[sample_offset]
                rows.append(
                    {
                        "sample_idx": sample_offset,
                        "feature_path": fp,
                        "window_start": start,
                        "label": int(label),
                        "source_score": float(score),
                    }
                )
                sample_offset += 1

    return pd.DataFrame(rows)


def build_weighted_dataset(
    df: pd.DataFrame,
    seq_len: int,
    score_df: pd.DataFrame | None = None,
    hard_negative_weight: float = 3.0,
) -> WeightedSequenceFeatureDataset:
    base_ds = build_scoring_dataset(df, seq_len)
    if score_df is None:
        return base_ds

    weights = np.ones(len(base_ds), dtype=np.float32)
    hard_flags = np.zeros(len(base_ds), dtype=np.int64)
    for _, row in score_df.iterrows():
        sample_idx = int(row["sample_idx"])
        if 0 <= sample_idx < len(base_ds) and int(row["is_hard_negative"]) == 1:
            weights[sample_idx] = float(hard_negative_weight)
            hard_flags[sample_idx] = 1

    return WeightedSequenceFeatureDataset(
        feature_paths=df["feature_path"].tolist(),
        labels=df["label"].tolist(),
        seq_len=seq_len,
        sample_weights=weights.tolist(),
        hard_negative_flags=hard_flags.tolist(),
    )


def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device, threshold: float) -> dict:
    model.eval()
    probs = []
    labels = []
    with torch.no_grad():
        for x, y, _, _ in loader:
            x = x.to(device)
            logits = model(x)
            p = torch.sigmoid(logits)
            probs.extend(p.cpu().numpy().tolist())
            labels.extend(y.numpy().tolist())

    probs_np = np.array(probs)
    labels_np = np.array(labels)
    preds_np = (probs_np >= threshold).astype(np.int32)
    auc = 0.5 if len(np.unique(labels_np)) < 2 else float(roc_auc_score(labels_np, probs_np))
    prec, recall, f1, _ = precision_recall_fscore_support(labels_np, preds_np, average="binary", zero_division=0)
    return {
        "auc": auc,
        "f1": float(f1),
        "precision": float(prec),
        "recall": float(recall),
        "n": int(len(labels_np)),
    }


def main(
    config_path: str,
    feature_index: str,
    source_checkpoint: str,
    run_dir: str,
    hard_negative_threshold: float,
    hard_negative_weight: float,
    init_from_source: bool,
    learning_rate_scale: float,
) -> None:
    cfg = load_config(config_path)
    set_seed(int(cfg["seed"]))

    output_root = ensure_dir(cfg["paths"]["output_root"])
    index_path = Path(feature_index)
    source_ckpt_path = Path(source_checkpoint)
    run_root = ensure_dir(run_dir)
    ckpt_dir = ensure_dir(Path(run_root) / "checkpoints")

    if not index_path.exists():
        raise FileNotFoundError(f"feature index not found: {index_path}")
    if not source_ckpt_path.exists():
        raise FileNotFoundError(f"source checkpoint not found: {source_ckpt_path}")

    df = resolve_feature_paths(pd.read_csv(index_path), Path(output_root))
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source_ckpt = torch.load(source_ckpt_path, map_location=device)
    input_size = infer_input_size(df, source_ckpt)
    print(f"[INFO] Device: {device}")
    print(f"[INFO] Feature index: {index_path}")
    print(f"[INFO] Source checkpoint: {source_ckpt_path}")
    print(f"[INFO] Input dim: {input_size}")

    tr_cfg = cfg["train"]
    ev_cfg = cfg["eval"]
    seq_len = int(tr_cfg["seq_len"])

    print("[INFO] Scoring train windows for hard-negative mining...")
    score_df = score_training_windows(train_df, cfg, source_ckpt_path, device, input_size)
    score_df["is_hard_negative"] = (
        (score_df["label"] == 0)
        & (score_df["source_score"] >= float(hard_negative_threshold))
    ).astype(int)
    score_path = Path(run_root) / "hard_negative_train_windows.csv"
    score_df.to_csv(score_path, index=False)

    hard_count = int(score_df["is_hard_negative"].sum())
    normal_count = int((score_df["label"] == 0).sum())
    print(f"[INFO] Train windows: {len(score_df)}")
    print(f"[INFO] Normal windows: {normal_count}")
    print(f"[INFO] Hard negatives: {hard_count} (threshold >= {hard_negative_threshold:.3f}, weight={hard_negative_weight:.2f})")
    if hard_count == 0:
        print("[WARN] No hard negatives selected. This run is equivalent to baseline weighted BCE.")

    train_ds = build_weighted_dataset(train_df, seq_len, score_df, hard_negative_weight)
    val_ds = build_weighted_dataset(val_df, seq_len, None, hard_negative_weight)
    train_loader = DataLoader(train_ds, batch_size=int(tr_cfg["batch_size"]), shuffle=True, num_workers=int(tr_cfg["num_workers"]))
    val_loader = DataLoader(val_ds, batch_size=int(tr_cfg["batch_size"]), shuffle=False, num_workers=int(tr_cfg["num_workers"]))

    model = LSTMAnomalyNet(
        input_size=input_size,
        hidden_size=int(tr_cfg["hidden_size"]),
        num_layers=int(tr_cfg["num_layers"]),
        dropout=float(tr_cfg["dropout"]),
    ).to(device)
    if init_from_source:
        model.load_state_dict(source_ckpt["model_state_dict"])
        print("[INFO] Initialized model from source checkpoint for fine-tuning.")

    num_anomaly = int((train_df["label"] == 1).sum())
    num_normal = int((train_df["label"] == 0).sum())
    pos_weight = num_normal / max(1, num_anomaly)
    print(f"[INFO] Class balance: Normal={num_normal}, Anomaly={num_anomaly}, pos_weight={pos_weight:.2f}")

    criterion = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, device=device),
        reduction="none",
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tr_cfg["learning_rate"]) * float(learning_rate_scale),
        weight_decay=float(tr_cfg["weight_decay"]),
    )
    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=int(tr_cfg.get("lr_patience", 3)),
        min_lr=1e-6,
        verbose=True,
    )

    best_f1 = -1.0
    best_auc = -1.0
    epochs_no_improve = 0
    history = []
    best_path = Path(ckpt_dir) / "best_lstm.pt"
    threshold = float(ev_cfg["threshold"])
    early_stopping_patience = int(tr_cfg.get("early_stopping_patience", 5))

    for epoch in range(1, int(tr_cfg["epochs"]) + 1):
        model.train()
        running_loss = 0.0
        total = 0
        hard_seen = 0

        print(f"\n{'=' * 60}")
        print(f"Epoch {epoch}/{int(tr_cfg['epochs'])}")
        print(f"{'=' * 60}")
        sys.stdout.flush()

        num_batches = len(train_loader)
        for batch_idx, (x, y, weight, hard_flag) in enumerate(train_loader, 1):
            x = x.to(device)
            y = y.to(device)
            weight = weight.to(device)

            optimizer.zero_grad()
            logits = model(x)
            per_sample_loss = criterion(logits, y)
            loss = (per_sample_loss * weight).mean()
            loss.backward()
            optimizer.step()

            bs = x.size(0)
            running_loss += float(loss.item()) * bs
            total += bs
            hard_seen += int(hard_flag.sum().item())

            if batch_idx % 10 == 0 or batch_idx == num_batches:
                current_loss = running_loss / max(1, total)
                progress = (batch_idx / num_batches) * 100
                print(f"  Batch [{batch_idx}/{num_batches}] {progress:.1f}% | Loss: {current_loss:.4f} | hard_seen={hard_seen}")
                sys.stdout.flush()

        train_loss = running_loss / max(1, total)
        val_metrics = evaluate(model, val_loader, device, threshold)
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "val_auc": val_metrics["auc"],
                "val_f1": val_metrics["f1"],
                "val_precision": val_metrics["precision"],
                "val_recall": val_metrics["recall"],
                "hard_negative_threshold": float(hard_negative_threshold),
                "hard_negative_weight": float(hard_negative_weight),
                "hard_negative_count": int(hard_count),
            }
        )

        print(
            f"  Epoch {epoch}: loss={train_loss:.4f} | F1={val_metrics['f1']:.4f} "
            f"| Recall={val_metrics['recall']:.4f} | Precision={val_metrics['precision']:.4f} "
            f"| AUC={val_metrics['auc']:.4f}"
        )

        lr_scheduler.step(val_metrics["f1"])
        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            best_auc = val_metrics["auc"]
            epochs_no_improve = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": cfg,
                    "best_val_f1": best_f1,
                    "best_val_auc": best_auc,
                    "threshold": threshold,
                    "feature_index": str(index_path),
                    "input_size": input_size,
                    "hard_negative_source_checkpoint": str(source_ckpt_path),
                    "hard_negative_threshold": float(hard_negative_threshold),
                    "hard_negative_weight": float(hard_negative_weight),
                    "hard_negative_count": int(hard_count),
                    "init_from_source": bool(init_from_source),
                    "learning_rate_scale": float(learning_rate_scale),
                },
                best_path,
            )
            print(f"  [BEST] Saved best model (F1={best_f1:.4f})")
        else:
            epochs_no_improve += 1
            print(f"  [WAIT] No improvement for {epochs_no_improve}/{early_stopping_patience} epochs")

        if epochs_no_improve >= early_stopping_patience:
            print(f"\n[STOP] Early stopping after {epoch} epochs")
            break

    hist_path = Path(ckpt_dir) / "train_history.csv"
    pd.DataFrame(history).to_csv(hist_path, index=False)
    print(f"\n[DONE] Best F1={best_f1:.4f}, AUC={best_auc:.4f}")
    print(f"[DONE] Saved checkpoint: {best_path}")
    print(f"[DONE] Saved history: {hist_path}")
    print(f"[DONE] Saved hard-negative windows: {score_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train LSTM with hard-negative weighted BCE.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--feature-index", type=str, required=True)
    parser.add_argument("--source-checkpoint", type=str, required=True)
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--hard-negative-threshold", type=float, default=0.85)
    parser.add_argument("--hard-negative-weight", type=float, default=3.0)
    parser.add_argument("--init-from-source", action="store_true")
    parser.add_argument("--learning-rate-scale", type=float, default=1.0)
    args = parser.parse_args()
    main(
        config_path=args.config,
        feature_index=args.feature_index,
        source_checkpoint=args.source_checkpoint,
        run_dir=args.run_dir,
        hard_negative_threshold=args.hard_negative_threshold,
        hard_negative_weight=args.hard_negative_weight,
        init_from_source=args.init_from_source,
        learning_rate_scale=args.learning_rate_scale,
    )
