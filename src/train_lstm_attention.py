from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader

from src.modeling import LSTMAttentionAnomalyNet, SequenceFeatureDataset
from src.train_lstm import infer_input_size, resolve_feature_paths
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


def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device, threshold: float) -> dict:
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
    auc = 0.5 if len(np.unique(ys_np)) < 2 else float(roc_auc_score(ys_np, probs_np))
    prec, recall, f1, _ = precision_recall_fscore_support(ys_np, pred_np, average="binary", zero_division=0)
    return {
        "auc": auc,
        "f1": float(f1),
        "precision": float(prec),
        "recall": float(recall),
        "n": int(len(ys_np)),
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
    print("[INFO] Model: LSTM + temporal attention over clip timesteps")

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

    model = LSTMAttentionAnomalyNet(
        input_size=input_size,
        hidden_size=int(tr_cfg["hidden_size"]),
        num_layers=int(tr_cfg["num_layers"]),
        dropout=float(tr_cfg["dropout"]),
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
    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=int(tr_cfg.get("lr_patience", 3)),
        min_lr=1e-6,
    )

    run_root = ensure_dir(Path(run_dir) if run_dir else Path(output_root))
    ckpt_dir = ensure_dir(run_root / "checkpoints")
    best_path = ckpt_dir / "best_lstm_attention.pt"

    history = []
    best_f1 = -1.0
    best_auc = -1.0
    epochs_no_improve = 0
    epochs = int(tr_cfg["epochs"])
    threshold = float(ev_cfg["threshold"])
    early_stopping_patience = int(tr_cfg.get("early_stopping_patience", 5))

    print(
        f"\n[INFO] Training config: epochs={epochs}, threshold={threshold}, "
        f"early_stopping_patience={early_stopping_patience}"
    )

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total = 0
        print(f"\n{'=' * 60}")
        print(f"Epoch {epoch}/{epochs}")
        print(f"{'=' * 60}")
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
            running_loss += float(loss.item()) * bs
            total += bs

            if batch_idx % 10 == 0 or batch_idx == num_batches:
                current_loss = running_loss / max(1, total)
                progress = (batch_idx / num_batches) * 100
                print(f"  Batch [{batch_idx}/{num_batches}] {progress:.1f}% | Loss: {current_loss:.4f}")
                sys.stdout.flush()

        train_loss = running_loss / max(1, total)
        val_metrics = evaluate(model, val_loader, device=device, threshold=threshold)
        row = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "val_auc": val_metrics["auc"],
            "val_f1": val_metrics["f1"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
        }
        history.append(row)
        print(
            f"  Epoch {epoch}: loss={train_loss:.4f} | F1={val_metrics['f1']:.4f} | "
            f"Recall={val_metrics['recall']:.4f} | Precision={val_metrics['precision']:.4f} | "
            f"AUC={val_metrics['auc']:.4f}"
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
                    "model_type": "lstm_attention",
                },
                best_path,
            )
            print(f"  [BEST] Saved best model (F1={best_f1:.4f})")
        else:
            epochs_no_improve += 1
            print(f"  [WAIT] No improvement for {epochs_no_improve}/{early_stopping_patience} epochs")

        if epochs_no_improve >= early_stopping_patience:
            print(f"\n[STOP] Early stopping triggered after {epoch} epochs")
            break

    hist_path = ckpt_dir / "train_history.csv"
    pd.DataFrame(history).to_csv(hist_path, index=False)
    print(f"\n[DONE] Training complete! Best F1={best_f1:.4f}, AUC={best_auc:.4f}")
    print(f"[DONE] Saved checkpoint: {best_path}")
    print(f"[DONE] Saved training history: {hist_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train LSTM with temporal attention over clip timesteps")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--feature-index", type=str, default=None)
    parser.add_argument("--run-dir", type=str, default=None)
    args = parser.parse_args()
    main(args.config, feature_index=args.feature_index, run_dir=args.run_dir)
