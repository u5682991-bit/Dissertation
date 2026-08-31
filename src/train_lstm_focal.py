from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

from src.modeling import LSTMAnomalyNet
from src.train_lstm import build_loader, evaluate, infer_input_size, resolve_feature_paths
from src.utils import ensure_dir, load_config, set_seed


def focal_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    bce = torch.nn.functional.binary_cross_entropy_with_logits(
        logits,
        targets,
        pos_weight=pos_weight,
        reduction="none",
    )
    probs = torch.sigmoid(logits)
    pt = torch.where(targets >= 0.5, probs, 1.0 - probs)
    focal_weight = torch.pow(1.0 - pt.clamp(1e-6, 1.0 - 1e-6), gamma)
    return (focal_weight * bce).mean()


def main(
    config_path: str,
    feature_index: str | None = None,
    run_dir: str | None = None,
    gamma: float = 2.0,
) -> None:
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
    print(f"[INFO] Focal gamma: {gamma}")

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

    num_anomaly = int((train_df["label"] == 1).sum())
    num_normal = int((train_df["label"] == 0).sum())
    pos_weight_value = num_normal / max(1, num_anomaly)
    pos_weight = torch.tensor(pos_weight_value, device=device)
    print(f"[INFO] Class balance: Normal={num_normal}, Anomaly={num_anomaly}, pos_weight={pos_weight_value:.2f}")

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
        verbose=True,
    )

    run_root = ensure_dir(Path(run_dir) if run_dir else Path(output_root))
    ckpt_dir = ensure_dir(run_root / "checkpoints")
    best_path = ckpt_dir / "best_lstm.pt"

    best_f1 = -1.0
    best_auc = -1.0
    epochs_no_improve = 0
    history: list[dict] = []
    epochs = int(tr_cfg["epochs"])
    threshold = float(ev_cfg["threshold"])
    patience = int(tr_cfg.get("early_stopping_patience", 5))

    print(f"[INFO] Training config: epochs={epochs}, threshold={threshold}, patience={patience}")
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total = 0
        num_batches = len(train_loader)

        print(f"\n{'=' * 60}")
        print(f"Epoch {epoch}/{epochs}")
        print(f"{'=' * 60}")
        sys.stdout.flush()

        for batch_idx, (x, y) in enumerate(train_loader, 1):
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            logits = model(x)
            loss = focal_bce_with_logits(logits, y, pos_weight=pos_weight, gamma=gamma)
            loss.backward()
            optimizer.step()

            bs = x.size(0)
            running_loss += float(loss.item()) * bs
            total += bs

            if batch_idx % 10 == 0 or batch_idx == num_batches:
                progress = batch_idx / max(1, num_batches) * 100.0
                print(f"  Batch [{batch_idx}/{num_batches}] {progress:.1f}% | Loss: {running_loss / max(1, total):.4f}")
                sys.stdout.flush()

        train_loss = running_loss / max(1, total)
        val_metrics = evaluate(model, val_loader, device=device, threshold=threshold)
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "val_auc": val_metrics["auc"],
                "val_f1": val_metrics["f1"],
                "val_precision": val_metrics["precision"],
                "val_recall": val_metrics["recall"],
                "gamma": gamma,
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
                    "loss": "focal_bce",
                    "focal_gamma": gamma,
                },
                best_path,
            )
            print(f"  [BEST] Saved best model (F1={best_f1:.4f})")
        else:
            epochs_no_improve += 1
            print(f"  [WAIT] No improvement for {epochs_no_improve}/{patience} epochs")

        if epochs_no_improve >= patience:
            print(f"[STOP] Early stopping triggered after {epoch} epochs")
            break

    hist_path = ckpt_dir / "train_history.csv"
    pd.DataFrame(history).to_csv(hist_path, index=False)
    print(f"[DONE] Training complete. Best F1={best_f1:.4f}, AUC={best_auc:.4f}")
    print(f"[DONE] Saved checkpoint: {best_path}")
    print(f"[DONE] Saved training history: {hist_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--feature-index", type=str, default=None)
    parser.add_argument("--run-dir", type=str, default=None)
    parser.add_argument("--gamma", type=float, default=2.0)
    args = parser.parse_args()
    main(args.config, feature_index=args.feature_index, run_dir=args.run_dir, gamma=args.gamma)
