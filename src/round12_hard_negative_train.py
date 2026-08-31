from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.modeling import LSTMAnomalyNet, SequenceFeatureDataset
from src.train_lstm import evaluate_video_level, evaluate_window_level, infer_input_size, resolve_feature_paths
from src.utils import ensure_dir, load_config, set_seed


class WeightedSequenceFeatureDataset(Dataset):
    def __init__(self, feature_paths: list[str], labels: list[int], weights: list[float], seq_len: int) -> None:
        self.samples: list[tuple[np.ndarray, int, float]] = []
        self.seq_len = int(seq_len)
        for fp, label, weight in zip(feature_paths, labels, weights):
            arr = np.load(fp)["features"].astype(np.float32)
            if arr.ndim != 2 or arr.shape[1] == 0:
                continue
            if arr.shape[0] < self.seq_len:
                pad_count = self.seq_len - arr.shape[0]
                pad = np.repeat(arr[-1:, :], pad_count, axis=0) if arr.shape[0] > 0 else np.zeros((pad_count, arr.shape[1]), dtype=np.float32)
                arr = np.concatenate([arr, pad], axis=0)
            for start in range(0, max(1, arr.shape[0] - self.seq_len + 1), self.seq_len):
                end = start + self.seq_len
                chunk = arr[start:end, :] if end <= arr.shape[0] else arr[-self.seq_len :, :]
                self.samples.append((chunk, int(label), float(weight)))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x, y, weight = self.samples[idx]
        return (
            torch.from_numpy(x),
            torch.tensor(float(y), dtype=torch.float32),
            torch.tensor(float(weight), dtype=torch.float32),
        )


def build_weighted_loader(df: pd.DataFrame, seq_len: int, batch_size: int, num_workers: int, shuffle: bool) -> DataLoader:
    ds = WeightedSequenceFeatureDataset(
        feature_paths=df["feature_path"].tolist(),
        labels=df["label"].astype(int).tolist(),
        weights=df["sample_weight"].astype(float).tolist(),
        seq_len=seq_len,
    )
    if len(ds) == 0:
        raise RuntimeError("No sequence samples generated. Check feature files.")
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)


def build_eval_loader(df: pd.DataFrame, seq_len: int, batch_size: int, num_workers: int) -> DataLoader:
    ds = SequenceFeatureDataset(
        feature_paths=df["feature_path"].tolist(),
        labels=df["label"].astype(int).tolist(),
        seq_len=seq_len,
    )
    if len(ds) == 0:
        raise RuntimeError("No validation sequence samples generated. Check feature files.")
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)


def apply_source_aware_rule(scores: pd.DataFrame) -> pd.DataFrame:
    out = scores.copy()
    is_fallback = out["feature_source"].eq("scene_fallback")
    video_threshold = np.where(is_fallback, 0.95, 0.825)
    short_threshold = np.where(is_fallback, 0.725, 0.60)
    scores_np = out["video_score"].astype(float).to_numpy()
    max_consecutive = out["max_consecutive_anomaly"].astype(int).to_numpy()
    num_windows = out["num_windows"].astype(int).to_numpy()
    base_pred = (scores_np >= video_threshold) & (max_consecutive >= 2)
    rescue_pred = (~base_pred) & (num_windows <= 6) & (scores_np >= short_threshold) & (max_consecutive >= 1)
    out["round9_like_pred_label"] = (base_pred | rescue_pred).astype(int)
    out["round9_like_base_pred_label"] = base_pred.astype(int)
    out["round9_like_short_video_rescue"] = rescue_pred.astype(int)
    return out


def build_training_weights(
    train_df: pd.DataFrame,
    train_scores_csv: str,
    hard_negative_weight: float,
    hard_positive_weight: float,
    output_dir: Path,
) -> pd.DataFrame:
    scores = pd.read_csv(train_scores_csv)
    source_map = train_df[["video_name", "feature_source"]].drop_duplicates("video_name")
    scores = scores.merge(source_map, on="video_name", how="left")
    scores = apply_source_aware_rule(scores)
    hard_negatives = scores[(scores["label"].astype(int).eq(0)) & (scores["round9_like_pred_label"].astype(int).eq(1))].copy()
    hard_positives = scores[(scores["label"].astype(int).eq(1)) & (scores["round9_like_pred_label"].astype(int).eq(0))].copy()
    hard_negative_names = set(hard_negatives["video_name"].tolist())
    hard_positive_names = set(hard_positives["video_name"].tolist())

    weighted = train_df.copy()
    weighted["sample_weight"] = 1.0
    weighted.loc[weighted["video_name"].isin(hard_negative_names), "sample_weight"] = float(hard_negative_weight)
    weighted.loc[weighted["video_name"].isin(hard_positive_names), "sample_weight"] = float(hard_positive_weight)

    output_dir.mkdir(parents=True, exist_ok=True)
    hard_negatives.to_csv(output_dir / "train_hard_negatives_round9_like.csv", index=False)
    hard_positives.to_csv(output_dir / "train_hard_positives_round9_like.csv", index=False)
    weighted[["video_name", "label", "anomaly_type", "feature_source", "sample_weight"]].to_csv(
        output_dir / "train_sample_weights.csv",
        index=False,
    )
    print(f"[INFO] Train hard negatives: {len(hard_negatives)}")
    print(f"[INFO] Train hard positives: {len(hard_positives)}")
    print(f"[INFO] Hard-negative sample weight: {hard_negative_weight}")
    print(f"[INFO] Hard-positive sample weight: {hard_positive_weight}")
    return weighted


def main(
    config_path: str,
    feature_index: str,
    train_scores_csv: str,
    run_dir: str,
    hard_negative_weight: float,
    hard_positive_weight: float,
) -> None:
    cfg = load_config(config_path)
    set_seed(int(cfg["seed"]))
    tr_cfg = cfg["train"]
    ev_cfg = cfg["eval"]
    output_root = ensure_dir(cfg["paths"]["output_root"])
    run_root = ensure_dir(run_dir)
    ckpt_dir = ensure_dir(Path(run_root) / "checkpoints")
    best_path = ckpt_dir / "best_lstm.pt"

    index_path = Path(feature_index)
    df = resolve_feature_paths(pd.read_csv(index_path), Path(output_root))
    train_df = df[df["split"].eq("train")].reset_index(drop=True)
    val_df = df[df["split"].eq("val")].reset_index(drop=True)
    input_size = infer_input_size(df)
    train_df = build_training_weights(
        train_df,
        train_scores_csv=train_scores_csv,
        hard_negative_weight=hard_negative_weight,
        hard_positive_weight=hard_positive_weight,
        output_dir=Path(run_root),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")
    print(f"[INFO] Feature index: {index_path}")
    print(f"[INFO] Input feature dim: {input_size}")

    train_loader = build_weighted_loader(
        train_df,
        seq_len=int(tr_cfg["seq_len"]),
        batch_size=int(tr_cfg["batch_size"]),
        num_workers=int(tr_cfg["num_workers"]),
        shuffle=True,
    )
    val_loader = build_eval_loader(
        val_df,
        seq_len=int(tr_cfg["seq_len"]),
        batch_size=int(tr_cfg["batch_size"]),
        num_workers=int(tr_cfg["num_workers"]),
    )

    model = LSTMAnomalyNet(
        input_size=input_size,
        hidden_size=int(tr_cfg["hidden_size"]),
        num_layers=int(tr_cfg["num_layers"]),
        dropout=float(tr_cfg["dropout"]),
    ).to(device)

    num_anomaly = int((train_df["label"].astype(int) == 1).sum())
    num_normal = int((train_df["label"].astype(int) == 0).sum())
    pos_weight = num_normal / max(1, num_anomaly)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device), reduction="none")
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

    best_score = -1.0
    best_f2 = -1.0
    best_f1 = -1.0
    best_auc = -1.0
    epochs_no_improve = 0
    history = []
    threshold = float(ev_cfg["threshold"])
    epochs = int(tr_cfg["epochs"])
    early_stopping_patience = int(tr_cfg.get("early_stopping_patience", 5))
    print(f"[INFO] Class balance: Normal={num_normal}, Anomaly={num_anomaly}, pos_weight={pos_weight:.3f}")
    print(f"[INFO] Training epochs={epochs}, early_stopping_patience={early_stopping_patience}")

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total = 0
        print(f"\n{'=' * 60}\nEpoch {epoch}/{epochs}\n{'=' * 60}")
        sys.stdout.flush()

        for batch_idx, (x, y, sample_weight) in enumerate(train_loader, 1):
            x = x.to(device)
            y = y.to(device)
            sample_weight = sample_weight.to(device)
            optimizer.zero_grad()
            logits = model(x)
            per_sample_loss = criterion(logits, y)
            loss = (per_sample_loss * sample_weight).mean()
            loss.backward()
            optimizer.step()
            bs = x.size(0)
            running_loss += float(loss.item()) * bs
            total += bs
            if batch_idx % 10 == 0 or batch_idx == len(train_loader):
                print(f"  Batch [{batch_idx}/{len(train_loader)}] Loss: {running_loss / max(1, total):.4f}")
                sys.stdout.flush()

        train_loss = running_loss / max(1, total)
        val_window_metrics = evaluate_window_level(model, val_loader, device=device, threshold=threshold)
        val_video_metrics = evaluate_video_level(model, val_df, cfg, device=device, input_size=input_size)
        val_score = float(val_video_metrics["f2"])
        history.append(
            {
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
        )
        print(
            f"  Epoch {epoch}: loss={train_loss:.4f} | video_F2={val_video_metrics['f2']:.4f} | "
            f"Precision={val_video_metrics['precision']:.4f} | Recall={val_video_metrics['recall']:.4f} | "
            f"FP={val_video_metrics['fp']} FN={val_video_metrics['fn']}"
        )
        lr_scheduler.step(val_score)

        if val_score > best_score:
            best_score = val_score
            best_f2 = val_video_metrics["f2"]
            best_f1 = val_video_metrics["f1"]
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
                    "selection_metric": "video_f2_hard_negative_weighted",
                    "hard_negative_weight": float(hard_negative_weight),
                    "hard_positive_weight": float(hard_positive_weight),
                },
                best_path,
            )
            pd.DataFrame(val_video_metrics["rows"]).to_csv(ckpt_dir / "val_video_scores_best_epoch.csv", index=False)
            print(f"  [BEST] Saved best model (video_F2={best_f2:.4f})")
        else:
            epochs_no_improve += 1
            print(f"  [WAIT] No improvement for {epochs_no_improve}/{early_stopping_patience} epochs")

        if epochs_no_improve >= early_stopping_patience:
            print(f"[STOP] Early stopping after {epoch} epochs")
            break

    pd.DataFrame(history).to_csv(ckpt_dir / "train_history.csv", index=False)
    print(f"[DONE] Best video F2={best_f2:.4f}, F1={best_f1:.4f}, AUC={best_auc:.4f}")
    print(f"[DONE] Saved checkpoint: {best_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Round 12 hard-negative weighted LSTM training.")
    parser.add_argument("--config", default="outputs/bayesian_full_optimization/best/optimal_config.yaml")
    parser.add_argument("--feature-index", default="outputs/optimization_rounds/round_007/feature_index_mixed_hybrid_scene_fallback.csv")
    parser.add_argument("--train-scores-csv", default="outputs/optimization_rounds/round_012_hard_negative/predictions_round7_train/train_video_scores.csv")
    parser.add_argument("--run-dir", default="outputs/optimization_rounds/round_012_hard_negative/lstm_weighted_hn_w3")
    parser.add_argument("--hard-negative-weight", type=float, default=3.0)
    parser.add_argument("--hard-positive-weight", type=float, default=1.0)
    args = parser.parse_args()
    main(
        config_path=args.config,
        feature_index=args.feature_index,
        train_scores_csv=args.train_scores_csv,
        run_dir=args.run_dir,
        hard_negative_weight=args.hard_negative_weight,
        hard_positive_weight=args.hard_positive_weight,
    )
