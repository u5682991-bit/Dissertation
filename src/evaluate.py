from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.utils import load_config


def binary_metrics(df: pd.DataFrame, split: str, beta: float) -> dict:
    y_true = df["label"].astype(int).to_numpy()
    y_score = df["score_smoothed"].astype(float).to_numpy()
    y_pred = df["pred_label"].astype(int).to_numpy()

    auc = 0.5 if len(np.unique(y_true)) < 2 else float(roc_auc_score(y_true, y_score))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "split": split,
        "num_videos": int(len(df)),
        "auc": auc,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "f_beta": float(fbeta_score(y_true, y_pred, beta=beta, zero_division=0)),
        "beta": float(beta),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    }


def per_type_metrics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    normal_df = df[df["label"].astype(int) == 0]
    anomaly_df = df[df["label"].astype(int) == 1]

    if len(normal_df) > 0:
        fp = int((normal_df["pred_label"].astype(int) == 1).sum())
        tn = int((normal_df["pred_label"].astype(int) == 0).sum())
        rows.append(
            {
                "anomaly_type": "Normal",
                "label": 0,
                "support": int(len(normal_df)),
                "tp": 0,
                "fp": fp,
                "tn": tn,
                "fn": 0,
                "recall": np.nan,
                "false_positive_rate": float(fp / len(normal_df)),
                "auc_vs_normal": np.nan,
                "mean_score": float(normal_df["score_smoothed"].mean()),
                "max_score": float(normal_df["score_smoothed"].max()),
            }
        )

    for anomaly_type, class_df in anomaly_df.groupby("anomaly_type"):
        tp = int((class_df["pred_label"].astype(int) == 1).sum())
        fn = int((class_df["pred_label"].astype(int) == 0).sum())
        auc_df = pd.concat([normal_df, class_df], ignore_index=True)
        auc = (
            np.nan
            if len(normal_df) == 0 or len(class_df) == 0
            else float(roc_auc_score(auc_df["label"].astype(int), auc_df["score_smoothed"].astype(float)))
        )
        rows.append(
            {
                "anomaly_type": anomaly_type,
                "label": 1,
                "support": int(len(class_df)),
                "tp": tp,
                "fp": 0,
                "tn": 0,
                "fn": fn,
                "recall": float(tp / len(class_df)) if len(class_df) else np.nan,
                "false_positive_rate": np.nan,
                "auc_vs_normal": auc,
                "mean_score": float(class_df["score_smoothed"].mean()),
                "max_score": float(class_df["score_smoothed"].max()),
            }
        )

    return pd.DataFrame(rows).sort_values(["label", "anomaly_type"])


def main(config_path: str, split: str, beta: float = 2.0, prediction_dir: str | None = None) -> None:
    cfg = load_config(config_path)
    output_root = Path(cfg["paths"]["output_root"])
    pred_dir = Path(prediction_dir) if prediction_dir else output_root / "predictions"

    pred_file = pred_dir / f"{split}_video_scores.csv"
    if not pred_file.exists():
        raise FileNotFoundError(f"Prediction file not found: {pred_file}")

    df = pd.read_csv(pred_file)
    if "anomaly_type" not in df.columns:
        df["anomaly_type"] = np.where(df["label"].astype(int) == 1, "Anomaly", "Normal")

    metrics = binary_metrics(df, split, beta)
    metrics_file = pred_dir / f"{split}_metrics.csv"
    pd.DataFrame([metrics]).to_csv(metrics_file, index=False)

    by_type = per_type_metrics(df)
    by_type_file = pred_dir / f"{split}_metrics_by_anomaly_type.csv"
    by_type.to_csv(by_type_file, index=False)

    shoplifting_df = df[(df["label"].astype(int) == 0) | (df["anomaly_type"] == "Shoplifting")]
    shoplifting_metrics_file = None
    if len(shoplifting_df) > 0 and len(shoplifting_df["label"].unique()) == 2:
        shoplifting_metrics = binary_metrics(shoplifting_df, f"{split}_shoplifting_only", beta)
        shoplifting_metrics_file = pred_dir / f"{split}_shoplifting_only_metrics.csv"
        pd.DataFrame([shoplifting_metrics]).to_csv(shoplifting_metrics_file, index=False)

    print(metrics)
    print(f"Saved metrics: {metrics_file}")
    print(f"Saved per-class metrics: {by_type_file}")
    if shoplifting_metrics_file:
        print(f"Saved shoplifting-only metrics: {shoplifting_metrics_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--beta", type=float, default=2.0, help="F-beta beta value")
    parser.add_argument("--prediction-dir", type=str, default=None)
    args = parser.parse_args()
    main(args.config, args.split, beta=args.beta, prediction_dir=args.prediction_dir)
