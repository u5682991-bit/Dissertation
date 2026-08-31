from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, confusion_matrix, roc_curve

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def main(config_path: str, split: str) -> None:
    from src.utils import load_config

    cfg = load_config(config_path)
    output_root = Path(cfg["paths"]["output_root"])
    threshold = float(cfg["eval"]["threshold"])

    pred_file = output_root / "predictions" / f"{split}_video_scores.csv"
    if not pred_file.exists():
        raise FileNotFoundError(f"Prediction file not found: {pred_file}")

    df = pd.read_csv(pred_file)

    y_true = df["label"].astype(int).to_numpy()
    y_score = df["score_smoothed"].astype(float).to_numpy()

    output_viz_dir = Path(output_root) / "visualizations"
    output_viz_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print(f"📊 Results Visualization for {split} Split")
    print("=" * 80)

    print("\n🔝 Top 10 Most Anomalous Videos (Highest Scores):")
    top_anom = df.nlargest(10, "score_smoothed")[["video_path", "label", "score_smoothed", "pred_label"]]
    for idx, row in top_anom.iterrows():
        label_name = "🔴 Anomaly" if row["label"] == 1 else "🟢 Normal"
        pred_name = "🚨 Predicted Anomaly" if row["pred_label"] == 1 else "✅ Predicted Normal"
        print(f"  {row['score_smoothed']:.4f} | {label_name:20s} | {pred_name:25s} | {Path(row['video_path']).name}")

    print("\n🔽 Top 10 Most Normal Videos (Lowest Scores):")
    top_norm = df.nsmallest(10, "score_smoothed")[["video_path", "label", "score_smoothed", "pred_label"]]
    for idx, row in top_norm.iterrows():
        label_name = "🔴 Anomaly" if row["label"] == 1 else "🟢 Normal"
        pred_name = "🚨 Predicted Anomaly" if row["pred_label"] == 1 else "✅ Predicted Normal"
        print(f"  {row['score_smoothed']:.4f} | {label_name:20s} | {pred_name:25s} | {Path(row['video_path']).name}")

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(f"Anomaly Detection Results - {split.upper()} Split", fontsize=14, fontweight="bold")

    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)
    axes[0, 0].plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC Curve (AUC={roc_auc:.3f})")
    axes[0, 0].plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Random")
    axes[0, 0].set_xlabel("False Positive Rate")
    axes[0, 0].set_ylabel("True Positive Rate")
    axes[0, 0].set_title("ROC Curve")
    axes[0, 0].legend(loc="lower right")
    axes[0, 0].grid(alpha=0.3)

    y_pred = (y_score >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    im = axes[0, 1].imshow(cm, cmap="Blues", aspect="auto")
    axes[0, 1].set_xticks([0, 1])
    axes[0, 1].set_yticks([0, 1])
    axes[0, 1].set_xticklabels(["Normal", "Anomaly"])
    axes[0, 1].set_yticklabels(["Normal", "Anomaly"])
    axes[0, 1].set_xlabel("Predicted")
    axes[0, 1].set_ylabel("True")
    axes[0, 1].set_title("Confusion Matrix")
    for i in range(2):
        for j in range(2):
            axes[0, 1].text(j, i, str(cm[i, j]), ha="center", va="center", color="white", fontsize=12, fontweight="bold")
    plt.colorbar(im, ax=axes[0, 1])

    axes[1, 0].hist(y_score[y_true == 0], alpha=0.6, bins=20, label="Normal", color="green")
    axes[1, 0].hist(y_score[y_true == 1], alpha=0.6, bins=20, label="Anomaly", color="red")
    axes[1, 0].axvline(threshold, color="black", linestyle="--", linewidth=2, label=f"Threshold={threshold}")
    axes[1, 0].set_xlabel("Anomaly Score")
    axes[1, 0].set_ylabel("Frequency")
    axes[1, 0].set_title("Score Distribution")
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

    stats_text = (
        f"Total Videos: {len(df)}\n"
        f"Normal: {(y_true == 0).sum()}\n"
        f"Anomaly: {(y_true == 1).sum()}\n"
        f"ROC AUC: {roc_auc:.3f}\n"
        f"Threshold: {threshold:.2f}"
    )
    axes[1, 1].text(0.1, 0.9, stats_text, transform=axes[1, 1].transAxes, fontsize=11, verticalalignment="top", family="monospace", bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
    axes[1, 1].axis("off")

    viz_file = output_viz_dir / f"{split}_results.png"
    plt.tight_layout()
    plt.savefig(viz_file, dpi=150, bbox_inches="tight")
    print(f"\n💾 Saved visualization: {viz_file}")
    plt.close()

    video_scores_file = output_viz_dir / f"{split}_scores_sorted.csv"
    df_sorted = df.sort_values("score_smoothed", ascending=False)
    df_sorted.to_csv(video_scores_file, index=False)
    print(f"💾 Saved sorted scores: {video_scores_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    args = parser.parse_args()
    main(args.config, args.split)
