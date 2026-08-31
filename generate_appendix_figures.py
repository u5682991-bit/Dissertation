from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs" / "appendix_figures"
COMPARISON_DIR = ROOT / "outputs" / "comparisons_bayesian_compact_retrain"
ABLATION_CSV = ROOT / "outputs" / "comparisons" / "decision_ablation_summary.csv"
FINAL_HISTORY_CSV = (
    ROOT
    / "outputs"
    / "optimization_rounds"
    / "round_012_hard_negative"
    / "lstm_weighted_hn_w3"
    / "checkpoints"
    / "train_history.csv"
)


MODEL_LABELS = {
    "mlp_mil": "MLP-MIL",
    "tcn_mil": "TCN-MIL",
    "transformer_mil": "Transformer-MIL",
    "temporal_attention": "Temporal Attention",
}


COLORS = {
    "Precision": "#2f6f9f",
    "Recall": "#2f8f5b",
    "F2": "#b8692e",
    "ROC-AUC": "#6f5ca8",
    "FP": "#c05a47",
    "FN": "#4f79b8",
    "Threshold": "#5c6f82",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 300,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 14,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#c7ced8",
            "axes.linewidth": 0.9,
            "xtick.color": "#263241",
            "ytick.color": "#263241",
            "axes.labelcolor": "#263241",
            "grid.color": "#d8dee8",
            "grid.linewidth": 0.7,
            "legend.frameon": False,
        }
    )


def save_figure(fig: plt.Figure, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{stem}.png", bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def annotate_bars(ax, bars, fmt="{:.2f}", dy=0.01) -> None:
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + dy,
            fmt.format(height),
            ha="center",
            va="bottom",
            fontsize=8,
            color="#263241",
        )


def load_temporal_comparison() -> pd.DataFrame:
    summary = pd.read_csv(COMPARISON_DIR / "comparison_summary.csv")
    rows = []
    for _, row in summary.iterrows():
        rows.append(
            {
                "Model": MODEL_LABELS[row["model"]],
                "Precision": row["test_precision"],
                "Recall": row["test_recall"],
                "F2": row["test_f_beta"],
                "ROC-AUC": row["test_auc"],
                "FP": int(row["test_fp"]),
                "FN": int(row["test_fn"]),
                "Threshold": row["threshold"],
                "Protocol": "Matched comparison",
            }
        )

    ablation = pd.read_csv(ABLATION_CSV)
    final = ablation.loc[ablation["Stage"] == "Final hard-negative + RF"].iloc[0]
    rows.append(
        {
            "Model": "Final calibrated LSTM",
            "Precision": float(final["Precision"]),
            "Recall": float(final["Recall"]),
            "F2": float(final["F2"]),
            "ROC-AUC": float(final["AUC"]),
            "FP": int(final["FP"]),
            "FN": int(final["FN"]),
            "Threshold": np.nan,
            "Protocol": "Final-system reference",
        }
    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "figure_c1_c2_temporal_model_data.csv", index=False)
    return df


def figure_c1(df: pd.DataFrame) -> None:
    metrics = ["Precision", "Recall", "F2", "ROC-AUC"]
    x = np.arange(len(df))
    width = 0.18
    fig, ax = plt.subplots(figsize=(11.5, 5.3))

    for i, metric in enumerate(metrics):
        offset = (i - 1.5) * width
        bars = ax.bar(
            x + offset,
            df[metric],
            width,
            label=metric,
            color=COLORS[metric],
            edgecolor="white",
            linewidth=0.6,
        )
        annotate_bars(ax, bars, "{:.2f}", dy=0.006)

    ax.set_title("Figure C.1 Comparison of Temporal Model Performance on the Test Split")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(df["Model"], rotation=18, ha="right")
    ax.grid(axis="y", alpha=0.75)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    ax.text(
        0.5,
        -0.34,
        "Note: The final calibrated LSTM is a final-system reference and was not retrained under the matched comparison protocol.",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=9,
        color="#4b5868",
    )
    save_figure(fig, "Figure_C_1_Temporal_Model_Performance")


def figure_c2(df: pd.DataFrame) -> None:
    x = np.arange(len(df))
    width = 0.34
    fig, ax = plt.subplots(figsize=(10.6, 5.1))

    fp_bars = ax.bar(
        x - width / 2,
        df["FP"],
        width,
        label="False positives",
        color=COLORS["FP"],
        edgecolor="white",
        linewidth=0.6,
    )
    fn_bars = ax.bar(
        x + width / 2,
        df["FN"],
        width,
        label="False negatives",
        color=COLORS["FN"],
        edgecolor="white",
        linewidth=0.6,
    )
    annotate_bars(ax, fp_bars, "{:.0f}", dy=0.8)
    annotate_bars(ax, fn_bars, "{:.0f}", dy=0.8)

    ax.set_title("Figure C.2 False-positive and False-negative Comparison across Temporal Models")
    ax.set_ylabel("Number of videos")
    ax.set_ylim(0, max(df["FP"].max(), df["FN"].max()) + 9)
    ax.set_xticks(x)
    ax.set_xticklabels(df["Model"], rotation=18, ha="right")
    ax.grid(axis="y", alpha=0.75)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    save_figure(fig, "Figure_C_2_FP_FN_Comparison")


def figure_c3(df: pd.DataFrame) -> None:
    matched = df[df["Protocol"] == "Matched comparison"].copy()
    matched.to_csv(OUT_DIR / "figure_c3_threshold_data.csv", index=False)

    x = np.arange(len(matched))
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    bars = ax.bar(
        x,
        matched["Threshold"],
        color=COLORS["Threshold"],
        edgecolor="white",
        linewidth=0.6,
        width=0.55,
    )
    annotate_bars(ax, bars, "{:.2f}", dy=0.01)
    ax.set_title("Figure C.3 Validation-Selected Decision Thresholds for the Comparison Models")
    ax.set_ylabel("Decision threshold")
    ax.set_ylim(0, 0.42)
    ax.set_xticks(x)
    ax.set_xticklabels(matched["Model"], rotation=15, ha="right")
    ax.grid(axis="y", alpha=0.75)
    ax.text(
        0.5,
        -0.28,
        "Only matched comparison models are shown; the second-stage RF threshold is not directly comparable.",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=9,
        color="#4b5868",
    )
    save_figure(fig, "Figure_C_3_Validation_Selected_Thresholds")


def figure_c4() -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    out_rows = []
    for model_key, label in MODEL_LABELS.items():
        trials = pd.read_csv(COMPARISON_DIR / model_key / "trials.csv")
        trials = trials[trials["state"] == "COMPLETE"].sort_values("number")
        ax.plot(
            trials["number"],
            trials["value"],
            marker="o",
            linewidth=1.9,
            markersize=4.5,
            label=label,
        )
        for _, row in trials.iterrows():
            out_rows.append({"Model": label, "Trial": row["number"], "Validation F2": row["value"]})

    pd.DataFrame(out_rows).to_csv(OUT_DIR / "figure_c4_optuna_history_data.csv", index=False)
    ax.set_title("Figure C.4 Bayesian Optimisation History for the Temporal Model Comparison")
    ax.set_xlabel("Trial number")
    ax.set_ylabel("Validation F2")
    ax.set_ylim(0.88, 0.935)
    ax.grid(axis="both", alpha=0.65)
    ax.legend(ncol=2, loc="lower right")
    save_figure(fig, "Figure_C_4_Bayesian_Optimisation_History")


def figure_c5() -> None:
    history = pd.read_csv(FINAL_HISTORY_CSV)
    history.to_csv(OUT_DIR / "figure_c5_training_history_data.csv", index=False)

    fig, ax1 = plt.subplots(figsize=(10.2, 5.2))
    ax2 = ax1.twinx()

    ax1.plot(
        history["epoch"],
        history["train_loss"],
        color="#7b5b4a",
        marker="o",
        linewidth=2.0,
        label="Training loss",
    )
    ax2.plot(
        history["epoch"],
        history["val_video_f2"],
        color=COLORS["F2"],
        marker="s",
        linewidth=2.0,
        label="Validation video F2",
    )
    ax2.plot(
        history["epoch"],
        history["val_video_auc"],
        color=COLORS["ROC-AUC"],
        marker="^",
        linewidth=1.8,
        label="Validation video ROC-AUC",
    )

    best_epoch = int(history.loc[history["val_video_f2"].idxmax(), "epoch"])
    ax2.axvline(best_epoch, color="#263241", linestyle="--", linewidth=1.2, alpha=0.75)
    ax2.text(
        best_epoch + 0.08,
        history["val_video_f2"].max() + 0.006,
        f"Best checkpoint: epoch {best_epoch}",
        fontsize=9,
        color="#263241",
    )

    ax1.set_title("Figure C.5 Training History of the Final Hard-Negative Weighted LSTM")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Training loss")
    ax2.set_ylabel("Validation score")
    ax1.set_xticks(history["epoch"])
    ax1.grid(axis="y", alpha=0.65)
    ax2.set_ylim(0.68, 0.93)

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.16))
    save_figure(fig, "Figure_C_5_Final_Hard_Negative_LSTM_Training_History")


def figure_c6() -> None:
    df = pd.read_csv(ABLATION_CSV)
    df.to_csv(OUT_DIR / "figure_c6_optimisation_stages_data.csv", index=False)

    labels = [
        "Baseline",
        "Mixed-feature\nretraining",
        "Short-video\ncalibration",
        "Source-aware\nthreshold",
        "Final HN + RF",
    ]
    x = np.arange(len(df))
    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(10.8, 8.2),
        sharex=True,
        gridspec_kw={"height_ratios": [1.15, 1]},
    )

    for metric in ["Precision", "Recall", "F2"]:
        ax1.plot(x, df[metric].astype(float), marker="o", linewidth=2.1, label=metric, color=COLORS[metric])
    ax1.set_title("Figure C.6 System Optimisation Stages")
    ax1.set_ylabel("Score")
    ax1.set_ylim(0.62, 0.96)
    ax1.grid(axis="y", alpha=0.7)
    ax1.legend(ncol=3, loc="lower right")

    width = 0.34
    fp_bars = ax2.bar(x - width / 2, df["FP"].astype(float), width, label="FP", color=COLORS["FP"])
    fn_bars = ax2.bar(x + width / 2, df["FN"].astype(float), width, label="FN", color=COLORS["FN"])
    annotate_bars(ax2, fp_bars, "{:.0f}", dy=0.7)
    annotate_bars(ax2, fn_bars, "{:.0f}", dy=0.7)
    ax2.set_ylabel("Error count")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, max(df["FP"].max(), df["FN"].max()) + 9)
    ax2.grid(axis="y", alpha=0.7)
    ax2.legend(ncol=2, loc="upper right")

    save_figure(fig, "Figure_C_6_System_Optimisation_Stages")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()
    temporal_df = load_temporal_comparison()
    figure_c1(temporal_df)
    figure_c2(temporal_df)
    figure_c3(temporal_df)
    figure_c4()
    figure_c5()
    figure_c6()
    print(f"Generated appendix figures in: {OUT_DIR}")


if __name__ == "__main__":
    main()
