from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parents[1]
BEST_TEST = ROOT / "outputs/optimization_rounds/round_012_hard_negative/quality_calibrator_w3/random_forest_test_video_scores_fp38.csv"
BEST_VAL = ROOT / "outputs/optimization_rounds/round_012_hard_negative/quality_calibrator_w3/random_forest_val_video_scores_fp38.csv"
SUMMARY = ROOT / "outputs/optimization_rounds/round_012_hard_negative/quality_calibrator_w3/quality_calibrator_summary.csv"
TRAIN_HISTORIES = {
    "HN weight 2.0": ROOT
    / "outputs/optimization_rounds/round_012_hard_negative/lstm_weighted_hn_w2/checkpoints/train_history.csv",
    "HN weight 3.0 (final)": ROOT
    / "outputs/optimization_rounds/round_012_hard_negative/lstm_weighted_hn_w3_30epoch_curve/checkpoints/train_history.csv",
    "HN weight 4.0": ROOT
    / "outputs/optimization_rounds/round_012_hard_negative/lstm_weighted_hn_w4/checkpoints/train_history.csv",
}
OUT_DIR = ROOT / "outputs/thesis_figures/round12_best"

FEATURE_COLUMNS = [
    "video_score",
    "num_windows",
    "max_consecutive_anomaly",
    "confidence",
    "source_aware_base_pred_label",
    "source_aware_short_video_rescue",
    "source_aware_video_threshold",
    "source_aware_short_threshold",
    "score_margin_video",
    "score_margin_short",
    "is_scene_fallback",
    "is_short_video",
    "fallback_full_frame_ratio",
    "fallback_person_or_reuse_ratio",
    "fallback_num_frames",
    "fallback_sampled_frames",
    "fallback_reused_roi",
    "fallback_full_frame",
    "mixed_person_or_reuse_ratio",
    "mixed_reuse_ratio",
]


def savefig(name: str) -> None:
    plt.tight_layout()
    plt.savefig(OUT_DIR / name, dpi=300, bbox_inches="tight")
    plt.close()


def rounded_box(
    ax: plt.Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    text: str,
    *,
    facecolor: str,
    edgecolor: str = "#d0d5dd",
    textcolor: str = "#101828",
    fontsize: float = 9.0,
    weight: str = "bold",
) -> None:
    box = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.018,rounding_size=0.018",
        linewidth=1.1,
        edgecolor=edgecolor,
        facecolor=facecolor,
    )
    ax.add_patch(box)
    ax.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=weight,
        color=textcolor,
        wrap=True,
    )


def arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={"arrowstyle": "->", "lw": 1.4, "color": "#475467", "shrinkA": 4, "shrinkB": 4},
    )


def plot_system_architecture() -> None:
    fig, ax = plt.subplots(figsize=(12.8, 8.6))
    ax.set_axis_off()
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.03, 0.96, "Final Video Anomaly Detection System Architecture", fontsize=17, fontweight="bold")
    ax.text(
        0.03,
        0.915,
        "UCF-Crimes binary anomaly detection pipeline from video input to calibrated final prediction.",
        fontsize=10.5,
        color="#667085",
    )

    boxes = [
        ("input", (0.39, 0.812), 0.24, 0.058, "Input Video"),
        ("sample", (0.39, 0.727), 0.24, 0.065, "Frame Sampling\n6 FPS, maximum 5,000 sampled frames"),
        ("roi", (0.39, 0.642), 0.24, 0.065, "YOLOv8n Person Detection"),
        ("source", (0.39, 0.555), 0.24, 0.068, "Feature Source Assignment\nHybridROI / SceneFallback"),
        (
            "mobile",
            (0.39, 0.460),
            0.24,
            0.074,
            "MobileNetV3-Large\nFeature Extraction\n960-dimensional features",
        ),
        ("lstm", (0.39, 0.374), 0.24, 0.068, "LSTM Window-Level\nAnomaly Scoring\nseq_len = 64"),
        ("fusion", (0.39, 0.292), 0.24, 0.065, "Video-Level Score Fusion\nSmoothing + top-k + mean + max"),
        (
            "decision",
            (0.39, 0.205),
            0.24,
            0.070,
            "Decision Processing\nShort-video handling\nSource-aware thresholds\nRandom Forest Quality Calibrator",
        ),
        ("out", (0.39, 0.128), 0.24, 0.058, "Final Prediction\nNormal / Anomaly"),
        (
            "dashboard",
            (0.39, 0.045),
            0.24,
            0.064,
            "Dashboard / Local Demonstration\nDisplays saved metrics,\nfigures, demos, and local\nupload detection.",
        ),
    ]
    colors = {
        "input": "#eef4ff",
        "sample": "#f0f9ff",
        "roi": "#ecfdf3",
        "source": "#f9fafb",
        "mobile": "#f0f9ff",
        "lstm": "#eef4ff",
        "fusion": "#f9fafb",
        "decision": "#fff7ed",
        "out": "#fef3f2",
        "dashboard": "#f9fafb",
    }
    for key, xy, width, height, text in boxes:
        fontsize = 7.7 if key in {"decision", "dashboard"} else 9.0
        rounded_box(ax, xy, width, height, text, facecolor=colors[key], fontsize=fontsize)

    flow_keys = ["input", "sample", "roi", "source", "mobile", "lstm", "fusion", "decision", "out", "dashboard"]
    coords = {key: (xy, width, height) for key, xy, width, height, _ in boxes}
    for current, next_key in zip(flow_keys, flow_keys[1:]):
        xy, width, _ = coords[current]
        next_xy, next_width, next_height = coords[next_key]
        arrow(ax, (xy[0] + width / 2, xy[1]), (next_xy[0] + next_width / 2, next_xy[1] + next_height))

    rounded_box(
        ax,
        (0.075, 0.660),
        0.23,
        0.090,
        "Training Design\nHard-negative weighting is\napplied during LSTM training,\nnot as a separate inference block.",
        facecolor="#fcfcfd",
        edgecolor="#e4e7ec",
        textcolor="#344054",
        fontsize=7.0,
        weight="normal",
    )
    rounded_box(
        ax,
        (0.075, 0.415),
        0.23,
        0.090,
        "Calibrator Inputs\nLSTM score, temporal decision\nfeatures, feature source,\nand ROI quality fields.",
        facecolor="#fcfcfd",
        edgecolor="#e4e7ec",
        textcolor="#344054",
        fontsize=7.0,
        weight="normal",
    )
    savefig("11_system_architecture.png")


def plot_dashboard_overview(metrics: dict[str, int]) -> None:
    tp = metrics["tp"]
    fp = metrics["fp"]
    tn = metrics["tn"]
    fn = metrics["fn"]
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f2 = 5 * precision * recall / (4 * precision + recall)
    pages = [
        "Overview",
        "Results",
        "Explainability",
        "Case Details",
        "Temporal Evidence",
        "Demo",
        "Errors",
        "Thesis Export",
        "Deployment",
    ]

    fig, ax = plt.subplots(figsize=(12.0, 6.6))
    ax.set_axis_off()
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    rounded_box(
        ax,
        (0.03, 0.82),
        0.94,
        0.12,
        "Final Dashboard Overview\nFinal Calibrated LSTM + Random Forest System",
        facecolor="#eef4ff",
        edgecolor="#b2ccff",
        fontsize=15,
    )

    metric_cards = [
        ("F2 Score", f"{f2:.4f}", "Recall-weighted objective", "#eef4ff"),
        ("Precision", f"{precision:.4f}", "False alarms controlled", "#ecfdf3"),
        ("Recall", f"{recall:.4f}", "Anomaly coverage", "#fff7ed"),
        ("FP / FN", f"{fp} / {fn}", "Test split errors", "#fef3f2"),
    ]
    x_positions = [0.05, 0.285, 0.52, 0.755]
    for x, (title, value, note, color) in zip(x_positions, metric_cards):
        rounded_box(ax, (x, 0.61), 0.19, 0.13, f"{title}\n{value}\n{note}", facecolor=color, fontsize=10.2)

    ax.text(0.05, 0.52, "Dashboard Pages", fontsize=13, fontweight="bold", color="#101828")
    for idx, page in enumerate(pages):
        row = idx // 3
        col = idx % 3
        x = 0.05 + col * 0.30
        y = 0.40 - row * 0.105
        rounded_box(ax, (x, y), 0.24, 0.065, page, facecolor="#f9fafb", fontsize=9.4)

    rounded_box(
        ax,
        (0.05, 0.05),
        0.88,
        0.08,
        "The dashboard links final metrics, thesis-ready figures, explainability cases,\ndemo videos, upload detection, and deployment artifacts in one presentation surface.",
        facecolor="#ffffff",
        edgecolor="#d0d5dd",
        fontsize=8.8,
        weight="normal",
    )
    savefig("12_dashboard_overview_summary.png")


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["is_scene_fallback"] = out["feature_source"].eq("scene_fallback").astype(int)
    out["is_short_video"] = (out["num_windows"].astype(int) <= 6).astype(int)
    out["score_margin_video"] = out["video_score"].astype(float) - out["source_aware_video_threshold"].astype(float)
    out["score_margin_short"] = out["video_score"].astype(float) - out["source_aware_short_threshold"].astype(float)
    for col in FEATURE_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
    return out


def plot_confusion_matrix(df: pd.DataFrame) -> dict[str, int]:
    labels = df["label"].astype(int)
    preds = df["calibrated_pred_label"].astype(int)
    tn = int(((labels == 0) & (preds == 0)).sum())
    fp = int(((labels == 0) & (preds == 1)).sum())
    fn = int(((labels == 1) & (preds == 0)).sum())
    tp = int(((labels == 1) & (preds == 1)).sum())
    matrix = np.array([[tn, fp], [fn, tp]])

    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Predicted Normal", "Predicted Anomaly"])
    ax.set_yticks([0, 1], labels=["Actual Normal", "Actual Anomaly"])
    ax.set_title("Confusion Matrix of the Final Calibrated System")
    for i in range(2):
        for j in range(2):
            color = "white" if matrix[i, j] > matrix.max() * 0.55 else "black"
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color=color, fontsize=13, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    savefig("01_confusion_matrix_round12_rf_fp38.png")
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def plot_per_class_recall(df: pd.DataFrame) -> pd.DataFrame:
    anomaly = df[df["label"].astype(int).eq(1)].copy()
    rows = []
    for anomaly_type, group in anomaly.groupby("anomaly_type"):
        total = len(group)
        tp = int(group["calibrated_pred_label"].astype(int).eq(1).sum())
        rows.append({"anomaly_type": anomaly_type, "videos": total, "tp": tp, "fn": total - tp, "recall": tp / total})
    result = pd.DataFrame(rows).sort_values(["recall", "videos", "anomaly_type"], ascending=[True, False, True])
    result.to_csv(OUT_DIR / "per_class_recall_round12_rf_fp38.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    colors = ["#b84a3a" if value < 0.9 else "#2f6f8f" for value in result["recall"]]
    ax.barh(result["anomaly_type"], result["recall"], color=colors)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Anomaly Type")
    ax.set_title("Per-Class Recall on the Test Set")
    for idx, row in enumerate(result.itertuples()):
        ax.text(min(row.recall + 0.02, 0.98), idx, f"{row.tp}/{row.videos}", va="center", fontsize=9)
    savefig("02_per_class_recall_round12_rf_fp38.png")
    return result


def plot_score_distribution(df: pd.DataFrame) -> None:
    threshold = float(df["calibrated_threshold"].dropna().iloc[0])
    normal = df[df["label"].astype(int).eq(0)]["calibrated_score"].astype(float)
    anomaly = df[df["label"].astype(int).eq(1)]["calibrated_score"].astype(float)
    bins = np.linspace(0, 1, 31)

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.hist(normal, bins=bins, alpha=0.72, label="Normal", color="#4c78a8")
    ax.hist(anomaly, bins=bins, alpha=0.72, label="Anomaly", color="#f58518")
    ax.axvline(threshold, color="#222222", linestyle="--", linewidth=1.6, label=f"Threshold = {threshold:.3f}")
    ax.set_xlabel("Calibrated Anomaly Score")
    ax.set_ylabel("Number of Videos")
    ax.set_title("Distribution of Calibrated Scores")
    ax.legend(frameon=False)
    savefig("03_calibrated_score_distribution_round12_rf_fp38.png")


def plot_calibration_tradeoff(summary: pd.DataFrame) -> None:
    test = summary[(summary["model"].eq("random_forest")) & (summary["split"].eq("test"))].copy()
    test = test.sort_values("fp_budget")

    fig, ax1 = plt.subplots(figsize=(7.0, 4.4))
    ax1.plot(test["fp_budget"], test["f_beta"], marker="o", color="#2f6f8f", label="F2")
    ax1.plot(test["fp_budget"], test["recall"], marker="s", color="#54a24b", label="Recall")
    ax1.plot(test["fp_budget"], test["precision"], marker="^", color="#e45756", label="Precision")
    ax1.set_xlabel("Validation FP Budget")
    ax1.set_ylabel("Metric Value")
    ax1.set_ylim(0.72, 0.95)
    ax1.set_title("Calibration Trade-Off under Different FP Budgets")
    ax1.legend(frameon=False, loc="lower right")
    savefig("04_calibration_tradeoff_round12_rf.png")


def plot_training_history(histories: dict[str, pd.DataFrame]) -> None:
    final_name = "HN weight 3.0 (final)"
    final_history = histories[final_name]
    best_epoch = int(final_history.loc[final_history["val_video_f2"].idxmax(), "epoch"])
    best_f2 = float(final_history["val_video_f2"].max())

    fig, (ax_loss, ax_metric) = plt.subplots(
        2,
        1,
        figsize=(9.6, 6.2),
        sharex=True,
        gridspec_kw={"height_ratios": [1, 1.15], "hspace": 0.12},
    )
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Hard-Negative Weighted LSTM Training Dynamics",
        x=0.08,
        y=0.985,
        ha="left",
        fontsize=14,
        fontweight="bold",
    )
    fig.text(
        0.08,
        0.947,
        "Three hard-negative weights are shown; weight 3.0 is the final selected branch.",
        color="#667085",
        fontsize=9.5,
        ha="left",
    )

    colors = {
        "HN weight 2.0": "#6b7280",
        "HN weight 3.0 (final)": "#2f65b0",
        "HN weight 4.0": "#d97706",
    }
    markers = {
        "HN weight 2.0": "o",
        "HN weight 3.0 (final)": "s",
        "HN weight 4.0": "^",
    }

    for name, history in histories.items():
        is_final = name == final_name
        ax_loss.plot(
            history["epoch"],
            history["train_loss"],
            color=colors[name],
            marker=markers[name],
            markersize=4.5 if is_final else 3.8,
            linewidth=2.3 if is_final else 1.55,
            alpha=1.0 if is_final else 0.62,
            label=name,
        )
    ax_loss.set_ylabel("Training loss")

    for name, history in histories.items():
        is_final = name == final_name
        ax_metric.plot(
            history["epoch"],
            history["val_video_f2"],
            color=colors[name],
            marker=markers[name],
            markersize=4.5 if is_final else 3.8,
            linewidth=2.4 if is_final else 1.6,
            alpha=1.0 if is_final else 0.62,
            label=f"{name} validation F2",
        )

    ax_metric.axvline(best_epoch, color="#111827", linestyle="--", linewidth=1.1, alpha=0.75)
    ax_metric.annotate(
        f"Final branch best F2 = {best_f2:.3f}\nEpoch {best_epoch}",
        xy=(best_epoch, best_f2),
        xytext=(best_epoch + 0.45, min(best_f2 + 0.035, 0.925)),
        arrowprops={"arrowstyle": "->", "color": "#111827", "lw": 0.9},
        fontsize=9,
        color="#111827",
    )
    max_epoch = max(int(history["epoch"].max()) for history in histories.values())
    ax_metric.set_xlabel("Epoch")
    ax_metric.set_ylabel("Validation video F2")
    ax_metric.set_ylim(0.58, 0.90)
    ax_metric.set_xlim(0.75, max_epoch + 0.35)
    ax_loss.legend(frameon=False, loc="upper right", ncols=3, fontsize=8.5)
    ax_metric.legend(frameon=False, loc="lower right", fontsize=8.2)

    for ax in (ax_loss, ax_metric):
        ax.grid(axis="y", color="#d9dee7", linewidth=0.8, alpha=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#98a2b3")
        ax.spines["bottom"].set_color("#98a2b3")
        ax.tick_params(colors="#344054")

    fig.subplots_adjust(top=0.88)
    savefig("05_training_history_round12_w3.png")


def plot_feature_importance(val_df: pd.DataFrame) -> pd.DataFrame:
    val = prepare_features(val_df)
    x_val = val[FEATURE_COLUMNS]
    y_val = val["label"].astype(int).to_numpy()
    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=4,
                    min_samples_leaf=8,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    model.fit(x_val, y_val)
    rf = model.named_steps["model"]
    result = pd.DataFrame({"feature": FEATURE_COLUMNS, "importance": rf.feature_importances_})
    result = result.sort_values("importance", ascending=False)
    result.to_csv(OUT_DIR / "random_forest_calibrator_feature_importance.csv", index=False)

    top = result.head(10).sort_values("importance")
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.barh(top["feature"], top["importance"], color="#2f6f8f")
    ax.set_xlabel("Gini Importance")
    ax.set_title("Top Features Used by the Random Forest Calibrator")
    savefig("06_rf_calibrator_feature_importance.png")
    return result


def write_summary(metrics: dict[str, int], per_class: pd.DataFrame, feature_importance: pd.DataFrame) -> None:
    tp = metrics["tp"]
    fp = metrics["fp"]
    tn = metrics["tn"]
    fn = metrics["fn"]
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f2 = 5 * precision * recall / (4 * precision + recall)
    weak = per_class.sort_values(["recall", "fn"], ascending=[True, False]).head(5)
    lines = [
        "# Round 12 Best Model Thesis Figure Summary",
        "",
        f"- Confusion matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}.",
        f"- Precision={precision:.4f}, Recall={recall:.4f}, F2={f2:.4f}.",
        "- Best branch: hard-negative weighted LSTM, weight=3.0, RandomForest calibrator, FP<=38.",
        "- Training dynamics figure compares hard-negative weights 2.0, 3.0 and 4.0; weight 3.0 is highlighted as the selected branch.",
        "- System architecture and dashboard overview figures are provided for methodology and implementation chapters.",
        "",
        "## Weakest Recall Classes",
    ]
    for row in weak.itertuples():
        lines.append(f"- {row.anomaly_type}: recall={row.recall:.4f}, TP/FN={row.tp}/{row.fn}.")
    lines.extend(["", "## Top Calibrator Features"])
    for row in feature_importance.head(8).itertuples():
        lines.append(f"- {row.feature}: {row.importance:.4f}.")
    (OUT_DIR / "README_thesis_figures.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    test_df = pd.read_csv(BEST_TEST)
    val_df = pd.read_csv(BEST_VAL)
    summary = pd.read_csv(SUMMARY)
    histories = {name: pd.read_csv(path) for name, path in TRAIN_HISTORIES.items()}

    metrics = plot_confusion_matrix(test_df)
    per_class = plot_per_class_recall(test_df)
    plot_score_distribution(test_df)
    plot_calibration_tradeoff(summary)
    plot_training_history(histories)
    feature_importance = plot_feature_importance(val_df)
    plot_system_architecture()
    plot_dashboard_overview(metrics)
    write_summary(metrics, per_class, feature_importance)
    print(f"[OK] thesis figures written to {OUT_DIR}")


if __name__ == "__main__":
    main()
