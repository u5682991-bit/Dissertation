from __future__ import annotations

import shutil
import textwrap
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
THESIS_DIR = ROOT / "outputs" / "thesis_figures" / "round12_best"
ROUND12_DIR = ROOT / "outputs" / "optimization_rounds" / "round_012_hard_negative"
BEST_TEST = ROUND12_DIR / "quality_calibrator_w3" / "random_forest_test_video_scores_fp38.csv"
WINDOW_TEST = ROUND12_DIR / "predictions_weighted_hn_w3" / "test_window_scores.csv"
OUT_DIR = ROOT / "outputs" / "chapter5_assets"


DESIGN_SELECTION_ROWS = [
    {
        "Module": "Feature backbone",
        "Selected Design": "MobileNetV3-Large",
        "Main Evidence": "Compact 960-D feature interface shared by hybrid ROI and scene fallback sources.",
    },
    {
        "Module": "Feature strategy",
        "Selected Design": "Hybrid ROI + Scene Fallback",
        "Main Evidence": "Balances person-centred behavioural focus with scene-level coverage for videos with weak or missing ROI evidence.",
    },
    {
        "Module": "Temporal model",
        "Selected Design": "LSTM",
        "Main Evidence": "Most suitable backbone under the mixed-feature setting and recall-oriented F2 objective.",
    },
    {
        "Module": "Decision strategy",
        "Selected Design": "Source-aware threshold + RandomForest",
        "Main Evidence": "Provides the strongest final FP/FN balance by combining video score, temporal persistence, feature source, and ROI-quality cues.",
    },
    {
        "Module": "Retraining",
        "Selected Design": "Hard-negative weight 3.0",
        "Main Evidence": "Improves handling of difficult normal videos without simply increasing the weight of every normal sample.",
    },
]


FIGURE_MAP = {
    "Figure_5_1_Random_Forest_Calibrator_Feature_Importance.png": "06_rf_calibrator_feature_importance.png",
    "Figure_5_3_True_Positive_Case_Gallery.png": "07_case_based_tp_explanation_gallery.png",
    "Figure_5_4_FP_FN_Case_Gallery.png": "09_error_case_gallery_fp_fn.png",
    "Figure_5_5_Decision_Margin_Distribution.png": "08_decision_margin_by_error_type.png",
    "Appendix_Hard_Negative_Training_History.png": "05_training_history_round12_w3.png",
}


CAPTIONS = [
    (
        "Table 5.1",
        "Final design selection summary for the proposed UCF-Crimes anomaly detection system.",
    ),
    (
        "Figure 5.1",
        "Random Forest calibrator feature importance. The plot shows the relative contribution of calibrator inputs and should not be interpreted as causal evidence where variables are correlated.",
    ),
    (
        "Figure 5.3",
        "True-positive case gallery showing representative correctly detected anomaly videos, sampled frames, calibrated scores, and decision thresholds.",
    ),
    (
        "Figure 5.4",
        "Representative false-positive and false-negative cases illustrating crowded-scene ambiguity, camera or vehicle motion, weak anomaly evidence, and unstable temporal continuity.",
    ),
    (
        "Figure 5.5",
        "Decision margin distribution by error type, separating near-boundary cases from high-confidence errors.",
    ),
    (
        "Figure 5.6",
        "Post-classification visualisation of representative final predictions. Red overlays indicate videos classified as anomaly, while green overlays indicate videos classified as normal.",
    ),
    (
        "Figure 5.7",
        "Representative window-level anomaly score timelines for true-positive, false-positive, and false-negative videos.",
    ),
    (
        "Appendix Figure",
        "Hard-negative weighted training history for weights 2.0, 3.0, and 4.0. This figure is recommended for the appendix rather than Chapter 5 main text.",
    ),
]


def ensure_output_dir() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)


def write_design_table() -> pd.DataFrame:
    df = pd.DataFrame(DESIGN_SELECTION_ROWS)
    df.to_csv(OUT_DIR / "Table_5_1_Final_Design_Selection_Summary.csv", index=False, encoding="utf-8-sig")
    df.to_markdown(OUT_DIR / "Table_5_1_Final_Design_Selection_Summary.md", index=False)
    render_table_png(df)
    return df


def render_table_png(df: pd.DataFrame) -> None:
    wrapped = df.copy()
    wrapped["Main Evidence"] = wrapped["Main Evidence"].str.wrap(58)
    wrapped["Selected Design"] = wrapped["Selected Design"].str.wrap(22)

    fig, ax = plt.subplots(figsize=(12.2, 5.2))
    ax.axis("off")
    table = ax.table(
        cellText=wrapped.values,
        colLabels=wrapped.columns,
        cellLoc="left",
        colLoc="left",
        loc="center",
        colWidths=[0.18, 0.24, 0.58],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.2)
    table.scale(1, 3.15)
    for (row, _col), cell in table.get_celld().items():
        cell.set_edgecolor("#d0d5dd")
        cell.set_linewidth(0.8)
        if row == 0:
            cell.set_facecolor("#eef4ff")
            cell.set_text_props(weight="bold", color="#101828")
        else:
            cell.set_facecolor("#ffffff" if row % 2 else "#f9fafb")
            cell.set_text_props(color="#101828")
    ax.set_title("Table 5.1 Final Design Selection Summary", fontsize=14, fontweight="bold", pad=14)
    fig.savefig(OUT_DIR / "Table_5_1_Final_Design_Selection_Summary.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def copy_existing_figures() -> None:
    for dest_name, source_name in FIGURE_MAP.items():
        source = THESIS_DIR / source_name
        if not source.exists():
            raise FileNotFoundError(source)
        shutil.copy2(source, OUT_DIR / dest_name)


def select_classification_cases(df: pd.DataFrame) -> pd.DataFrame:
    selections = []
    rules = [
        ("TP", False),
        ("TN", True),
        ("FP", False),
        ("FN", True),
    ]
    used: set[str] = set()
    for error_type, ascending in rules:
        candidates = df[df["calibrated_error_type"].eq(error_type)].copy()
        if candidates.empty:
            continue
        candidates = candidates.sort_values("calibrated_score", ascending=ascending)
        for _, row in candidates.iterrows():
            video_name = str(row["video_name"])
            if video_name not in used:
                selections.append(row)
                used.add(video_name)
                break
    return pd.DataFrame(selections)


def draw_prediction_overlay(
    frame_rgb: np.ndarray,
    *,
    video_name: str,
    anomaly_type: str,
    truth: str,
    prediction: str,
    score: float,
    threshold: float,
    error_type: str,
) -> np.ndarray:
    out = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    h, w = out.shape[:2]
    is_pred_anomaly = prediction == "Anomaly"
    color = (0, 0, 220) if is_pred_anomaly else (30, 160, 60)
    label = "ANOMALY DETECTED" if is_pred_anomaly else "NORMAL"

    overlay = out.copy()
    panel_h = max(86, min(118, int(h * 0.26)))
    cv2.rectangle(overlay, (0, 0), (w, panel_h), (18, 24, 32), -1)
    cv2.addWeighted(overlay, 0.78, out, 0.22, 0, out)
    cv2.rectangle(out, (6, 6), (w - 6, h - 6), color, max(3, w // 170))

    lines = [
        f"{label} | {error_type}",
        f"Score {score:.3f} / Th {threshold:.3f}",
        f"Truth {truth} | Type {anomaly_type}",
    ]
    max_chars = max(24, int(w / 13))
    for idx, line in enumerate(lines):
        if len(line) > max_chars:
            line = line[: max_chars - 3] + "..."
        cv2.putText(
            out,
            line,
            (12, 25 + idx * 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56 if w < 640 else 0.68,
            (245, 245, 245),
            2,
            cv2.LINE_AA,
        )
    cv2.putText(
        out,
        label,
        (12, h - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68 if w < 640 else 0.86,
        color,
        2,
        cv2.LINE_AA,
    )
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def extract_classification_frames(row: pd.Series, count: int = 3) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(row["video_path"]))
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []
    indices = np.linspace(0, max(0, total - 1), count + 2, dtype=int)[1:-1]
    frames = []
    truth = "Anomaly" if int(row["label"]) == 1 else "Normal"
    prediction = "Anomaly" if int(row["calibrated_pred_label"]) == 1 else "Normal"
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame_bgr = cap.read()
        if not ok:
            continue
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frames.append(
            draw_prediction_overlay(
                frame_rgb,
                video_name=str(row["video_name"]),
                anomaly_type=str(row["anomaly_type"]),
                truth=truth,
                prediction=prediction,
                score=float(row["calibrated_score"]),
                threshold=float(row["calibrated_threshold"]),
                error_type=str(row["calibrated_error_type"]),
            )
        )
    cap.release()
    return frames


def plot_classification_result_visualisation() -> pd.DataFrame:
    videos = pd.read_csv(BEST_TEST)
    selected = select_classification_cases(videos)
    selected.to_csv(OUT_DIR / "Figure_5_6_Classification_Result_Cases.csv", index=False, encoding="utf-8-sig")

    fig = plt.figure(figsize=(14.2, 8.8))
    grid = fig.add_gridspec(len(selected), 5, width_ratios=[1, 1, 1, 1.75, 0.95], hspace=0.42, wspace=0.28)
    for r, row in enumerate(selected.itertuples(index=False)):
        row_series = pd.Series(row._asdict())
        frames = extract_classification_frames(row_series, count=3)
        pred_is_anomaly = int(row.calibrated_pred_label) == 1
        color = "#d92d20" if pred_is_anomaly else "#16803c"
        pred_text = "ANOMALY" if pred_is_anomaly else "NORMAL"
        truth_text = "Anomaly" if int(row.label) == 1 else "Normal"

        for c in range(3):
            ax = fig.add_subplot(grid[r, c])
            ax.axis("off")
            if c < len(frames):
                ax.imshow(frames[c])
            ax.set_title(f"Frame {c + 1}", fontsize=9)

        text_ax = fig.add_subplot(grid[r, 3])
        text_ax.axis("off")
        detail_lines = [
            str(row.video_name),
            f"Class: {row.anomaly_type}",
            f"Truth: {truth_text}",
            f"Prediction: {pred_text}",
            f"Result type: {row.calibrated_error_type}",
            f"Calibrated score: {float(row.calibrated_score):.3f}",
            f"Threshold: {float(row.calibrated_threshold):.3f}",
        ]
        text_ax.text(
            0,
            0.70,
            "\n".join(textwrap.fill(line, width=34) for line in detail_lines),
            fontsize=8.4,
            va="center",
            wrap=True,
        )

        score_ax = fig.add_subplot(grid[r, 4])
        score = float(row.calibrated_score)
        threshold = float(row.calibrated_threshold)
        score_ax.barh([0], [score], color=color, height=0.35)
        score_ax.axvline(threshold, color="#111827", linestyle="--", linewidth=1.2)
        score_ax.set_xlim(0, 1)
        score_ax.set_ylim(-0.55, 0.55)
        score_ax.set_yticks([])
        score_ax.set_xlabel("Final score", fontsize=8.5)
        score_ax.set_title(pred_text, fontsize=9.2, color=color, fontweight="bold")
        score_ax.text(
            0.97,
            0.88,
            f"score {score:.3f}",
            transform=score_ax.transAxes,
            ha="right",
            va="center",
            fontsize=7.4,
        )
        score_ax.text(
            0.50,
            0.10,
            f"threshold {threshold:.3f}",
            transform=score_ax.transAxes,
            ha="center",
            va="center",
            fontsize=7.0,
            color="#111827",
        )

    fig.suptitle("Post-Classification Visualisation of Final Predictions", y=0.99, fontsize=14, fontweight="bold")
    fig.text(
        0.5,
        0.955,
        "Red indicates videos classified as anomaly; green indicates videos classified as normal.",
        ha="center",
        fontsize=9.6,
        color="#667085",
    )
    for suffix in ("png", "pdf"):
        fig.savefig(
            OUT_DIR / f"Figure_5_6_Classification_Result_Visualization.{suffix}",
            dpi=300,
            bbox_inches="tight",
        )
    plt.close(fig)
    return selected


def select_timeline_cases(df: pd.DataFrame) -> pd.DataFrame:
    preferred = [
        "Abuse049_x264.mp4",
        "Normal_Videos774_x264.mp4",
        "Robbery061_x264.mp4",
    ]
    rows = []
    for name in preferred:
        match = df[df["video_name"].eq(name)]
        if not match.empty:
            rows.append(match.iloc[0])

    have_types = {str(row["calibrated_error_type"]) for row in rows}
    fallbacks = [
        ("TP", df[df["calibrated_error_type"].eq("TP")].sort_values("calibrated_score", ascending=False)),
        ("FP", df[df["calibrated_error_type"].eq("FP")].sort_values("calibrated_score", ascending=False)),
        ("FN", df[df["calibrated_error_type"].eq("FN")].sort_values("calibrated_score", ascending=True)),
    ]
    for error_type, candidates in fallbacks:
        if error_type in have_types:
            continue
        for _, row in candidates.iterrows():
            if row["video_name"] not in {r["video_name"] for r in rows}:
                rows.append(row)
                have_types.add(error_type)
                break
    return pd.DataFrame(rows).head(3)


def plot_timeline() -> pd.DataFrame:
    videos = pd.read_csv(BEST_TEST)
    windows = pd.read_csv(WINDOW_TEST)
    selected = select_timeline_cases(videos)
    selected.to_csv(OUT_DIR / "Figure_5_7_Selected_Timeline_Cases.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(len(selected), 1, figsize=(10.8, 2.55 * len(selected)), sharex=False)
    if len(selected) == 1:
        axes = [axes]

    for ax, row in zip(axes, selected.itertuples()):
        part = windows[windows["video_name"].eq(row.video_name)].sort_values("window_idx")
        if part.empty:
            ax.text(0.5, 0.5, "No window scores available", ha="center", va="center")
            ax.set_axis_off()
            continue

        ax.plot(
            part["window_idx"],
            part["score_smoothed"],
            color="#1f6f8b",
            linewidth=2.0,
            label="Smoothed score",
        )
        ax.plot(
            part["window_idx"],
            part["score_raw"],
            color="#98a2b3",
            linewidth=1.0,
            alpha=0.75,
            label="Raw score",
        )
        threshold = float(row.window_threshold_enter)
        ax.axhline(threshold, color="#d92d20", linestyle="--", linewidth=1.2, label="Window threshold")
        ax.fill_between(
            part["window_idx"],
            0,
            part["score_smoothed"],
            where=part["score_smoothed"].astype(float) >= threshold,
            color="#d92d20",
            alpha=0.14,
        )
        ax.set_ylim(0, 1.02)
        ax.set_ylabel("Score", fontsize=10)
        ax.tick_params(axis="both", labelsize=9)
        ax.grid(axis="y", alpha=0.22)
        ax.set_title(
            f"{row.calibrated_error_type}: {row.video_name} | {row.anomaly_type} | "
            f"calibrated={float(row.calibrated_score):.3f}, threshold={float(row.calibrated_threshold):.3f}",
            fontsize=10.5,
            loc="left",
            pad=7,
        )

    axes[-1].set_xlabel("Temporal window index", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncols=3, bbox_to_anchor=(0.5, 1.015))
    fig.suptitle("Representative Window-level Anomaly Score Timelines", y=1.065, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(OUT_DIR / "Figure_5_7_Window_Level_Timeline.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return selected


def write_captions() -> None:
    lines = ["# Chapter 5 Figure and Table Captions", ""]
    for label, caption in CAPTIONS:
        lines.append(f"**{label}.** {caption}")
        lines.append("")
    (OUT_DIR / "Chapter5_Captions.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ensure_output_dir()
    table = write_design_table()
    copy_existing_figures()
    classification_cases = plot_classification_result_visualisation()
    selected = plot_timeline()
    write_captions()
    print(f"[OK] Chapter 5 assets written to {OUT_DIR}")
    print(f"[OK] Table rows: {len(table)}")
    print("[OK] Classification cases: " + ", ".join(classification_cases["video_name"].astype(str).tolist()))
    print("[OK] Timeline cases: " + ", ".join(selected["video_name"].astype(str).tolist()))


if __name__ == "__main__":
    main()
