from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
BEST_TEST = ROOT / "outputs/optimization_rounds/round_012_hard_negative/quality_calibrator_w3/random_forest_test_video_scores_fp38.csv"
WINDOW_TEST = ROOT / "outputs/optimization_rounds/round_012_hard_negative/predictions_weighted_hn_w3/test_window_scores.csv"
DEMO_FRAMES = ROOT / "outputs/final_realtime_model/demo_assets/demo_frames"
OUT_DIR = ROOT / "outputs/thesis_figures/round12_best"


def savefig(name: str) -> None:
    plt.tight_layout()
    plt.savefig(OUT_DIR / name, dpi=300, bbox_inches="tight")
    plt.close()


def format_case(row: pd.Series) -> str:
    truth = "Anomaly" if int(row["label"]) == 1 else "Normal"
    pred = "Anomaly" if int(row["calibrated_pred_label"]) == 1 else "Normal"
    return (
        f"{row['video_name']}\n"
        f"Class: {row['anomaly_type']} | Truth: {truth} | Pred: {pred} | {row['calibrated_error_type']}\n"
        f"Calibrated score: {float(row['calibrated_score']):.3f} / Threshold: {float(row['calibrated_threshold']):.3f}\n"
        f"Video score: {float(row['video_score']):.3f} | Confidence: {float(row['confidence']):.3f} | "
        f"Max consecutive anomaly windows: {int(row['max_consecutive_anomaly'])}"
    )


def demo_frame_paths(video_name: str) -> list[Path]:
    stem = Path(video_name).stem
    return [DEMO_FRAMES / f"{stem}_frame_{idx:02d}.jpg" for idx in range(3)]


def extract_video_frames(video_path: str, count: int = 3) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []
    indices = np.linspace(0, max(total - 1, 0), count + 2, dtype=int)[1:-1]
    frames: list[np.ndarray] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if ok:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def draw_score_bar(ax: plt.Axes, row: pd.Series) -> None:
    score = float(row["calibrated_score"])
    threshold = float(row["calibrated_threshold"])
    ax.barh([0], [score], height=0.32, color="#f58518" if int(row["calibrated_pred_label"]) else "#4c78a8")
    ax.axvline(threshold, color="black", linestyle="--", linewidth=1.4)
    ax.set_xlim(0, 1)
    ax.set_yticks([])
    ax.set_xlabel("Calibrated anomaly score")
    ax.text(score, 0.26, f"{score:.3f}", ha="center", va="bottom", fontsize=8)
    ax.text(threshold, -0.26, f"threshold {threshold:.3f}", ha="center", va="top", fontsize=8)


def plot_demo_case_gallery(df: pd.DataFrame) -> None:
    names = [
        "Abuse049_x264.mp4",
        "Shoplifting032_x264.mp4",
        "Stealing027_x264.mp4",
        "Fighting026_x264.mp4",
    ]
    rows = [df[df["video_name"].eq(name)].iloc[0] for name in names if df["video_name"].eq(name).any()]
    fig = plt.figure(figsize=(11.5, 9.2))
    grid = fig.add_gridspec(len(rows), 5, width_ratios=[1, 1, 1, 1.25, 0.9])
    for r, row in enumerate(rows):
        for c, frame_path in enumerate(demo_frame_paths(str(row["video_name"]))):
            ax = fig.add_subplot(grid[r, c])
            ax.axis("off")
            if frame_path.exists():
                ax.imshow(mpimg.imread(frame_path))
            ax.set_title(f"Frame {c + 1}", fontsize=9)
        text_ax = fig.add_subplot(grid[r, 3])
        text_ax.axis("off")
        text_ax.text(0, 0.65, format_case(row), fontsize=8.5, va="center", wrap=True)
        bar_ax = fig.add_subplot(grid[r, 4])
        draw_score_bar(bar_ax, row)
    fig.suptitle("Case-Based Explanation of Correct Anomaly Detections", y=0.995, fontsize=14)
    savefig("07_case_based_tp_explanation_gallery.png")


def plot_decision_margin(df: pd.DataFrame) -> None:
    plot_df = df.copy()
    plot_df["margin"] = plot_df["calibrated_score"].astype(float) - plot_df["calibrated_threshold"].astype(float)
    order = {"TN": 0, "FP": 1, "FN": 2, "TP": 3}
    colors = {"TN": "#4c78a8", "FP": "#e45756", "FN": "#b279a2", "TP": "#54a24b"}
    rng = np.random.default_rng(42)

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for error_type, group in plot_df.groupby("calibrated_error_type"):
        x = np.full(len(group), order[error_type], dtype=float) + rng.normal(0, 0.045, len(group))
        ax.scatter(x, group["margin"], s=28, alpha=0.75, color=colors[error_type], label=error_type)
    ax.axhline(0, color="black", linestyle="--", linewidth=1.2)
    ax.set_xticks(list(order.values()), labels=list(order.keys()))
    ax.set_ylabel("Score Margin above Decision Threshold")
    ax.set_title("Decision Margin Explains Confident and Borderline Predictions")
    ax.legend(frameon=False, ncols=4, loc="upper center")
    savefig("08_decision_margin_by_error_type.png")


def plot_error_case_gallery(df: pd.DataFrame) -> pd.DataFrame:
    fp = df[df["calibrated_error_type"].eq("FP")].sort_values("calibrated_score", ascending=False).head(2)
    fn = df[df["calibrated_error_type"].eq("FN")].sort_values("calibrated_score", ascending=True).head(2)
    cases = pd.concat([fp, fn], ignore_index=True)
    cases.to_csv(OUT_DIR / "intuitive_error_cases_fp_fn.csv", index=False)

    fig = plt.figure(figsize=(11.5, 8.2))
    grid = fig.add_gridspec(len(cases), 5, width_ratios=[1, 1, 1, 1.3, 0.9])
    for r, row in cases.iterrows():
        frames = extract_video_frames(str(row["video_path"]), count=3)
        for c in range(3):
            ax = fig.add_subplot(grid[r, c])
            ax.axis("off")
            if c < len(frames):
                ax.imshow(frames[c])
            ax.set_title(f"Sample {c + 1}", fontsize=9)
        text_ax = fig.add_subplot(grid[r, 3])
        text_ax.axis("off")
        text_ax.text(0, 0.65, format_case(row), fontsize=8.5, va="center", wrap=True)
        bar_ax = fig.add_subplot(grid[r, 4])
        draw_score_bar(bar_ax, row)
    fig.suptitle("Representative Error Cases: False Positives and False Negatives", y=0.995, fontsize=14)
    savefig("09_error_case_gallery_fp_fn.png")
    return cases


def plot_window_score_timelines(df: pd.DataFrame, cases: pd.DataFrame) -> None:
    if not WINDOW_TEST.exists():
        return
    windows = pd.read_csv(WINDOW_TEST)
    selected_names = [
        "Abuse049_x264.mp4",
        "Shoplifting032_x264.mp4",
        "Normal_Videos774_x264.mp4",
        "Robbery061_x264.mp4",
    ]
    selected = df[df["video_name"].isin(selected_names)].copy()
    if len(selected) < len(selected_names):
        selected = pd.concat([selected, cases], ignore_index=True).drop_duplicates("video_name").head(4)

    fig, axes = plt.subplots(len(selected), 1, figsize=(10.5, 2.35 * len(selected)), sharex=False)
    if len(selected) == 1:
        axes = [axes]
    for ax, row in zip(axes, selected.itertuples()):
        part = windows[windows["video_name"].eq(row.video_name)].sort_values("window_idx")
        if part.empty:
            ax.text(0.5, 0.5, "No window score file found", ha="center", va="center")
            continue
        ax.plot(part["window_idx"], part["score_smoothed"], color="#2f6f8f", linewidth=1.8, label="Smoothed window score")
        ax.plot(part["window_idx"], part["score_raw"], color="#a8b3c5", linewidth=0.9, alpha=0.7, label="Raw window score")
        ax.axhline(float(row.window_threshold_enter), color="#e45756", linestyle="--", linewidth=1.1, label="Window enter threshold")
        ax.fill_between(
            part["window_idx"],
            0,
            part["score_smoothed"],
            where=part["score_smoothed"].astype(float) >= float(row.window_threshold_enter),
            color="#e45756",
            alpha=0.16,
        )
        ax.set_ylim(0, 1.02)
        ax.set_ylabel("Score")
        ax.set_title(
            f"{row.video_name} | {row.anomaly_type} | {row.calibrated_error_type} | "
            f"calibrated={float(row.calibrated_score):.3f}, threshold={float(row.calibrated_threshold):.3f}",
            fontsize=9.5,
        )
        ax.grid(axis="y", alpha=0.25)
    axes[-1].set_xlabel("Temporal window index")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncols=3)
    fig.suptitle("Window-Level Temporal Score Timelines", y=0.995, fontsize=14)
    savefig("10_window_score_timeline_cases.png")


def update_readme(cases: pd.DataFrame) -> None:
    path = OUT_DIR / "README_intuitive_explainability.md"
    lines = [
        "# Intuitive Explainability Figures",
        "",
        "- `07_case_based_tp_explanation_gallery.png`: representative frames plus score bars for correctly detected anomaly videos.",
        "- `08_decision_margin_by_error_type.png`: each test video is positioned by score margin relative to the final threshold; points near zero are borderline decisions.",
        "- `09_error_case_gallery_fp_fn.png`: representative false-positive and false-negative videos with sampled frames and decision scores.",
        "- `10_window_score_timeline_cases.png`: temporal window score curves for representative TP, FP and FN videos.",
        "",
        "## Representative Error Cases",
    ]
    for row in cases.itertuples():
        lines.append(
            f"- {row.calibrated_error_type}: {row.video_name}, class={row.anomaly_type}, "
            f"score={row.calibrated_score:.3f}, threshold={row.calibrated_threshold:.3f}, "
            f"video_score={row.video_score:.3f}, max_consecutive={int(row.max_consecutive_anomaly)}."
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(BEST_TEST)
    plot_demo_case_gallery(df)
    plot_decision_margin(df)
    cases = plot_error_case_gallery(df)
    plot_window_score_timelines(df, cases)
    update_readme(cases)
    print(f"[OK] intuitive explainability figures written to {OUT_DIR}")


if __name__ == "__main__":
    main()
