from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent
VIDEO_CSV = (
    ROOT
    / "outputs"
    / "optimization_rounds"
    / "round_012_hard_negative"
    / "quality_calibrator_w3"
    / "random_forest_test_video_scores_fp38.csv"
)
WINDOW_CSV = (
    ROOT
    / "outputs"
    / "optimization_rounds"
    / "round_012_hard_negative"
    / "predictions_weighted_hn_w3"
    / "test_window_scores.csv"
)
OUT_PATH = ROOT / "outputs" / "thesis_figures" / "round12_best" / "10_window_score_timeline_cases.png"

CASE_ORDER = [
    "Normal_Videos774_x264.mp4",
    "Abuse049_x264.mp4",
    "Robbery061_x264.mp4",
    "Shoplifting032_x264.mp4",
]


def main() -> None:
    videos = pd.read_csv(VIDEO_CSV)
    windows = pd.read_csv(WINDOW_CSV)

    selected = videos[videos["video_name"].isin(CASE_ORDER)].copy()
    order_map = {name: i for i, name in enumerate(CASE_ORDER)}
    selected["case_order"] = selected["video_name"].map(order_map)
    selected = selected.sort_values("case_order")

    if len(selected) != len(CASE_ORDER):
        found = set(selected["video_name"])
        missing = [name for name in CASE_ORDER if name not in found]
        raise ValueError(f"Missing case rows: {missing}")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 9,
        }
    )

    fig, axes = plt.subplots(len(selected), 1, figsize=(10.5, 9.2), sharex=False)
    fig.suptitle("Window-Level Temporal Score Timelines", y=0.982, fontsize=14, fontweight="bold")

    for ax, row in zip(axes, selected.itertuples(index=False)):
        part = windows[windows["video_name"].eq(row.video_name)].sort_values("window_idx")
        if part.empty:
            ax.text(0.5, 0.5, "No window scores available", ha="center", va="center")
        else:
            ax.plot(
                part["window_idx"],
                part["score_smoothed"],
                color="#28759a",
                linewidth=1.8,
                label="Smoothed window score",
            )
            ax.plot(
                part["window_idx"],
                part["score_raw"],
                color="#b8c1d0",
                linewidth=1.0,
                alpha=0.9,
                label="Raw window score",
            )
            threshold = float(row.window_threshold_enter)
            ax.axhline(
                threshold,
                color="#ff4d4d",
                linestyle="--",
                linewidth=1.1,
                label="Window enter threshold",
            )
            ax.fill_between(
                part["window_idx"],
                0,
                part["score_smoothed"].astype(float),
                where=part["score_smoothed"].astype(float) >= threshold,
                color="#ff6b6b",
                alpha=0.18,
                interpolate=True,
            )

        ax.set_ylim(0, 1.02)
        ax.set_ylabel("Score")
        ax.grid(axis="y", color="#d9dee7", linewidth=0.7, alpha=0.65)
        ax.set_title(
            f"{row.video_name} | {row.anomaly_type} | {row.calibrated_error_type} | "
            f"calibrated={float(row.calibrated_score):.3f}, "
            f"threshold={float(row.calibrated_threshold):.3f}",
            pad=6,
        )

    axes[-1].set_xlabel("Temporal window index")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.948),
        borderaxespad=0.0,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.91], h_pad=1.25)
    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Overwrote: {OUT_PATH}")


if __name__ == "__main__":
    main()
