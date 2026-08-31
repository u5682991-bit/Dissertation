from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, fbeta_score, precision_score, recall_score

from src.utils import ensure_dir


def evaluate_rule(
    df: pd.DataFrame,
    base_video_threshold: float,
    short_video_max_windows: int,
    short_video_threshold: float,
    short_video_min_consecutive: int,
) -> dict:
    labels = df["label"].to_numpy(dtype=int)
    video_scores = df["video_score"].to_numpy(dtype=float)
    num_windows = df["num_windows"].to_numpy(dtype=int)
    max_consecutive = df["max_consecutive_anomaly"].to_numpy(dtype=int)

    base_pred = video_scores >= float(base_video_threshold)
    if int(short_video_max_windows) > 0:
        rescue_pred = (
            (num_windows <= int(short_video_max_windows))
            & (video_scores >= float(short_video_threshold))
            & (max_consecutive >= int(short_video_min_consecutive))
        )
    else:
        rescue_pred = np.zeros_like(base_pred, dtype=bool)

    preds = (base_pred | rescue_pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()

    return {
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "fbeta": float(fbeta_score(labels, preds, beta=2.0, zero_division=0)),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def main(video_scores_csv: str, output_dir: str, target_recall: float) -> None:
    df = pd.read_csv(video_scores_csv)
    required = {"label", "video_score", "num_windows", "max_consecutive_anomaly"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    base_thresholds = [round(float(x), 3) for x in np.arange(0.88, 0.951, 0.005)]
    short_max_windows_list = [0, 2, 3, 4, 5, 6]
    short_thresholds = [round(float(x), 3) for x in np.arange(0.86, 0.921, 0.005)]
    short_min_consecutive_list = [1, 2, 3]

    results = []
    for base_th in base_thresholds:
        for short_max in short_max_windows_list:
            for short_th in short_thresholds:
                for short_min in short_min_consecutive_list:
                    metrics = evaluate_rule(df, base_th, short_max, short_th, short_min)
                    results.append(
                        {
                            "base_video_threshold": base_th,
                            "short_video_max_windows": int(short_max),
                            "short_video_threshold": short_th,
                            "short_video_min_consecutive": int(short_min),
                            "meets_target": int(metrics["recall"] >= target_recall),
                            **metrics,
                        }
                    )

    results_df = pd.DataFrame(results)
    out_dir = ensure_dir(output_dir)
    out_path = Path(out_dir) / "grid_search_short_video_results.csv"
    results_df.to_csv(out_path, index=False)

    meets = results_df[results_df["meets_target"] == 1].copy()
    if len(meets) > 0:
        best = meets.sort_values(
            [
                "fp",
                "fn",
                "f1",
                "fbeta",
                "short_video_max_windows",
                "short_video_threshold",
            ],
            ascending=[True, True, False, False, False, True],
        ).iloc[0]
    else:
        best = results_df.sort_values(["fbeta", "f1"], ascending=[False, False]).iloc[0]

    best_path = Path(out_dir) / "best_short_video_config.csv"
    pd.DataFrame([best]).to_csv(best_path, index=False)

    print(f"Saved full search: {out_path}")
    print(f"Saved best config: {best_path}")
    print(f"Total configs: {len(results_df)}")
    print(f"Configs meeting recall >= {target_recall:.3f}: {len(meets)}")
    print("\nBest config:")
    for key in [
        "base_video_threshold",
        "short_video_max_windows",
        "short_video_threshold",
        "short_video_min_consecutive",
        "recall",
        "precision",
        "f1",
        "fbeta",
        "fp",
        "fn",
        "tp",
        "tn",
    ]:
        print(f"  {key}: {best[key]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Search short-video rescue decision parameters.")
    parser.add_argument("--video-scores-csv", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--target-recall", type=float, default=0.75)
    args = parser.parse_args()
    main(args.video_scores_csv, args.output_dir, args.target_recall)
