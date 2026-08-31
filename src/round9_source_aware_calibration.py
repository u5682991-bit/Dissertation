from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, fbeta_score, f1_score, precision_score, recall_score, roc_auc_score

from src.utils import ensure_dir


def load_scores(scores_csv: str, mixed_index_csv: str, split: str) -> pd.DataFrame:
    scores = pd.read_csv(scores_csv).copy()
    scores["split"] = split
    mixed = pd.read_csv(mixed_index_csv)[["video_name", "feature_source"]]
    out = scores.merge(mixed, on="video_name", how="left")
    if out["feature_source"].isna().any():
        missing = out[out["feature_source"].isna()]["video_name"].head(10).tolist()
        raise RuntimeError(f"Missing feature_source for videos: {missing}")
    return out


def evaluate_rule(
    df: pd.DataFrame,
    hybrid_video_threshold: float,
    fallback_video_threshold: float,
    hybrid_short_threshold: float,
    fallback_short_threshold: float,
    short_video_max_windows: int,
    short_video_min_consecutive: int,
    min_consecutive_enter: int,
) -> dict:
    labels = df["label"].to_numpy(dtype=int)
    scores = df["video_score"].to_numpy(dtype=float)
    max_consecutive = df["max_consecutive_anomaly"].to_numpy(dtype=int)
    num_windows = df["num_windows"].to_numpy(dtype=int)
    is_fallback = df["feature_source"].eq("scene_fallback").to_numpy()

    video_thresholds = np.where(is_fallback, fallback_video_threshold, hybrid_video_threshold)
    short_thresholds = np.where(is_fallback, fallback_short_threshold, hybrid_short_threshold)

    base_pred = (scores >= video_thresholds) & (max_consecutive >= int(min_consecutive_enter))
    rescue_pred = (
        (~base_pred)
        & (num_windows <= int(short_video_max_windows))
        & (scores >= short_thresholds)
        & (max_consecutive >= int(short_video_min_consecutive))
    )
    preds = (base_pred | rescue_pred).astype(int)

    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    try:
        auc = float(roc_auc_score(labels, scores))
    except ValueError:
        auc = 0.5

    return {
        "num_videos": int(len(df)),
        "auc": auc,
        "accuracy": float((preds == labels).mean()),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "f_beta": float(fbeta_score(labels, preds, beta=2.0, zero_division=0)),
        "beta": 2.0,
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "hybrid_video_threshold": float(hybrid_video_threshold),
        "fallback_video_threshold": float(fallback_video_threshold),
        "hybrid_short_threshold": float(hybrid_short_threshold),
        "fallback_short_threshold": float(fallback_short_threshold),
        "short_video_max_windows": int(short_video_max_windows),
        "short_video_min_consecutive": int(short_video_min_consecutive),
        "min_consecutive_enter": int(min_consecutive_enter),
    }


def apply_rule(df: pd.DataFrame, rule: pd.Series) -> pd.DataFrame:
    out = df.copy()
    is_fallback = out["feature_source"].eq("scene_fallback")
    video_threshold = np.where(
        is_fallback,
        float(rule["fallback_video_threshold"]),
        float(rule["hybrid_video_threshold"]),
    )
    short_threshold = np.where(
        is_fallback,
        float(rule["fallback_short_threshold"]),
        float(rule["hybrid_short_threshold"]),
    )
    scores = out["video_score"].astype(float).to_numpy()
    max_consecutive = out["max_consecutive_anomaly"].astype(int).to_numpy()
    num_windows = out["num_windows"].astype(int).to_numpy()
    base_pred = (scores >= video_threshold) & (max_consecutive >= int(rule["min_consecutive_enter"]))
    rescue_pred = (
        (~base_pred)
        & (num_windows <= int(rule["short_video_max_windows"]))
        & (scores >= short_threshold)
        & (max_consecutive >= int(rule["short_video_min_consecutive"]))
    )
    out["source_aware_video_threshold"] = video_threshold
    out["source_aware_short_threshold"] = short_threshold
    out["source_aware_base_pred_label"] = base_pred.astype(int)
    out["source_aware_short_video_rescue"] = rescue_pred.astype(int)
    out["source_aware_pred_label"] = (base_pred | rescue_pred).astype(int)
    out["source_aware_error_type"] = "TN"
    out.loc[out["label"].eq(1) & out["source_aware_pred_label"].eq(1), "source_aware_error_type"] = "TP"
    out.loc[out["label"].eq(0) & out["source_aware_pred_label"].eq(1), "source_aware_error_type"] = "FP"
    out.loc[out["label"].eq(1) & out["source_aware_pred_label"].eq(0), "source_aware_error_type"] = "FN"
    return out


def select_rule(grid: pd.DataFrame, fp_budget: int) -> pd.Series:
    candidates = grid[grid["fp"] <= int(fp_budget)].copy()
    if len(candidates) == 0:
        candidates = grid.copy()
    return candidates.sort_values(
        [
            "f_beta",
            "recall",
            "precision",
            "fp",
            "fn",
            "fallback_video_threshold",
            "fallback_short_threshold",
        ],
        ascending=[False, False, False, True, True, False, False],
    ).iloc[0]


def main(
    val_scores_csv: str,
    test_scores_csv: str,
    mixed_index_csv: str,
    output_dir: str,
) -> None:
    val_df = load_scores(val_scores_csv, mixed_index_csv, "val")
    test_df = load_scores(test_scores_csv, mixed_index_csv, "test")

    hybrid_video_thresholds = [round(float(x), 3) for x in np.arange(0.65, 0.901, 0.025)]
    fallback_video_thresholds = [round(float(x), 3) for x in np.arange(0.65, 0.951, 0.025)]
    hybrid_short_thresholds = [round(float(x), 3) for x in np.arange(0.55, 0.776, 0.025)]
    fallback_short_thresholds = [round(float(x), 3) for x in np.arange(0.65, 0.951, 0.025)]

    rows = []
    for hybrid_v in hybrid_video_thresholds:
        for fallback_v in fallback_video_thresholds:
            for hybrid_s in hybrid_short_thresholds:
                for fallback_s in fallback_short_thresholds:
                    rows.append(
                        evaluate_rule(
                            val_df,
                            hybrid_video_threshold=hybrid_v,
                            fallback_video_threshold=fallback_v,
                            hybrid_short_threshold=hybrid_s,
                            fallback_short_threshold=fallback_s,
                            short_video_max_windows=6,
                            short_video_min_consecutive=1,
                            min_consecutive_enter=2,
                        )
                    )

    grid = pd.DataFrame(rows)
    out_dir = ensure_dir(output_dir)
    grid.to_csv(Path(out_dir) / "source_aware_val_grid.csv", index=False)

    summary_rows = []
    for fp_budget in [36, 40, 45]:
        selected_val = select_rule(grid, fp_budget)
        test_metrics = evaluate_rule(
            test_df,
            hybrid_video_threshold=float(selected_val["hybrid_video_threshold"]),
            fallback_video_threshold=float(selected_val["fallback_video_threshold"]),
            hybrid_short_threshold=float(selected_val["hybrid_short_threshold"]),
            fallback_short_threshold=float(selected_val["fallback_short_threshold"]),
            short_video_max_windows=int(selected_val["short_video_max_windows"]),
            short_video_min_consecutive=int(selected_val["short_video_min_consecutive"]),
            min_consecutive_enter=int(selected_val["min_consecutive_enter"]),
        )
        selected_val.to_frame().T.to_csv(Path(out_dir) / f"selected_val_fp{fp_budget}.csv", index=False)
        pd.DataFrame([test_metrics]).to_csv(Path(out_dir) / f"test_fp{fp_budget}.csv", index=False)
        apply_rule(val_df, selected_val).to_csv(Path(out_dir) / f"val_video_scores_fp{fp_budget}.csv", index=False)
        apply_rule(test_df, pd.Series(test_metrics)).to_csv(Path(out_dir) / f"test_video_scores_fp{fp_budget}.csv", index=False)
        summary_rows.append({"fp_budget": fp_budget, "split": "val", **selected_val.to_dict()})
        summary_rows.append({"fp_budget": fp_budget, "split": "test", **test_metrics})

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(Path(out_dir) / "source_aware_selected_summary.csv", index=False)
    print(summary[[
        "fp_budget",
        "split",
        "f_beta",
        "precision",
        "recall",
        "fp",
        "fn",
        "hybrid_video_threshold",
        "fallback_video_threshold",
        "hybrid_short_threshold",
        "fallback_short_threshold",
    ]].to_string(index=False))
    print(f"[OK] Source-aware calibration outputs: {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Round 9 source-aware threshold calibration.")
    parser.add_argument("--val-scores-csv", default="outputs/optimization_rounds/round_007/predictions_mixed_scene_fallback/val_video_scores.csv")
    parser.add_argument("--test-scores-csv", default="outputs/optimization_rounds/round_007/predictions_mixed_scene_fallback/test_video_scores.csv")
    parser.add_argument("--mixed-index-csv", default="outputs/optimization_rounds/round_007/feature_index_mixed_hybrid_scene_fallback.csv")
    parser.add_argument("--output-dir", default="outputs/optimization_rounds/round_009_source_aware")
    args = parser.parse_args()
    main(
        val_scores_csv=args.val_scores_csv,
        test_scores_csv=args.test_scores_csv,
        mixed_index_csv=args.mixed_index_csv,
        output_dir=args.output_dir,
    )
