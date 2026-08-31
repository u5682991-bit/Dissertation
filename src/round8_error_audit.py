from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.utils import ensure_dir


def load_thresholds(metrics_csv: str) -> dict[str, float | int]:
    row = pd.read_csv(metrics_csv).iloc[0]
    return {
        "video_threshold": float(row["video_threshold"]),
        "window_threshold_enter": float(row["window_threshold_enter"]),
        "window_threshold_exit": float(row["window_threshold_exit"]),
        "min_consecutive_enter": int(row["min_consecutive_enter"]),
        "short_video_max_windows": int(row["short_video_max_windows"]),
        "short_video_threshold": float(row["short_video_threshold"]),
        "short_video_min_consecutive": int(row["short_video_min_consecutive"]),
    }


def apply_decision(df: pd.DataFrame, thresholds: dict[str, float | int]) -> pd.DataFrame:
    out = df.copy()
    video_threshold = float(thresholds["video_threshold"])
    short_max_windows = int(thresholds["short_video_max_windows"])
    short_threshold = float(thresholds["short_video_threshold"])
    short_min_consecutive = int(thresholds["short_video_min_consecutive"])

    base_pred = (
        (out["video_score"].astype(float) >= video_threshold)
        & (out["max_consecutive_anomaly"].astype(int) >= out["min_consecutive_enter"].astype(int))
    )
    rescue_pred = (
        (out["num_windows"].astype(int) <= short_max_windows)
        & (out["video_score"].astype(float) >= short_threshold)
        & (out["max_consecutive_anomaly"].astype(int) >= short_min_consecutive)
    )

    out["audit_base_pred_label"] = base_pred.astype(int)
    out["audit_short_video_rescue"] = ((~base_pred) & rescue_pred).astype(int)
    out["audit_pred_label"] = (base_pred | rescue_pred).astype(int)
    out["audit_error_type"] = "TN"
    out.loc[(out["label"].eq(1)) & (out["audit_pred_label"].eq(1)), "audit_error_type"] = "TP"
    out.loc[(out["label"].eq(0)) & (out["audit_pred_label"].eq(1)), "audit_error_type"] = "FP"
    out.loc[(out["label"].eq(1)) & (out["audit_pred_label"].eq(0)), "audit_error_type"] = "FN"
    return out


def add_feature_metadata(df: pd.DataFrame, mixed_index_csv: str, fallback_index_csv: str) -> pd.DataFrame:
    mixed = pd.read_csv(mixed_index_csv)
    keep_cols = [
        "video_name",
        "feature_source",
        "original_feature_path",
        "feature_path",
        "num_frames",
        "sampled_frames",
        "skipped_no_roi",
        "reused_roi",
        "person_or_reuse_ratio",
        "reuse_ratio",
        "empty_features",
        "fallback_policy",
    ]
    keep_cols = [col for col in keep_cols if col in mixed.columns]
    mixed = mixed[keep_cols].rename(
        columns={
            "feature_path": "mixed_feature_path",
            "num_frames": "mixed_num_frames",
            "sampled_frames": "mixed_sampled_frames",
            "skipped_no_roi": "mixed_skipped_no_roi",
            "reused_roi": "mixed_reused_roi",
            "person_or_reuse_ratio": "mixed_person_or_reuse_ratio",
            "reuse_ratio": "mixed_reuse_ratio",
            "empty_features": "mixed_empty_features",
            "fallback_policy": "mixed_fallback_policy",
        }
    )
    out = df.merge(mixed, on="video_name", how="left")

    fallback = pd.read_csv(fallback_index_csv)
    fallback_keep = [
        "video_name",
        "num_frames",
        "sampled_frames",
        "skipped_no_roi",
        "reused_roi",
        "full_frame",
        "person_or_reuse_ratio",
        "full_frame_ratio",
        "empty_features",
        "fallback_policy",
    ]
    fallback_keep = [col for col in fallback_keep if col in fallback.columns]
    fallback = fallback[fallback_keep].rename(
        columns={
            "num_frames": "fallback_num_frames",
            "sampled_frames": "fallback_sampled_frames",
            "skipped_no_roi": "fallback_skipped_no_roi",
            "reused_roi": "fallback_reused_roi",
            "full_frame": "fallback_full_frame",
            "person_or_reuse_ratio": "fallback_person_or_reuse_ratio",
            "full_frame_ratio": "fallback_full_frame_ratio",
            "empty_features": "fallback_empty_features",
            "fallback_policy": "fallback_feature_policy",
        }
    )
    return out.merge(fallback, on="video_name", how="left")


def summarize_count(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    return (
        df.groupby(group_cols, dropna=False)
        .size()
        .reset_index(name="videos")
        .sort_values(group_cols + ["videos"], ascending=[True] * len(group_cols) + [False])
    )


def summarize_errors(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    errors = df[df["audit_error_type"].isin(["FP", "FN"])].copy()
    return {
        "summary_by_error_type": summarize_count(df, ["split", "audit_error_type"]),
        "errors_by_type_class_source": summarize_count(
            errors,
            ["split", "audit_error_type", "anomaly_type", "feature_source"],
        ),
        "errors_by_source_short": summarize_count(
            errors.assign(is_short_video=errors["num_windows"].astype(int) <= 6),
            ["split", "audit_error_type", "feature_source", "is_short_video"],
        ),
        "errors_by_rescue": summarize_count(
            errors,
            ["split", "audit_error_type", "audit_base_pred_label", "audit_short_video_rescue"],
        ),
    }


def write_outputs(df: pd.DataFrame, output_dir: str) -> None:
    out_dir = ensure_dir(output_dir)
    df.to_csv(Path(out_dir) / "round_008_video_audit.csv", index=False)
    df[df["audit_error_type"].isin(["FP", "FN"])].to_csv(
        Path(out_dir) / "round_008_errors.csv",
        index=False,
    )
    for name, summary in summarize_errors(df).items():
        summary.to_csv(Path(out_dir) / f"{name}.csv", index=False)

    numeric_cols = [
        "video_score",
        "num_windows",
        "max_consecutive_anomaly",
        "fallback_full_frame_ratio",
        "fallback_person_or_reuse_ratio",
    ]
    present = [col for col in numeric_cols if col in df.columns]
    quality = (
        df.groupby(["split", "audit_error_type", "feature_source"], dropna=False)[present]
        .agg(["count", "mean", "median", "min", "max"])
        .reset_index()
    )
    quality.columns = [
        "_".join(str(part) for part in col if str(part) != "")
        if isinstance(col, tuple)
        else str(col)
        for col in quality.columns
    ]
    quality.to_csv(Path(out_dir) / "summary_quality_by_error_source.csv", index=False)


def main(
    val_scores_csv: str,
    test_scores_csv: str,
    selected_val_csv: str,
    selected_test_csv: str,
    mixed_index_csv: str,
    fallback_index_csv: str,
    output_dir: str,
) -> None:
    thresholds = load_thresholds(selected_test_csv)
    val_thresholds = load_thresholds(selected_val_csv)
    comparable_keys = [
        "video_threshold",
        "short_video_max_windows",
        "short_video_threshold",
        "short_video_min_consecutive",
    ]
    for key in comparable_keys:
        if thresholds[key] != val_thresholds[key]:
            raise ValueError(f"Selected val/test threshold mismatch for {key}: {val_thresholds[key]} vs {thresholds[key]}")

    frames = []
    for split, path in [("val", val_scores_csv), ("test", test_scores_csv)]:
        split_df = pd.read_csv(path)
        split_df["split"] = split
        frames.append(split_df)
    df = pd.concat(frames, ignore_index=True)
    df = apply_decision(df, thresholds)
    df = add_feature_metadata(df, mixed_index_csv, fallback_index_csv)
    write_outputs(df, output_dir)

    counts = summarize_count(df, ["split", "audit_error_type"])
    print(counts.to_string(index=False))
    print(f"[OK] Round 8 audit outputs: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audit Round 7 FP<=40 errors by feature source and fallback quality.")
    parser.add_argument("--val-scores-csv", default="outputs/optimization_rounds/round_007/predictions_mixed_scene_fallback/val_video_scores.csv")
    parser.add_argument("--test-scores-csv", default="outputs/optimization_rounds/round_007/predictions_mixed_scene_fallback/test_video_scores.csv")
    parser.add_argument("--selected-val-csv", default="outputs/optimization_rounds/round_007/threshold_calibration_wide/selected_val_fp40.csv")
    parser.add_argument("--selected-test-csv", default="outputs/optimization_rounds/round_007/threshold_calibration_wide/test_fp40.csv")
    parser.add_argument("--mixed-index-csv", default="outputs/optimization_rounds/round_007/feature_index_mixed_hybrid_scene_fallback.csv")
    parser.add_argument("--fallback-index-csv", default="outputs/optimization_rounds/round_007/feature_index_scene_fallback_subset.csv")
    parser.add_argument("--output-dir", default="outputs/optimization_rounds/round_008")
    args = parser.parse_args()
    main(
        val_scores_csv=args.val_scores_csv,
        test_scores_csv=args.test_scores_csv,
        selected_val_csv=args.selected_val_csv,
        selected_test_csv=args.selected_test_csv,
        mixed_index_csv=args.mixed_index_csv,
        fallback_index_csv=args.fallback_index_csv,
        output_dir=args.output_dir,
    )
