from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.utils import ensure_dir


def add_feature_metadata(df: pd.DataFrame, mixed_index_csv: str, fallback_index_csv: str) -> pd.DataFrame:
    mixed = pd.read_csv(mixed_index_csv)
    mixed_cols = [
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
    mixed_cols = [col for col in mixed_cols if col in mixed.columns]
    mixed = mixed[mixed_cols].rename(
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
    out = df.merge(mixed, on=["video_name", "feature_source"], how="left")

    fallback = pd.read_csv(fallback_index_csv)
    fallback_cols = [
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
    fallback_cols = [col for col in fallback_cols if col in fallback.columns]
    fallback = fallback[fallback_cols].rename(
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


def write_outputs(df: pd.DataFrame, output_dir: str) -> None:
    out_dir = ensure_dir(output_dir)
    df.to_csv(Path(out_dir) / "round_010_video_audit.csv", index=False)
    errors = df[df["source_aware_error_type"].isin(["FP", "FN"])].copy()
    errors.to_csv(Path(out_dir) / "round_010_errors.csv", index=False)

    summaries = {
        "summary_by_error_type": summarize_count(df, ["split", "source_aware_error_type"]),
        "errors_by_type_class_source": summarize_count(
            errors,
            ["split", "source_aware_error_type", "anomaly_type", "feature_source"],
        ),
        "errors_by_source_short": summarize_count(
            errors.assign(is_short_video=errors["num_windows"].astype(int) <= 6),
            ["split", "source_aware_error_type", "feature_source", "is_short_video"],
        ),
        "errors_by_rescue": summarize_count(
            errors,
            ["split", "source_aware_error_type", "source_aware_base_pred_label", "source_aware_short_video_rescue"],
        ),
    }
    for name, summary in summaries.items():
        summary.to_csv(Path(out_dir) / f"{name}.csv", index=False)

    numeric_cols = [
        "video_score",
        "num_windows",
        "max_consecutive_anomaly",
        "fallback_full_frame_ratio",
        "fallback_person_or_reuse_ratio",
        "mixed_person_or_reuse_ratio",
        "mixed_reuse_ratio",
    ]
    present = [col for col in numeric_cols if col in df.columns]
    quality = (
        df.groupby(["split", "source_aware_error_type", "feature_source"], dropna=False)[present]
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
    mixed_index_csv: str,
    fallback_index_csv: str,
    output_dir: str,
) -> None:
    frames = []
    for split, path in [("val", val_scores_csv), ("test", test_scores_csv)]:
        df = pd.read_csv(path)
        df["split"] = split
        frames.append(df)
    combined = pd.concat(frames, ignore_index=True)
    combined = add_feature_metadata(combined, mixed_index_csv, fallback_index_csv)
    write_outputs(combined, output_dir)

    counts = summarize_count(combined, ["split", "source_aware_error_type"])
    print(counts.to_string(index=False))
    print(f"[OK] Round 10 audit outputs: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audit Round 9 source-aware FP<=36 errors.")
    parser.add_argument("--val-scores-csv", default="outputs/optimization_rounds/round_009_source_aware/val_video_scores_fp36.csv")
    parser.add_argument("--test-scores-csv", default="outputs/optimization_rounds/round_009_source_aware/test_video_scores_fp36.csv")
    parser.add_argument("--mixed-index-csv", default="outputs/optimization_rounds/round_007/feature_index_mixed_hybrid_scene_fallback.csv")
    parser.add_argument("--fallback-index-csv", default="outputs/optimization_rounds/round_007/feature_index_scene_fallback_subset.csv")
    parser.add_argument("--output-dir", default="outputs/optimization_rounds/round_010")
    args = parser.parse_args()
    main(
        val_scores_csv=args.val_scores_csv,
        test_scores_csv=args.test_scores_csv,
        mixed_index_csv=args.mixed_index_csv,
        fallback_index_csv=args.fallback_index_csv,
        output_dir=args.output_dir,
    )
