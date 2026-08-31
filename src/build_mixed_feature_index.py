from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main(base_index: str, fallback_index: str, output_index: str, summary_path: str) -> None:
    base_df = pd.read_csv(base_index)
    fallback_df = pd.read_csv(fallback_index)

    required = {"video_name", "feature_path"}
    missing_base = required - set(base_df.columns)
    missing_fallback = required - set(fallback_df.columns)
    if missing_base:
        raise ValueError(f"Base index missing columns: {sorted(missing_base)}")
    if missing_fallback:
        raise ValueError(f"Fallback index missing columns: {sorted(missing_fallback)}")

    fallback_map = fallback_df.set_index("video_name")["feature_path"].to_dict()
    mixed_df = base_df.copy()
    if "empty_features" not in mixed_df.columns:
        raise ValueError("Base index must include empty_features.")

    empty_mask = mixed_df["empty_features"].astype(int).eq(1)
    missing_replacements = sorted(set(mixed_df.loc[empty_mask, "video_name"]) - set(fallback_map))
    if missing_replacements:
        raise RuntimeError(f"Missing fallback features for {len(missing_replacements)} videos: {missing_replacements[:10]}")

    mixed_df["original_feature_path"] = mixed_df["feature_path"]
    mixed_df["feature_source"] = "hybrid_roi"
    mixed_df.loc[empty_mask, "feature_path"] = mixed_df.loc[empty_mask, "video_name"].map(fallback_map)
    mixed_df.loc[empty_mask, "feature_source"] = "scene_fallback"
    mixed_df.loc[empty_mask, "empty_features"] = 0
    mixed_df.loc[empty_mask, "fallback_policy"] = "reuse_last_valid_roi_else_full_frame_for_original_empty"
    mixed_df.loc[empty_mask, "model"] = "Mixed-HybridROI-SceneFallback"

    output = Path(output_index)
    output.parent.mkdir(parents=True, exist_ok=True)
    mixed_df.to_csv(output, index=False)

    summary = (
        mixed_df.groupby(["split", "label", "feature_source"], dropna=False)
        .size()
        .reset_index(name="videos")
        .sort_values(["split", "label", "feature_source"])
    )
    summary_out = Path(summary_path)
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_out, index=False)
    print(f"[OK] Mixed index: {output}")
    print(f"[OK] Summary: {summary_out}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-index", default="outputs/indices/feature_index_mobilenetv3_large_hybrid_roi.csv")
    parser.add_argument("--fallback-index", default="outputs/optimization_rounds/round_007/feature_index_scene_fallback_subset.csv")
    parser.add_argument("--output-index", default="outputs/optimization_rounds/round_007/feature_index_mixed_hybrid_scene_fallback.csv")
    parser.add_argument("--summary-path", default="outputs/optimization_rounds/round_007/mixed_feature_index_summary.csv")
    args = parser.parse_args()
    main(args.base_index, args.fallback_index, args.output_index, args.summary_path)
