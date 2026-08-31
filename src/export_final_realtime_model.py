from __future__ import annotations

import argparse
import json
import pickle
import shutil
from pathlib import Path

import pandas as pd

from src.round11_quality_calibrator import FEATURE_COLUMNS, build_models, load_split, prepare_features
from src.utils import ensure_dir


def main(
    audit_csv: str,
    output_dir: str,
    checkpoint: str,
    config: str,
    feature_index: str,
    selected_val_csv: str,
    selected_test_csv: str,
    threshold: float,
) -> None:
    out_dir = ensure_dir(output_dir)
    artifacts_dir = ensure_dir(Path(out_dir) / "artifacts")

    val_df = load_split(audit_csv, "val")
    x_val = val_df[FEATURE_COLUMNS]
    y_val = val_df["label"].to_numpy(dtype=int)

    model = build_models()["random_forest"]
    model.fit(x_val, y_val)

    calibrator_path = artifacts_dir / "quality_calibrator_random_forest.pkl"
    with calibrator_path.open("wb") as f:
        pickle.dump(model, f)

    checkpoint_src = Path(checkpoint)
    checkpoint_dst = artifacts_dir / "best_lstm.pt"
    shutil.copy2(checkpoint_src, checkpoint_dst)

    selected_val = pd.read_csv(selected_val_csv).iloc[0].to_dict()
    selected_test = pd.read_csv(selected_test_csv).iloc[0].to_dict()

    manifest = {
        "name": "ucf_all_anomaly_realtime_best",
        "version": "round_012_hn_w3_rf_fp38",
        "task": "binary video anomaly detection, 0=Normal, 1=Anomaly",
        "lstm_checkpoint": str(checkpoint_dst.as_posix()),
        "quality_calibrator": str(calibrator_path.as_posix()),
        "base_config": config,
        "feature_index_reference": feature_index,
        "feature_strategy": {
            "primary": "MobileNetV3-Large Hybrid ROI",
            "empty_feature_fallback": "scene fallback for original empty-feature videos",
            "mixed_index": "hybrid_roi for non-empty original features, scene_fallback for original empty features",
        },
        "source_aware_decision": {
            "hybrid_video_threshold": 0.7,
            "fallback_video_threshold": 0.925,
            "hybrid_short_threshold": 0.55,
            "fallback_short_threshold": 0.775,
            "short_video_max_windows": 6,
            "short_video_min_consecutive": 1,
            "min_consecutive_enter": 2,
            "note": "These are the source-aware thresholds selected before RandomForest quality calibration for the Round 12 w3 branch.",
        },
        "quality_calibrator": {
            "type": "sklearn Pipeline(SimpleImputer + RandomForestClassifier)",
            "threshold": float(threshold),
            "feature_columns": FEATURE_COLUMNS,
            "training_split": "val only",
            "model_file": str(calibrator_path.as_posix()),
        },
        "validation_metrics": selected_val,
        "test_metrics": selected_test,
        "recommended_operating_point": {
            "f_beta": float(selected_test["f_beta"]),
            "precision": float(selected_test["precision"]),
            "recall": float(selected_test["recall"]),
            "fp": int(float(selected_test["fp"])),
            "fn": int(float(selected_test["fn"])),
            "tp": int(float(selected_test["tp"])),
            "tn": int(float(selected_test["tn"])),
            "calibrator_threshold": float(threshold),
        },
        "reproduce_predictions": [
            "python -m src.predict --config outputs/bayesian_full_optimization/best/optimal_config.yaml --split val --feature-index outputs/optimization_rounds/round_007/feature_index_mixed_hybrid_scene_fallback.csv --checkpoint outputs/optimization_rounds/round_012_hard_negative/lstm_weighted_hn_w3/checkpoints/best_lstm.pt --prediction-dir outputs/optimization_rounds/round_012_hard_negative/predictions_weighted_hn_w3",
            "python -m src.predict --config outputs/bayesian_full_optimization/best/optimal_config.yaml --split test --feature-index outputs/optimization_rounds/round_007/feature_index_mixed_hybrid_scene_fallback.csv --checkpoint outputs/optimization_rounds/round_012_hard_negative/lstm_weighted_hn_w3/checkpoints/best_lstm.pt --prediction-dir outputs/optimization_rounds/round_012_hard_negative/predictions_weighted_hn_w3",
        ],
    }

    manifest_path = Path(out_dir) / "final_model_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    readme_path = Path(out_dir) / "README_FINAL_MODEL.md"
    readme_path.write_text(
        "\n".join(
            [
                "# Final Realtime Model",
                "",
                "Recommended branch: Round 12 hard-negative weight 3.0 + RandomForest quality calibrator FP<=38.",
                "",
                "## Metrics",
                "",
                f"- F2: {float(selected_test['f_beta']):.4f}",
                f"- Precision: {float(selected_test['precision']):.4f}",
                f"- Recall: {float(selected_test['recall']):.4f}",
                f"- FP/FN: {int(float(selected_test['fp']))}/{int(float(selected_test['fn']))}",
                "",
                "## Artifacts",
                "",
                "- `artifacts/best_lstm.pt`",
                "- `artifacts/quality_calibrator_random_forest.pkl`",
                "- `final_model_manifest.json`",
                "",
                "## Deployment Decision",
                "",
                "Use the LSTM to produce video/window scores, compute the source-aware quality features, then apply the RandomForest calibrator with threshold `0.305`.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    print(f"[OK] Exported final realtime model package: {out_dir}")
    print(f"[OK] Manifest: {manifest_path}")
    print(f"[OK] Calibrator: {calibrator_path}")
    print(f"[OK] Checkpoint copy: {checkpoint_dst}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export the selected realtime model package.")
    parser.add_argument("--audit-csv", default="outputs/optimization_rounds/round_012_hard_negative/round_012_audit_w3/round_010_video_audit.csv")
    parser.add_argument("--output-dir", default="outputs/final_realtime_model")
    parser.add_argument("--checkpoint", default="outputs/optimization_rounds/round_012_hard_negative/lstm_weighted_hn_w3/checkpoints/best_lstm.pt")
    parser.add_argument("--config", default="outputs/bayesian_full_optimization/best/optimal_config.yaml")
    parser.add_argument("--feature-index", default="outputs/optimization_rounds/round_007/feature_index_mixed_hybrid_scene_fallback.csv")
    parser.add_argument("--selected-val-csv", default="outputs/optimization_rounds/round_012_hard_negative/quality_calibrator_w3/random_forest_selected_val_fp38.csv")
    parser.add_argument("--selected-test-csv", default="outputs/optimization_rounds/round_012_hard_negative/quality_calibrator_w3/random_forest_test_fp38.csv")
    parser.add_argument("--threshold", type=float, default=0.305)
    args = parser.parse_args()
    main(
        audit_csv=args.audit_csv,
        output_dir=args.output_dir,
        checkpoint=args.checkpoint,
        config=args.config,
        feature_index=args.feature_index,
        selected_val_csv=args.selected_val_csv,
        selected_test_csv=args.selected_test_csv,
        threshold=args.threshold,
    )
