from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, fbeta_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.utils import ensure_dir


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


def build_models() -> dict[str, Pipeline | RandomForestClassifier]:
    return {
        "logistic": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)),
            ]
        ),
        "random_forest": Pipeline(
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
        ),
    }


def metric_row(labels: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    preds = (probs >= float(threshold)).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    try:
        auc = float(roc_auc_score(labels, probs))
    except ValueError:
        auc = 0.5
    return {
        "num_videos": int(len(labels)),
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
        "calibrator_threshold": float(threshold),
    }


def select_threshold(labels: np.ndarray, probs: np.ndarray, fp_budget: int) -> dict:
    rows = []
    for threshold in np.arange(0.05, 0.951, 0.005):
        rows.append(metric_row(labels, probs, float(round(threshold, 3))))
    grid = pd.DataFrame(rows)
    candidates = grid[grid["fp"] <= int(fp_budget)].copy()
    if len(candidates) == 0:
        candidates = grid.copy()
    selected = candidates.sort_values(
        ["f_beta", "recall", "precision", "fp", "fn", "calibrator_threshold"],
        ascending=[False, False, False, True, True, False],
    ).iloc[0]
    return selected.to_dict()


def threshold_grid(labels: np.ndarray, probs: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        [metric_row(labels, probs, float(round(threshold, 3))) for threshold in np.arange(0.05, 0.951, 0.005)]
    )


def add_predictions(df: pd.DataFrame, probs: np.ndarray, threshold: float) -> pd.DataFrame:
    out = df.copy()
    out["calibrated_score"] = probs
    out["calibrated_threshold"] = float(threshold)
    out["calibrated_pred_label"] = (probs >= float(threshold)).astype(int)
    out["calibrated_error_type"] = "TN"
    out.loc[out["label"].eq(1) & out["calibrated_pred_label"].eq(1), "calibrated_error_type"] = "TP"
    out.loc[out["label"].eq(0) & out["calibrated_pred_label"].eq(1), "calibrated_error_type"] = "FP"
    out.loc[out["label"].eq(1) & out["calibrated_pred_label"].eq(0), "calibrated_error_type"] = "FN"
    return out


def load_split(path: str, split: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "split" in df.columns:
        df = df[df["split"].eq(split)].copy()
    if len(df) == 0:
        raise RuntimeError(f"No rows found for split={split} in {path}")
    return prepare_features(df.reset_index(drop=True))


def main(val_audit_csv: str, test_audit_csv: str, output_dir: str) -> None:
    val_df = load_split(val_audit_csv, "val")
    test_df = load_split(test_audit_csv, "test")
    x_val = val_df[FEATURE_COLUMNS]
    y_val = val_df["label"].to_numpy(dtype=int)
    x_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["label"].to_numpy(dtype=int)

    out_dir = ensure_dir(output_dir)
    summary_rows = []
    models = build_models()
    for model_name, model in models.items():
        model.fit(x_val, y_val)
        val_probs = model.predict_proba(x_val)[:, 1]
        test_probs = model.predict_proba(x_test)[:, 1]
        threshold_grid(y_val, val_probs).to_csv(Path(out_dir) / f"{model_name}_val_threshold_grid.csv", index=False)

        pd.DataFrame(
            {
                "feature": FEATURE_COLUMNS,
            }
        ).to_csv(Path(out_dir) / f"{model_name}_features.csv", index=False)

        for fp_budget in [30, 32, 34, 36, 38, 40, 45]:
            selected_val = select_threshold(y_val, val_probs, fp_budget)
            threshold = float(selected_val["calibrator_threshold"])
            test_metrics = metric_row(y_test, test_probs, threshold)
            selected_val["model"] = model_name
            selected_val["fp_budget"] = fp_budget
            selected_val["split"] = "val"
            test_metrics["model"] = model_name
            test_metrics["fp_budget"] = fp_budget
            test_metrics["split"] = "test"
            summary_rows.append(selected_val)
            summary_rows.append(test_metrics)

            pd.DataFrame([selected_val]).to_csv(Path(out_dir) / f"{model_name}_selected_val_fp{fp_budget}.csv", index=False)
            pd.DataFrame([test_metrics]).to_csv(Path(out_dir) / f"{model_name}_test_fp{fp_budget}.csv", index=False)
            add_predictions(val_df, val_probs, threshold).to_csv(
                Path(out_dir) / f"{model_name}_val_video_scores_fp{fp_budget}.csv",
                index=False,
            )
            add_predictions(test_df, test_probs, threshold).to_csv(
                Path(out_dir) / f"{model_name}_test_video_scores_fp{fp_budget}.csv",
                index=False,
            )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(Path(out_dir) / "quality_calibrator_summary.csv", index=False)
    print(summary[[
        "model",
        "fp_budget",
        "split",
        "f_beta",
        "precision",
        "recall",
        "fp",
        "fn",
        "calibrator_threshold",
    ]].to_string(index=False))
    print(f"[OK] Round 11 quality calibrator outputs: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Round 11 lightweight quality calibrator.")
    parser.add_argument("--val-audit-csv", default="outputs/optimization_rounds/round_010/round_010_video_audit.csv")
    parser.add_argument("--test-audit-csv", default="outputs/optimization_rounds/round_010/round_010_video_audit.csv")
    parser.add_argument("--output-dir", default="outputs/optimization_rounds/round_011_quality_calibrator")
    args = parser.parse_args()
    main(
        val_audit_csv=args.val_audit_csv,
        test_audit_csv=args.test_audit_csv,
        output_dir=args.output_dir,
    )
