from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.round11_quality_calibrator import FEATURE_COLUMNS, prepare_features


def load_manifest(manifest_path: str) -> dict:
    return json.loads(Path(manifest_path).read_text(encoding="utf-8"))


def apply_final_decision(input_csv: str, manifest_path: str, output_csv: str) -> None:
    manifest = load_manifest(manifest_path)
    model_path = Path(manifest["quality_calibrator"]["model_file"])
    if not model_path.exists() and not model_path.is_absolute():
        model_path = Path(manifest_path).parent / model_path.name

    with model_path.open("rb") as f:
        calibrator = pickle.load(f)

    df = pd.read_csv(input_csv)
    prepared = prepare_features(df)
    missing = [col for col in FEATURE_COLUMNS if col not in prepared.columns]
    if missing:
        raise ValueError(f"Missing required final decision features: {missing}")

    probs = calibrator.predict_proba(prepared[FEATURE_COLUMNS])[:, 1]
    threshold = float(manifest["quality_calibrator"]["threshold"])
    out = df.copy()
    out["final_anomaly_score"] = probs
    out["final_threshold"] = threshold
    out["final_pred_label"] = (probs >= threshold).astype(int)
    out["final_pred_name"] = np.where(out["final_pred_label"].eq(1), "Anomaly", "Normal")
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False)
    print(f"[OK] Final realtime decisions: {output_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Apply exported final realtime decision calibrator to video-level rows.")
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--manifest", default="outputs/final_realtime_model/final_model_manifest.json")
    parser.add_argument("--output-csv", required=True)
    args = parser.parse_args()
    apply_final_decision(args.input_csv, args.manifest, args.output_csv)
