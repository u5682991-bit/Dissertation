from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from tqdm import tqdm

from src.utils import load_config


def run_stage(cmd: list[str], cwd: Path, stage_name: str) -> None:
    print(f"\n[Stage] {stage_name}")
    process = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    assert process.stdout is not None
    for line in process.stdout:
        print(line.rstrip())

    return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"Stage failed: {stage_name}, return code={return_code}")


def main(config: str, split: str) -> None:
    project_root = Path(__file__).resolve().parents[1]
    python_exec = sys.executable
    cfg = load_config(project_root / config)
    output_root = Path(cfg["paths"]["output_root"])
    max_reuse_frames = str(int(cfg.get("extract", {}).get("max_reuse_frames", 12)))

    feature_index = output_root / "indices" / "feature_index_mobilenetv3_large_hybrid_roi.csv"
    run_dir = output_root / "lstm_hybrid_roi"
    checkpoint = run_dir / "checkpoints" / "best_lstm.pt"
    prediction_dir = output_root / "predictions"

    stages: list[tuple[str, list[str]]] = [
        (
            "Build Manifest",
            [python_exec, "-u", "-m", "src.build_manifest", "--config", config],
        ),
        (
            "Extract Features (MobileNetV3-Large Hybrid ROI)",
            [
                python_exec,
                "-u",
                "-m",
                "src.extract_features_mobilenetv3_hybrid_roi",
                "--config",
                config,
                "--max-reuse-frames",
                max_reuse_frames,
            ],
        ),
        (
            "Train LSTM",
            [
                python_exec,
                "-u",
                "-m",
                "src.train_lstm",
                "--config",
                config,
                "--feature-index",
                str(feature_index),
                "--run-dir",
                str(run_dir),
            ],
        ),
        (
            f"Predict ({split})",
            [
                python_exec,
                "-u",
                "-m",
                "src.predict",
                "--config",
                config,
                "--split",
                split,
                "--feature-index",
                str(feature_index),
                "--checkpoint",
                str(checkpoint),
                "--prediction-dir",
                str(prediction_dir),
            ],
        ),
        (
            f"Evaluate ({split})",
            [
                python_exec,
                "-u",
                "-m",
                "src.evaluate",
                "--config",
                config,
                "--split",
                split,
                "--prediction-dir",
                str(prediction_dir),
            ],
        ),
    ]

    with tqdm(total=len(stages), desc="Pipeline", unit="stage") as pbar:
        for stage_name, cmd in stages:
            pbar.set_postfix_str(stage_name)
            run_stage(cmd=cmd, cwd=project_root, stage_name=stage_name)
            pbar.update(1)

    print("\nPipeline completed successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    args = parser.parse_args()
    main(config=args.config, split=args.split)
