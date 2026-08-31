from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.utils import ensure_dir, load_config


def interpolate_window_score(
    frame_idx: int,
    total_frames: int,
    window_scores: list[float],
    warmup_frames: int = 0,
    warmup_baseline: float = 0.5,
) -> float:
    """Linearly interpolate score based on video progress."""
    if len(window_scores) == 0:
        return 0.5
    if len(window_scores) == 1:
        return window_scores[0]
    
    progress = frame_idx / max(1, total_frames - 1)
    window_pos = progress * (len(window_scores) - 1)
    
    lower_idx = int(window_pos)
    upper_idx = min(lower_idx + 1, len(window_scores) - 1)
    
    alpha = window_pos - lower_idx
    score = (1 - alpha) * window_scores[lower_idx] + alpha * window_scores[upper_idx]
    
    if warmup_frames > 0 and frame_idx < warmup_frames:
        alpha = float(frame_idx + 1) / float(max(1, warmup_frames))
        score = (1.0 - alpha) * warmup_baseline + alpha * score

    return float(np.clip(score, 0.0, 1.0))


def process_video_with_scores(
    input_video_path: str,
    window_scores: list[float],
    output_path: Path,
    video_name: str,
    threshold: float,
    warmup_seconds: float,
) -> None:
    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        print(f"❌ Cannot open video: {input_video_path}")
        return

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0

    # 使用 AVI 容器 + XVID 编码（原生支持，播放最流畅不卡顿）
    output_avi_path = str(output_path).replace(".mp4", ".avi")
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    out = cv2.VideoWriter(output_avi_path, fourcc, fps, (frame_width, frame_height))

    frame_idx = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    warmup_frames = int(max(0.0, warmup_seconds) * fps)

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        score = interpolate_window_score(
            frame_idx,
            total_frames,
            window_scores,
            warmup_frames=warmup_frames,
            warmup_baseline=0.5,
        )

        color = (0, 0, 255) if score >= threshold else (0, 255, 0)

        h, w = frame.shape[:2]

        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (400, 100), (40, 40, 40), -1)
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)

        score_text = f"Score: {score:.1%}"
        label_text = "ANOMALY" if score >= threshold else "NORMAL"
        threshold_text = f"Threshold: {threshold:.2f}"
        
        text_color = (0, 0, 255) if score > 0.5 else (0, 255, 0)
        font_scale = 0.8
        thickness = 2

        cv2.putText(
            frame,
            score_text,
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            text_color,
            thickness,
        )

        cv2.putText(
            frame,
            label_text,
            (20, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            text_color,
            thickness,
        )

        cv2.putText(
            frame,
            threshold_text,
            (20, 92),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 200, 200),
            1,
        )

        cv2.rectangle(frame, (10, 10), (400, 100), text_color, 2)

        out.write(frame)
        frame_idx += 1

    cap.release()
    out.release()
    print(f"   ✅ Saved: {Path(output_avi_path).name}")


def main(config_path: str, split: str, threshold: float | None = None, warmup_seconds: float = 1.5) -> None:
    cfg = load_config(config_path)
    paths = cfg["paths"]
    ev_cfg = cfg["eval"]
    output_root = Path(paths["output_root"])
    if threshold is None:
        threshold = float(ev_cfg.get("threshold", 0.5))

    pred_file = output_root / "predictions" / f"{split}_video_scores.csv"
    window_file = output_root / "predictions" / f"{split}_window_scores.csv"

    if not pred_file.exists() or not window_file.exists():
        raise FileNotFoundError(f"Prediction files not found for split={split}")

    df = pd.read_csv(pred_file)
    window_df = pd.read_csv(window_file)

    correct_anomalies = df[(df["label"] == 1) & (df["pred_label"] == 1)].copy()
    correct_anomalies = correct_anomalies.sort_values("score_smoothed", ascending=False)

    video_output_dir = ensure_dir(output_root / "demo_videos")

    print("\n" + "=" * 80)
    print(f"🎬 Generating Annotated Videos from Correctly Detected Anomalies ({split} Split)")
    print("=" * 80)
    print(f"Found {len(correct_anomalies)} correctly detected anomalies\n")
    print(f"Using display threshold: {threshold:.2f}")
    print(f"Using warm-up seconds: {warmup_seconds:.2f}\n")

    for _, row in tqdm(correct_anomalies.iterrows(), total=len(correct_anomalies), desc="Processing"):
        video_path = row["video_path"]
        video_name = Path(video_path).stem

        window_subset = window_df[window_df["video_path"] == video_path]
        scores = window_subset["score_smoothed"].tolist()

        if len(scores) == 0:
            scores = [row["score_smoothed"]]

        output_video_path = video_output_dir / f"{video_name}_annotated.mp4"

        process_video_with_scores(
            input_video_path=video_path,
            window_scores=scores,
            output_path=output_video_path,
            video_name=video_name,
            threshold=threshold,
            warmup_seconds=warmup_seconds,
        )

    print(f"\n✅ All videos saved to: {video_output_dir}")
    print(f"   Total videos generated: {len(list(video_output_dir.glob('*.avi')))}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--threshold", type=float, default=None, help="覆盖展示阈值，默认读取 eval.threshold")
    parser.add_argument("--warmup-seconds", type=float, default=1.5, help="开场分数渐入时长（秒）")
    args = parser.parse_args()
    main(args.config, args.split, threshold=args.threshold, warmup_seconds=args.warmup_seconds)
