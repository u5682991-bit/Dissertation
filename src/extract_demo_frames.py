from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.utils import ensure_dir, load_config


def extract_key_frames_with_detections(
    video_path: str,
    sample_fps: float,
    output_dir: Path,
    anomaly_score: float,
    video_name: str,
) -> None:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    src_fps = src_fps if src_fps and src_fps > 1e-3 else 25.0
    stride = max(1, int(round(src_fps / sample_fps)))

    frame_idx = 0
    key_frame_count = 0
    max_key_frames = 3

    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break

        if frame_idx % stride != 0:
            frame_idx += 1
            continue

        frame_with_text = frame_bgr.copy()
        h, w = frame_bgr.shape[:2]
        
        # 确定颜色（基于分数）
        color = (0, 0, 255) if anomaly_score > 0.5 else (0, 255, 0)
        
        # 在顶部显示分数（大字体）
        score_text = f"Score: {anomaly_score:.3f}"
        font_scale = 1.5
        thickness = 3
        text_size = cv2.getTextSize(score_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
        
        # 添加半透明背景框
        padding = 10
        pt1 = (10, 20 - text_size[1] - padding)
        pt2 = (20 + text_size[0] + padding, 20 + padding)
        bg_color = (0, 0, 139) if anomaly_score > 0.5 else (0, 100, 0)
        overlay = frame_with_text.copy()
        cv2.rectangle(overlay, pt1, pt2, bg_color, -1)
        cv2.addWeighted(overlay, 0.7, frame_with_text, 0.3, 0, frame_with_text)
        
        # 显示分数
        cv2.putText(
            frame_with_text,
            score_text,
            (20, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),  # 白色文本
            thickness,
        )
        
        # 在底部显示标签
        label_text = "ANOMALY DETECTED" if anomaly_score > 0.5 else "NORMAL"
        label_color = (0, 0, 255) if anomaly_score > 0.5 else (0, 255, 0)
        
        label_size = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)[0]
        label_pt1 = (10, h - 10 - label_size[1] - 5)
        label_pt2 = (20 + label_size[0] + 10, h - 10 + 5)
        label_overlay = frame_with_text.copy()
        cv2.rectangle(label_overlay, label_pt1, label_pt2, (50, 50, 50), -1)
        cv2.addWeighted(label_overlay, 0.6, frame_with_text, 0.4, 0, frame_with_text)
        
        cv2.putText(
            frame_with_text,
            label_text,
            (20, h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            label_color,
            2,
        )

        output_path = output_dir / f"{video_name}_frame_{key_frame_count:02d}.jpg"
        cv2.imwrite(str(output_path), frame_with_text)
        key_frame_count += 1

        frame_idx += 1
        if key_frame_count >= max_key_frames:
            break

    cap.release()


def main(config_path: str, split: str) -> None:
    cfg = load_config(config_path)
    paths = cfg["paths"]
    ext_cfg = cfg["extract"]

    output_root = Path(paths["output_root"])
    pred_file = output_root / "predictions" / f"{split}_video_scores.csv"

    if not pred_file.exists():
        raise FileNotFoundError(f"Prediction file not found: {pred_file}")

    df = pd.read_csv(pred_file)

    correct_anomalies = df[(df["label"] == 1) & (df["pred_label"] == 1)].copy()
    correct_anomalies = correct_anomalies.sort_values("score_smoothed", ascending=False)

    demo_dir = ensure_dir(output_root / "demo_frames")

    print("\n" + "=" * 80)
    print(f"[*] Extracting Keyframes from Correctly Detected Anomalies ({split} Split)")
    print("=" * 80)
    print(f"Found {len(correct_anomalies)} correctly detected anomalies\n")

    for _, row in tqdm(correct_anomalies.iterrows(), total=len(correct_anomalies), desc="Processing"):
        video_path = row["video_path"]
        score = row["score_smoothed"]
        video_name = Path(video_path).stem

        extract_key_frames_with_detections(
            video_path=video_path,
            sample_fps=float(ext_cfg["sample_fps"]),
            output_dir=demo_dir,
            anomaly_score=float(score),
            video_name=video_name,
        )

    print(f"\n[OK] Demo frames saved to: {demo_dir}")
    print(f"   Total frames extracted: {len(list(demo_dir.glob('*.jpg')))}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    args = parser.parse_args()
    main(args.config, args.split)
