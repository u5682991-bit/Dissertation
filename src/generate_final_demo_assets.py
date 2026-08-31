from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.generate_demo_videos import interpolate_window_score
from src.utils import ensure_dir


def draw_overlay(
    frame: np.ndarray,
    *,
    video_name: str,
    anomaly_type: str,
    final_score: float,
    window_score: float,
    threshold: float,
    pred_name: str,
) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    is_anomaly = final_score >= threshold
    color = (0, 0, 220) if is_anomaly else (30, 160, 60)
    bg = out.copy()
    panel_h = max(92, min(128, int(h * 0.28)))
    cv2.rectangle(bg, (0, 0), (w, panel_h), (20, 24, 31), -1)
    cv2.addWeighted(bg, 0.78, out, 0.22, 0, out)

    lines = [
        f"Final: {pred_name} | Score {final_score:.3f} | Th {threshold:.3f}",
        f"Window {window_score:.3f} | Type {anomaly_type}",
        f"Video: {video_name}",
    ]
    max_chars = max(24, int(w / 13))
    for idx, line in enumerate(lines):
        if len(line) > max_chars:
            line = line[: max_chars - 3] + "..."
        y = 27 + idx * 28
        scale = 0.58 if w < 640 else 0.72
        cv2.putText(out, line, (14, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (245, 245, 245), 2, cv2.LINE_AA)
    cv2.rectangle(out, (8, 8), (w - 8, panel_h - 8), color, 2)
    cv2.putText(
        out,
        "ANOMALY DETECTED" if is_anomaly else "NORMAL",
        (14, h - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72 if w < 640 else 0.9,
        color,
        2,
        cv2.LINE_AA,
    )
    return out


def make_video(
    row: pd.Series,
    window_scores: list[float],
    output_path: Path,
    warmup_seconds: float,
) -> bool:
    cap = cv2.VideoCapture(str(row["video_path"]))
    if not cap.isOpened():
        print(f"[WARN] Cannot open video: {row['video_path']}")
        return False

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 1e-3 else 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    warmup_frames = int(max(0.0, warmup_seconds) * fps)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        window_score = interpolate_window_score(
            frame_idx,
            total_frames,
            window_scores,
            warmup_frames=warmup_frames,
            warmup_baseline=0.5,
        )
        annotated = draw_overlay(
            frame,
            video_name=str(row["video_name"]),
            anomaly_type=str(row["anomaly_type"]),
            final_score=float(row["calibrated_score"]),
            window_score=float(window_score),
            threshold=float(row["calibrated_threshold"]),
            pred_name="ANOMALY" if int(row["calibrated_pred_label"]) == 1 else "NORMAL",
        )
        out.write(annotated)
        frame_idx += 1

    cap.release()
    out.release()
    return True


def make_frames(
    row: pd.Series,
    window_scores: list[float],
    output_dir: Path,
    frames_per_video: int,
) -> int:
    cap = cv2.VideoCapture(str(row["video_path"]))
    if not cap.isOpened():
        print(f"[WARN] Cannot open video: {row['video_path']}")
        return 0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        total_frames = 1
    indices = np.linspace(0, max(0, total_frames - 1), max(1, frames_per_video), dtype=int)

    output_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            continue
        window_score = interpolate_window_score(int(idx), total_frames, window_scores)
        annotated = draw_overlay(
            frame,
            video_name=str(row["video_name"]),
            anomaly_type=str(row["anomaly_type"]),
            final_score=float(row["calibrated_score"]),
            window_score=float(window_score),
            threshold=float(row["calibrated_threshold"]),
            pred_name="ANOMALY" if int(row["calibrated_pred_label"]) == 1 else "NORMAL",
        )
        stem = Path(str(row["video_name"])).stem
        out_path = output_dir / f"{stem}_frame_{count:02d}.jpg"
        cv2.imwrite(str(out_path), annotated)
        count += 1
    cap.release()
    return count


def make_playback_frames(
    row: pd.Series,
    window_scores: list[float],
    output_dir: Path,
    playback_fps: float,
    max_seconds: float,
) -> int:
    cap = cv2.VideoCapture(str(row["video_path"]))
    if not cap.isOpened():
        print(f"[WARN] Cannot open video: {row['video_path']}")
        return 0

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    source_fps = source_fps if source_fps and source_fps > 1e-3 else 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        total_frames = 1

    step = max(1, int(round(source_fps / max(1.0, playback_fps))))
    max_count = max(1, int(max_seconds * playback_fps))
    indices = list(range(0, total_frames, step))[:max_count]

    output_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    stem = Path(str(row["video_name"])).stem
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            continue
        window_score = interpolate_window_score(int(idx), total_frames, window_scores)
        annotated = draw_overlay(
            frame,
            video_name=str(row["video_name"]),
            anomaly_type=str(row["anomaly_type"]),
            final_score=float(row["calibrated_score"]),
            window_score=float(window_score),
            threshold=float(row["calibrated_threshold"]),
            pred_name="ANOMALY" if int(row["calibrated_pred_label"]) == 1 else "NORMAL",
        )
        out_path = output_dir / f"{stem}_play_{count:03d}.jpg"
        cv2.imwrite(str(out_path), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        count += 1
    cap.release()
    return count


def select_demo_rows(scores: pd.DataFrame, max_videos: int) -> pd.DataFrame:
    true_positive = scores[
        (scores["label"].astype(int) == 1)
        & (scores["calibrated_pred_label"].astype(int) == 1)
    ].copy()
    if len(true_positive) == 0:
        raise RuntimeError("No true-positive anomaly rows found for demo generation.")

    # Prefer diverse anomaly types before filling by confidence.
    top_per_type = (
        true_positive.sort_values("calibrated_score", ascending=False)
        .groupby("anomaly_type", dropna=False)
        .head(1)
        .sort_values("calibrated_score", ascending=False)
    )
    selected = top_per_type.head(max_videos)
    if len(selected) < max_videos:
        remaining = true_positive[~true_positive["video_name"].isin(selected["video_name"])]
        selected = pd.concat(
            [selected, remaining.sort_values("calibrated_score", ascending=False).head(max_videos - len(selected))],
            ignore_index=True,
        )
    return selected.head(max_videos).reset_index(drop=True)


def main(
    final_scores_csv: str,
    window_scores_csv: str,
    output_dir: str,
    max_videos: int,
    frames_per_video: int,
    playback_fps: float,
    playback_seconds: float,
    warmup_seconds: float,
) -> None:
    scores = pd.read_csv(final_scores_csv)
    windows = pd.read_csv(window_scores_csv)
    selected = select_demo_rows(scores, max_videos=max_videos)

    out_root = ensure_dir(output_dir)
    video_dir = ensure_dir(Path(out_root) / "demo_videos")
    frame_dir = ensure_dir(Path(out_root) / "demo_frames")
    playback_dir = ensure_dir(Path(out_root) / "demo_playback_frames")
    selected.to_csv(Path(out_root) / "selected_demo_videos.csv", index=False)

    generated_videos = 0
    generated_frames = 0
    generated_playback_frames = 0
    for _, row in tqdm(selected.iterrows(), total=len(selected), desc="Generating demo assets"):
        subset = windows[windows["video_path"].eq(row["video_path"])]
        window_scores = subset["score_smoothed"].astype(float).tolist()
        if not window_scores:
            window_scores = [float(row["video_score"])]
        stem = Path(str(row["video_name"])).stem
        video_path = video_dir / f"{stem}_final_demo.mp4"
        if make_video(row, window_scores, video_path, warmup_seconds=warmup_seconds):
            generated_videos += 1
        generated_frames += make_frames(row, window_scores, frame_dir, frames_per_video=frames_per_video)
        generated_playback_frames += make_playback_frames(
            row,
            window_scores,
            playback_dir,
            playback_fps=playback_fps,
            max_seconds=playback_seconds,
        )

    print(f"[OK] Demo videos: {generated_videos} -> {video_dir}")
    print(f"[OK] Demo frames: {generated_frames} -> {frame_dir}")
    print(f"[OK] Demo playback frames: {generated_playback_frames} -> {playback_dir}")
    print(f"[OK] Selection CSV: {Path(out_root) / 'selected_demo_videos.csv'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate final-model annotated anomaly demo videos and frames.")
    parser.add_argument("--final-scores-csv", default="outputs/optimization_rounds/round_012_hard_negative/quality_calibrator_w3/random_forest_test_video_scores_fp38.csv")
    parser.add_argument("--window-scores-csv", default="outputs/optimization_rounds/round_012_hard_negative/predictions_weighted_hn_w3/test_window_scores.csv")
    parser.add_argument("--output-dir", default="outputs/final_realtime_model/demo_assets")
    parser.add_argument("--max-videos", type=int, default=8)
    parser.add_argument("--frames-per-video", type=int, default=3)
    parser.add_argument("--playback-fps", type=float, default=10.0)
    parser.add_argument("--playback-seconds", type=float, default=12.0)
    parser.add_argument("--warmup-seconds", type=float, default=1.5)
    args = parser.parse_args()
    main(
        final_scores_csv=args.final_scores_csv,
        window_scores_csv=args.window_scores_csv,
        output_dir=args.output_dir,
        max_videos=max(1, args.max_videos),
        frames_per_video=max(1, args.frames_per_video),
        playback_fps=max(1.0, args.playback_fps),
        playback_seconds=max(1.0, args.playback_seconds),
        warmup_seconds=args.warmup_seconds,
    )
