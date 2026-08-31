from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torchvision import transforms

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path.cwd() / ".ultralytics"))
from ultralytics import YOLO

from src.extract_features_mobilenetv3 import (
    FEATURE_DIM,
    MobileNetV3LargeFeatureExtractor,
    build_sample_indices,
    choose_largest_person_box,
    make_feature_id,
)
from src.utils import ensure_dir, load_config, set_seed


ROI_SOURCE_DETECTED = 1
ROI_SOURCE_REUSED = 2
ROI_SOURCE_FULL_FRAME = 3


def crop_box(frame_rgb: np.ndarray, box: tuple[int, int, int, int]) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    h, w = frame_rgb.shape[:2]
    x1, y1, x2, y2 = box
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    return frame_rgb[y1:y2, x1:x2], (x1, y1, x2, y2)


def extract_video_features_scene_fallback(
    video_path: str,
    yolo: YOLO,
    feat_model: MobileNetV3LargeFeatureExtractor,
    device: torch.device,
    sample_fps: float,
    yolo_conf: float,
    person_class_id: int,
    min_box_area: int,
    image_size: int,
    max_frames: int,
    max_reuse_frames: int,
) -> dict[str, np.ndarray | int]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {
            "features": np.zeros((0, FEATURE_DIM), dtype=np.float32),
            "kept_frame_indices": np.zeros((0,), dtype=np.int64),
            "bbox_xyxy": np.zeros((0, 4), dtype=np.float32),
            "bbox_conf": np.zeros((0,), dtype=np.float32),
            "bbox_area": np.zeros((0,), dtype=np.float32),
            "roi_source": np.zeros((0,), dtype=np.int8),
            "sampled_frame_count": 0,
            "skipped_no_roi_count": 0,
            "reused_roi_count": 0,
            "full_frame_count": 0,
        }

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    src_fps = src_fps if src_fps and src_fps > 1e-3 else 25.0
    stride = max(1, int(round(src_fps / sample_fps)))
    target_indices = build_sample_indices(cap, stride, max_frames)

    preprocess = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    features: list[np.ndarray] = []
    kept_frame_indices: list[int] = []
    bbox_xyxy: list[tuple[float, float, float, float]] = []
    bbox_conf: list[float] = []
    bbox_area: list[float] = []
    roi_source: list[int] = []
    last_box: tuple[int, int, int, int] | None = None
    missing_since_valid = 0
    frame_idx = 0
    sampled_frame_count = 0
    skipped_no_roi_count = 0
    reused_roi_count = 0
    full_frame_count = 0
    yolo_device = 0 if device.type == "cuda" else "cpu"

    with torch.no_grad():
        while True:
            if target_indices is not None:
                if frame_idx >= len(target_indices):
                    break
                original_frame_idx = int(target_indices[frame_idx])
                cap.set(cv2.CAP_PROP_POS_FRAMES, original_frame_idx)
            else:
                original_frame_idx = frame_idx

            ok, frame_bgr = cap.read()
            if not ok:
                break
            if target_indices is None and frame_idx % stride != 0:
                frame_idx += 1
                continue

            sampled_frame_count += 1
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            result = yolo.predict(
                source=frame_rgb,
                conf=yolo_conf,
                classes=[person_class_id],
                verbose=False,
                device=yolo_device,
            )[0]

            box = choose_largest_person_box(result, min_box_area)
            source = ROI_SOURCE_DETECTED
            conf_value = 0.0
            if box is None:
                missing_since_valid += 1
                if last_box is not None and missing_since_valid <= max_reuse_frames:
                    box = last_box
                    source = ROI_SOURCE_REUSED
                    reused_roi_count += 1
                else:
                    source = ROI_SOURCE_FULL_FRAME
                    full_frame_count += 1
                    skipped_no_roi_count += 1
            else:
                last_box = box
                missing_since_valid = 0
                if result.boxes is not None and len(result.boxes) > 0:
                    xyxy = result.boxes.xyxy.cpu().numpy()
                    confs = result.boxes.conf.cpu().numpy()
                    target = np.array(box, dtype=np.float32)
                    diffs = np.abs(xyxy.astype(np.float32) - target[None, :]).sum(axis=1)
                    conf_value = float(confs[int(np.argmin(diffs))])

            if source == ROI_SOURCE_FULL_FRAME:
                roi = frame_rgb
                clipped_box = (0, 0, frame_rgb.shape[1], frame_rgb.shape[0])
            else:
                assert box is not None
                roi, clipped_box = crop_box(frame_rgb, box)
                if roi.size == 0:
                    roi = frame_rgb
                    clipped_box = (0, 0, frame_rgb.shape[1], frame_rgb.shape[0])
                    source = ROI_SOURCE_FULL_FRAME
                    full_frame_count += 1

            tensor = preprocess(roi).unsqueeze(0).to(device)
            feat = feat_model(tensor).squeeze(0).cpu().numpy().astype(np.float32)
            features.append(feat)
            kept_frame_indices.append(original_frame_idx)
            x1, y1, x2, y2 = clipped_box
            bbox_xyxy.append((float(x1), float(y1), float(x2), float(y2)))
            bbox_area.append(float(max(0, x2 - x1) * max(0, y2 - y1)))
            bbox_conf.append(conf_value if source == ROI_SOURCE_DETECTED else 0.0)
            roi_source.append(source)

            frame_idx += 1
            if target_indices is None and max_frames > 0 and sampled_frame_count >= max_frames:
                break

    cap.release()
    feature_arr = np.stack(features, axis=0) if features else np.zeros((0, FEATURE_DIM), dtype=np.float32)
    return {
        "features": feature_arr,
        "kept_frame_indices": np.asarray(kept_frame_indices, dtype=np.int64),
        "bbox_xyxy": np.asarray(bbox_xyxy, dtype=np.float32).reshape(-1, 4),
        "bbox_conf": np.asarray(bbox_conf, dtype=np.float32),
        "bbox_area": np.asarray(bbox_area, dtype=np.float32),
        "roi_source": np.asarray(roi_source, dtype=np.int8),
        "sampled_frame_count": int(sampled_frame_count),
        "skipped_no_roi_count": int(skipped_no_roi_count),
        "reused_roi_count": int(reused_roi_count),
        "full_frame_count": int(full_frame_count),
    }


def main(config_path: str, input_csv: str, output_dir: str, max_reuse_frames: int) -> None:
    cfg = load_config(config_path)
    set_seed(int(cfg["seed"]))
    ext_cfg = cfg["extract"]
    ucf_root = Path(cfg["paths"]["ucf_root"])
    output_path = ensure_dir(output_dir)
    feature_dir = ensure_dir(output_path / "features_scene_fallback_subset")
    index_path = output_path / "feature_index_scene_fallback_subset.csv"

    df = pd.read_csv(input_csv).drop_duplicates(subset=["video_path"]).reset_index(drop=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    yolo = YOLO(ext_cfg["yolo_model"])
    yolo.to(device)
    feat_model = MobileNetV3LargeFeatureExtractor().to(device).eval()

    rows = []
    start = time.time()
    for idx, row in df.iterrows():
        video_path = str(row["video_path"])
        split = str(row.get("split", "test"))
        label = int(row.get("label", 1))
        anomaly_type = str(row.get("anomaly_type", "Anomaly" if label == 1 else "Normal"))
        source_dir = str(row.get("source_dir", Path(video_path).parent.name))
        video_name = str(row.get("video_name", Path(video_path).name))
        feat_id = make_feature_id(video_path, ucf_root)
        feat_path = feature_dir / f"{feat_id}.npz"

        print(f"[{idx + 1}/{len(df)}] {video_name} extracting scene fallback...", flush=True)
        result = extract_video_features_scene_fallback(
            video_path=video_path,
            yolo=yolo,
            feat_model=feat_model,
            device=device,
            sample_fps=float(ext_cfg["sample_fps"]),
            yolo_conf=float(ext_cfg["yolo_conf"]),
            person_class_id=int(ext_cfg["person_class_id"]),
            min_box_area=int(ext_cfg["min_box_area"]),
            image_size=int(ext_cfg["image_size"]),
            max_frames=int(ext_cfg["max_frames_per_video"]),
            max_reuse_frames=max_reuse_frames,
        )
        features = result["features"]
        np.savez_compressed(
            feat_path,
            features=features,
            label=np.array([label], dtype=np.int64),
            kept_frame_indices=result["kept_frame_indices"],
            bbox_xyxy=result["bbox_xyxy"],
            bbox_conf=result["bbox_conf"],
            bbox_area=result["bbox_area"],
            roi_source=result["roi_source"],
            used_full_frame=(result["roi_source"] == ROI_SOURCE_FULL_FRAME).astype(np.int8),
            sampled_frame_count=np.array([result["sampled_frame_count"]], dtype=np.int64),
            skipped_no_roi_count=np.array([result["skipped_no_roi_count"]], dtype=np.int64),
            reused_roi_count=np.array([result["reused_roi_count"]], dtype=np.int64),
            full_frame_count=np.array([result["full_frame_count"]], dtype=np.int64),
            max_reuse_frames=np.array([max_reuse_frames], dtype=np.int64),
        )
        n_frames = int(features.shape[0])
        sampled = int(result["sampled_frame_count"])
        reused = int(result["reused_roi_count"])
        full_frame = int(result["full_frame_count"])
        rows.append(
            {
                "video_path": video_path,
                "feature_path": str(feat_path.resolve()),
                "label": label,
                "anomaly_type": anomaly_type,
                "source_dir": source_dir,
                "video_name": video_name,
                "split": split,
                "num_frames": n_frames,
                "sampled_frames": sampled,
                "skipped_no_roi": int(result["skipped_no_roi_count"]),
                "reused_roi": reused,
                "full_frame": full_frame,
                "person_or_reuse_ratio": float((n_frames - full_frame) / sampled) if sampled > 0 else 0.0,
                "full_frame_ratio": float(full_frame / n_frames) if n_frames > 0 else 0.0,
                "empty_features": int(n_frames == 0),
                "feature_dim": FEATURE_DIM,
                "model": "MobileNetV3-Large-SceneFallbackSubset",
                "fallback_policy": "reuse_last_valid_roi_else_full_frame",
                "max_reuse_frames": max_reuse_frames,
            }
        )

    index_df = pd.DataFrame(rows)
    index_df.to_csv(index_path, index=False)
    print(f"[OK] Saved subset feature index: {index_path}")
    print(f"[OK] Videos: {len(index_df)}, empty: {int(index_df['empty_features'].sum())}")
    print(f"[OK] Elapsed: {(time.time() - start) / 60.0:.2f} min")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--input-csv", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="outputs/optimization_rounds/round_004")
    parser.add_argument("--max-reuse-frames", type=int, default=12)
    args = parser.parse_args()
    main(args.config, args.input_csv, args.output_dir, max(0, int(args.max_reuse_frames)))
