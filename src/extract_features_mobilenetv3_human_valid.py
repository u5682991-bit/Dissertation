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
    load_all_manifests,
    make_feature_id,
)
from src.utils import ensure_dir, load_config, set_seed


MODEL_NAME = "MobileNetV3-Large-HumanValid"
FEATURE_DIR_NAME = "features_mobilenetv3_large_human_valid"
INDEX_FILE_NAME = "feature_index_mobilenetv3_large_human_valid.csv"


def extract_video_features_human_valid(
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
) -> dict[str, np.ndarray | int]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {
            "features": np.zeros((0, FEATURE_DIM), dtype=np.float32),
            "kept_frame_indices": np.zeros((0,), dtype=np.int64),
            "bbox_xyxy": np.zeros((0, 4), dtype=np.float32),
            "bbox_conf": np.zeros((0,), dtype=np.float32),
            "bbox_area": np.zeros((0,), dtype=np.float32),
            "sampled_frame_count": 0,
            "skipped_no_person_count": 0,
            "skipped_yolo_error_count": 0,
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

    frame_idx = 0
    sampled_frame_count = 0
    skipped_no_person_count = 0
    skipped_yolo_error_count = 0
    failed_predict_count = 0
    yolo_device = 0 if device.type == "cuda" else "cpu"
    start_time = time.time()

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
            try:
                result = yolo.predict(
                    source=frame_rgb,
                    conf=yolo_conf,
                    classes=[person_class_id],
                    verbose=False,
                    device=yolo_device,
                )[0]
            except Exception:
                skipped_yolo_error_count += 1
                failed_predict_count += 1
                frame_idx += 1
                if failed_predict_count >= 20:
                    break
                continue

            box = choose_largest_person_box(result, min_box_area)
            if box is None:
                skipped_no_person_count += 1
                frame_idx += 1
                continue

            x1, y1, x2, y2 = box
            h, w = frame_rgb.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            roi = frame_rgb[y1:y2, x1:x2]
            if roi.size == 0:
                skipped_no_person_count += 1
                frame_idx += 1
                continue

            tensor = preprocess(roi).unsqueeze(0).to(device)
            feat = feat_model(tensor).squeeze(0).cpu().numpy().astype(np.float32)
            features.append(feat)
            kept_frame_indices.append(original_frame_idx)
            bbox_xyxy.append((float(x1), float(y1), float(x2), float(y2)))
            area = float(max(0, x2 - x1) * max(0, y2 - y1))
            bbox_area.append(area)

            conf_value = 0.0
            if result.boxes is not None and len(result.boxes) > 0:
                xyxy = result.boxes.xyxy.cpu().numpy()
                confs = result.boxes.conf.cpu().numpy()
                target = np.array([x1, y1, x2, y2], dtype=np.float32)
                diffs = np.abs(xyxy.astype(np.float32) - target[None, :]).sum(axis=1)
                conf_value = float(confs[int(np.argmin(diffs))])
            bbox_conf.append(conf_value)

            if len(features) % 200 == 0:
                elapsed = max(1e-6, time.time() - start_time)
                print(
                    f"    ...kept {len(features)} human frames | "
                    f"sampled {sampled_frame_count} | skipped no-person {skipped_no_person_count} | "
                    f"elapsed {elapsed:.1f}s | speed {len(features) / elapsed:.2f} fps"
                )
                sys.stdout.flush()

            frame_idx += 1
            if target_indices is None and max_frames > 0 and sampled_frame_count >= max_frames:
                break

    cap.release()

    if len(features) == 0:
        feature_arr = np.zeros((0, FEATURE_DIM), dtype=np.float32)
    else:
        feature_arr = np.stack(features, axis=0)

    return {
        "features": feature_arr,
        "kept_frame_indices": np.asarray(kept_frame_indices, dtype=np.int64),
        "bbox_xyxy": np.asarray(bbox_xyxy, dtype=np.float32).reshape(-1, 4),
        "bbox_conf": np.asarray(bbox_conf, dtype=np.float32),
        "bbox_area": np.asarray(bbox_area, dtype=np.float32),
        "sampled_frame_count": int(sampled_frame_count),
        "skipped_no_person_count": int(skipped_no_person_count),
        "skipped_yolo_error_count": int(skipped_yolo_error_count),
    }


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    set_seed(int(cfg["seed"]))

    paths = cfg["paths"]
    ext_cfg = cfg["extract"]

    output_root = ensure_dir(paths["output_root"])
    manifest_dir = Path(output_root) / "manifests"
    feature_dir = ensure_dir(Path(output_root) / FEATURE_DIR_NAME)
    index_dir = ensure_dir(Path(output_root) / "indices")

    all_df = load_all_manifests(manifest_dir)
    ucf_root = Path(paths["ucf_root"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'=' * 70}")
    print(f"{MODEL_NAME} feature extraction")
    print(f"{'=' * 70}")
    print("Policy: keep only frames with a valid YOLO person box; no full-frame fallback")
    print(f"Feature dim: {FEATURE_DIM}")
    print(f"sample_fps: {ext_cfg['sample_fps']}")
    print(f"max_frames_per_video: {ext_cfg['max_frames_per_video']}")
    print(f"min_box_area: {ext_cfg['min_box_area']}")
    print(f"Device: {device}")
    print(f"Feature output: {feature_dir}")
    print(f"Index output: {index_dir / INDEX_FILE_NAME}")
    print(f"{'=' * 70}\n")
    sys.stdout.flush()

    yolo = YOLO(ext_cfg["yolo_model"])
    yolo.to(device)
    feat_model = MobileNetV3LargeFeatureExtractor().to(device).eval()

    index_rows = []
    total_videos = len(all_df)
    total_start = time.time()

    for idx, (_, row) in enumerate(all_df.iterrows(), 1):
        video_path = row["video_path"]
        label = int(row["label"])
        split = row["split"]

        feat_id = make_feature_id(video_path, ucf_root)
        feat_path = feature_dir / f"{feat_id}.npz"

        if feat_path.exists():
            data = np.load(feat_path)
            n_frames = int(data["features"].shape[0])
            sampled = int(data["sampled_frame_count"]) if "sampled_frame_count" in data else n_frames
            skipped_no_person = int(data["skipped_no_person_count"]) if "skipped_no_person_count" in data else 0
            skipped_yolo_error = int(data["skipped_yolo_error_count"]) if "skipped_yolo_error_count" in data else 0
            print(
                f"[{idx}/{total_videos}] {Path(video_path).name:50s} | exists | "
                f"{n_frames:4d} kept | sampled {sampled:4d} | no-person {skipped_no_person:4d}"
            )
        else:
            video_name = Path(video_path).name
            print(f"[{idx}/{total_videos}] {video_name:50s} | extracting...", flush=True)
            video_start = time.time()
            result = extract_video_features_human_valid(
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
            )
            features = result["features"]
            n_frames = int(features.shape[0])
            sampled = int(result["sampled_frame_count"])
            skipped_no_person = int(result["skipped_no_person_count"])
            skipped_yolo_error = int(result["skipped_yolo_error_count"])
            np.savez_compressed(
                feat_path,
                features=features,
                label=np.array([label], dtype=np.int64),
                kept_frame_indices=result["kept_frame_indices"],
                bbox_xyxy=result["bbox_xyxy"],
                bbox_conf=result["bbox_conf"],
                bbox_area=result["bbox_area"],
                used_full_frame=np.zeros((n_frames,), dtype=np.int8),
                sampled_frame_count=np.array([sampled], dtype=np.int64),
                skipped_no_person_count=np.array([skipped_no_person], dtype=np.int64),
                skipped_yolo_error_count=np.array([skipped_yolo_error], dtype=np.int64),
            )
            elapsed = time.time() - video_start
            print(
                f"[{idx}/{total_videos}] {video_name:50s} | done | {n_frames:4d} kept | "
                f"sampled {sampled:4d} | no-person {skipped_no_person:4d} | {elapsed:.1f}s"
            )
            sys.stdout.flush()

        person_ratio = float(n_frames / sampled) if sampled > 0 else 0.0
        index_rows.append(
            {
                "video_path": video_path,
                "feature_path": str(feat_path.relative_to(output_root)),
                "label": label,
                "split": split,
                "num_frames": n_frames,
                "sampled_frames": sampled,
                "skipped_no_person": skipped_no_person,
                "skipped_yolo_error": skipped_yolo_error,
                "person_frame_ratio": person_ratio,
                "empty_features": int(n_frames == 0),
                "feature_dim": FEATURE_DIM,
                "model": MODEL_NAME,
                "fallback_policy": "skip_no_person",
            }
        )

    index_df = pd.DataFrame(index_rows)
    index_path = index_dir / INDEX_FILE_NAME
    index_df.to_csv(index_path, index=False)

    total_elapsed = time.time() - total_start
    print(f"\n{'=' * 70}")
    print("Human-valid feature extraction completed")
    print(f"{'=' * 70}")
    print(f"Videos: {len(index_df)}")
    print(f"Total kept human frames: {int(index_df['num_frames'].sum()):,}")
    print(f"Total sampled frames: {int(index_df['sampled_frames'].sum()):,}")
    print(f"Empty feature videos: {int(index_df['empty_features'].sum())}")
    print(f"Mean person frame ratio: {float(index_df['person_frame_ratio'].mean()):.3f}")
    print(f"Elapsed: {total_elapsed / 3600:.2f} hours")
    print(f"Feature directory: {feature_dir}")
    print(f"Feature index: {index_path}")
    print(f"{'=' * 70}\n")

    print("Next:")
    print(
        "  python -m src.train_lstm --config configs/default.yaml "
        f"--feature-index {index_path} --run-dir outputs/round15_mobilenetv3_human_valid_lstm"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=f"Extract {MODEL_NAME} video features")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Config file")
    args = parser.parse_args()
    main(args.config)
