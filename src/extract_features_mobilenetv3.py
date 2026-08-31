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
from torchvision import models, transforms

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path.cwd() / ".ultralytics"))
from ultralytics import YOLO

from src.utils import ensure_dir, load_config, set_seed


FEATURE_DIM = 960
MODEL_NAME = "MobileNetV3-Large"
FEATURE_DIR_NAME = "features_mobilenetv3_large"
INDEX_FILE_NAME = "feature_index_mobilenetv3_large.csv"


class MobileNetV3LargeFeatureExtractor(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2
        model = models.mobilenet_v3_large(weights=weights)
        self.features = model.features
        self.avgpool = model.avgpool

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)


def make_feature_id(video_path: str, ucf_root: Path) -> str:
    vp = Path(video_path)
    try:
        rel = vp.relative_to(ucf_root)
        key = str(rel).replace("\\", "__").replace("/", "__")
    except Exception:
        key = vp.name
    return key.rsplit(".", 1)[0]


def choose_largest_person_box(result, min_area: int) -> tuple[int, int, int, int] | None:
    if result.boxes is None or len(result.boxes) == 0:
        return None

    xyxy = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()

    best = None
    best_area = -1
    for box, _conf in zip(xyxy, confs):
        x1, y1, x2, y2 = box.astype(int)
        area = max(0, x2 - x1) * max(0, y2 - y1)
        if area >= min_area and area > best_area:
            best_area = area
            best = (x1, y1, x2, y2)
    return best


def build_sample_indices(cap: cv2.VideoCapture, stride: int, max_frames: int) -> list[int] | None:
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if max_frames <= 0 or frame_count <= 0:
        return None

    sampled_count = (frame_count + stride - 1) // stride
    if sampled_count <= max_frames:
        return None

    return np.linspace(0, frame_count - 1, max_frames, dtype=np.int64).tolist()


def extract_video_features(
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
) -> np.ndarray:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return np.zeros((0, FEATURE_DIM), dtype=np.float32)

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

    features = []
    frame_idx = 0
    yolo_device = 0 if device.type == "cuda" else "cpu"
    start_time = time.time()
    failed_predict_count = 0

    with torch.no_grad():
        while True:
            if target_indices is not None:
                if frame_idx >= len(target_indices):
                    break
                cap.set(cv2.CAP_PROP_POS_FRAMES, target_indices[frame_idx])

            ok, frame_bgr = cap.read()
            if not ok:
                break

            if target_indices is None and frame_idx % stride != 0:
                frame_idx += 1
                continue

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
                failed_predict_count += 1
                frame_idx += 1
                if failed_predict_count >= 20:
                    break
                continue

            box = choose_largest_person_box(result, min_box_area)
            if box is not None:
                x1, y1, x2, y2 = box
                h, w = frame_rgb.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                roi = frame_rgb[y1:y2, x1:x2]
            else:
                roi = frame_rgb

            if roi.size == 0:
                roi = frame_rgb

            tensor = preprocess(roi).unsqueeze(0).to(device)
            feat = feat_model(tensor).squeeze(0).cpu().numpy().astype(np.float32)
            features.append(feat)

            if len(features) % 200 == 0:
                elapsed = max(1e-6, time.time() - start_time)
                print(
                    f"    ...current video extracted {len(features)} feature frames | "
                    f"elapsed {elapsed:.1f}s | speed {len(features) / elapsed:.2f} fps"
                )
                sys.stdout.flush()

            frame_idx += 1
            if target_indices is None and max_frames > 0 and len(features) >= max_frames:
                break

    cap.release()

    if len(features) == 0:
        return np.zeros((0, FEATURE_DIM), dtype=np.float32)
    return np.stack(features, axis=0)


def load_all_manifests(manifest_dir: Path) -> pd.DataFrame:
    parts = []
    for split in ["train", "val", "test"]:
        p = manifest_dir / f"{split}.csv"
        if p.exists():
            df = pd.read_csv(p)
            df["split"] = split
            parts.append(df)
    if not parts:
        raise RuntimeError("No manifests found. Run build_manifest.py first.")
    all_df = pd.concat(parts, ignore_index=True)
    return all_df.drop_duplicates(subset=["video_path"]).reset_index(drop=True)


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
    print(f"Model: {MODEL_NAME} ImageNet pretrained")
    print(f"Feature dim: {FEATURE_DIM}")
    print(f"sample_fps: {ext_cfg['sample_fps']}")
    print(f"max_frames_per_video: {ext_cfg['max_frames_per_video']}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        torch.cuda.empty_cache()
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
            arr = np.load(feat_path)["features"]
            n_frames = int(arr.shape[0])
            print(f"[{idx}/{total_videos}] {Path(video_path).name:50s} | exists | {n_frames:4d} frames")
        else:
            video_name = Path(video_path).name
            print(f"[{idx}/{total_videos}] {video_name:50s} | extracting...", flush=True)
            video_start = time.time()
            arr = extract_video_features(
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
            n_frames = int(arr.shape[0])
            np.savez_compressed(feat_path, features=arr, label=np.array([label], dtype=np.int64))
            elapsed = time.time() - video_start
            print(f"[{idx}/{total_videos}] {video_name:50s} | done | {n_frames:4d} frames | {elapsed:.1f}s")
            sys.stdout.flush()

        index_rows.append(
            {
                "video_path": video_path,
                "feature_path": str(feat_path.relative_to(output_root)),
                "label": label,
                "split": split,
                "num_frames": n_frames,
                "feature_dim": FEATURE_DIM,
                "model": MODEL_NAME,
            }
        )

    index_df = pd.DataFrame(index_rows)
    index_path = index_dir / INDEX_FILE_NAME
    index_df.to_csv(index_path, index=False)

    total_elapsed = time.time() - total_start
    print(f"\n{'=' * 70}")
    print("Feature extraction completed")
    print(f"{'=' * 70}")
    print(f"Videos: {len(index_df)}")
    print(f"Total feature frames: {int(index_df['num_frames'].sum()):,}")
    print(f"Elapsed: {total_elapsed / 3600:.2f} hours")
    print(f"Feature dim: {FEATURE_DIM}")
    print(f"Feature directory: {feature_dir}")
    print(f"Feature index: {index_path}")
    print(f"{'=' * 70}\n")

    print("Next:")
    print(
        "  python -m src.train_lstm --config configs/default.yaml "
        f"--feature-index {index_path} --run-dir outputs/mobilenetv3_large_lstm"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=f"Extract {MODEL_NAME} video features")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Config file")
    args = parser.parse_args()
    main(args.config)
