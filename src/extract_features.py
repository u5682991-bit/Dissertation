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


class ResNet18FeatureExtractor(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.backbone = torch.nn.Sequential(*list(model.children())[:-1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.backbone(x)
        return out.flatten(1)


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
    for box, conf in zip(xyxy, confs):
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
    feat_model: ResNet18FeatureExtractor,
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
        return np.zeros((0, 512), dtype=np.float32)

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
                    f"    ...当前视频已提取 {len(features)} 帧特征 | "
                    f"耗时 {elapsed:.1f}s | 速率 {len(features)/elapsed:.2f} fps"
                )
                sys.stdout.flush()

            frame_idx += 1
            if target_indices is None and max_frames > 0 and len(features) >= max_frames:
                break

    cap.release()

    if len(features) == 0:
        return np.zeros((0, 512), dtype=np.float32)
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
    all_df = all_df.drop_duplicates(subset=["video_path"]).reset_index(drop=True)
    return all_df


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    set_seed(int(cfg["seed"]))

    paths = cfg["paths"]
    ext_cfg = cfg["extract"]

    output_root = ensure_dir(paths["output_root"])
    manifest_dir = Path(output_root) / "manifests"
    feature_dir = ensure_dir(Path(output_root) / "features")
    index_dir = ensure_dir(Path(output_root) / "indices")

    all_df = load_all_manifests(manifest_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 打印GPU信息
    print(f"\n{'='*60}")
    print(f"🔧 设备配置")
    print(f"{'='*60}")
    print(f"CUDA可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU设备: {torch.cuda.get_device_name(0)}")
        print(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        torch.cuda.empty_cache()
        print(f"✓ 已清理GPU缓存")
    else:
        print(f"⚠️  警告：未检测到CUDA，将使用CPU（速度会很慢）")
    print(f"使用设备: {device}")
    print(f"{'='*60}\n")
    sys.stdout.flush()
    
    yolo = YOLO(ext_cfg["yolo_model"])
    yolo.to(device)  # 确保YOLO在GPU上
    feat_model = ResNet18FeatureExtractor().to(device).eval()

    index_rows = []
    ucf_root = Path(paths["ucf_root"])

    print(f"\n{'='*60}")
    print(f"开始提取特征：总共 {len(all_df)} 个视频")
    print(f"{'='*60}\n")
    sys.stdout.flush()
    
    total_videos = len(all_df)
    for idx, row in enumerate(all_df.iterrows(), 1):
        _, row = row
        video_path = row["video_path"]
        label = int(row["label"])
        split = row["split"]

        feat_id = make_feature_id(video_path, ucf_root)
        feat_path = feature_dir / f"{feat_id}.npz"

        if feat_path.exists():
            arr = np.load(feat_path)["features"]
            n_frames = int(arr.shape[0])
            status = "✓ 已存在"
        else:
            video_name = Path(video_path).name
            print(f"--> [{idx}/{total_videos}] 开始提取: {video_name}")
            sys.stdout.flush()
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
            status = "✓ 新提取"
            video_elapsed = time.time() - video_start
            print(f"<-- [{idx}/{total_videos}] 完成提取: {video_name} | 特征帧={n_frames} | 用时={video_elapsed:.1f}s")
            sys.stdout.flush()

        index_rows.append(
            {
                "video_path": video_path,
                "feature_path": str(feat_path).replace("\\", "/"),
                "label": label,
                "split": split,
                "num_frames": n_frames,
            }
        )
        
        # 每10个视频或最后一个视频时显示进度
        if idx % 10 == 0 or idx == total_videos:
            progress = (idx / total_videos) * 100
            print(f"[{idx}/{total_videos}] {progress:.1f}% | {status} | {Path(video_path).name}")
            sys.stdout.flush()

    index_df = pd.DataFrame(index_rows)
    index_df.to_csv(index_dir / "feature_index.csv", index=False)
    
    print(f"\n{'='*60}")
    print(f"✅ 完成！已保存特征索引：{index_dir / 'feature_index.csv'}")
    print(f"   总视频数: {len(index_df)}")
    print(f"   总帧数: {index_df['num_frames'].sum():,}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()
    main(args.config)
