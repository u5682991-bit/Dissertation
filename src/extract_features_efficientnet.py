"""
用 EfficientNetV2-M 提取视频特征
特征维度: 1280 (vs ResNet18 的 512)
精度更高，存储在单独目录避免混淆
"""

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


class EfficientNetV2MFeatureExtractor(torch.nn.Module):
    """EfficientNetV2-M 特征提取器（1280 维）"""
    def __init__(self) -> None:
        super().__init__()
        # 加载预训练的 EfficientNetV2-M
        model = models.efficientnet_v2_m(weights=models.EfficientNet_V2_M_Weights.IMAGENET1K_V1)
        # 移除最后的分类层，保留特征提取器
        self.backbone = torch.nn.Sequential(*list(model.children())[:-1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.backbone(x)
        return out.flatten(1)  # (batch, 1280)


def make_feature_id(video_path: str, ucf_root: Path) -> str:
    vp = Path(video_path)
    try:
        rel = vp.relative_to(ucf_root)
        key = str(rel).replace("\\", "__").replace("/", "__")
    except Exception:
        key = vp.name
    return key.rsplit(".", 1)[0]


def choose_largest_person_box(result, min_area: int) -> tuple[int, int, int, int] | None:
    """选择最大的人体检测框"""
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
    feat_model: EfficientNetV2MFeatureExtractor,
    device: torch.device,
    sample_fps: float,
    yolo_conf: float,
    person_class_id: int,
    min_box_area: int,
    image_size: int,
    max_frames: int,
) -> np.ndarray:
    """从视频提取 EfficientNetV2-M 特征"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return np.zeros((0, 1280), dtype=np.float32)

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    src_fps = src_fps if src_fps and src_fps > 1e-3 else 25.0
    stride = max(1, int(round(src_fps / sample_fps)))
    target_indices = build_sample_indices(cap, stride, max_frames)

    # 预处理管道（EfficientNet 标准预处理）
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
        return np.zeros((0, 1280), dtype=np.float32)
    return np.stack(features, axis=0)


def load_all_manifests(manifest_dir: Path) -> pd.DataFrame:
    """加载所有数据分割的清单"""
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
    # 使用新目录避免混淆
    feature_dir = ensure_dir(Path(output_root) / "features_efficientnet")
    index_dir = ensure_dir(Path(output_root) / "indices")

    all_df = load_all_manifests(manifest_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 打印设备信息
    print(f"\n{'='*70}")
    print(f"🔧 EfficientNetV2-M 特征提取配置")
    print(f"{'='*70}")
    print(f"模型: EfficientNetV2-M (ImageNet预训练)")
    print(f"特征维度: 1280 (vs ResNet18 的 512)")
    print(f"CUDA可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU设备: {torch.cuda.get_device_name(0)}")
        print(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        torch.cuda.empty_cache()
        print(f"✓ 已清理GPU缓存")
    else:
        print(f"⚠️  警告：未检测到CUDA，将使用CPU")
    print(f"设备: {device}")
    print(f"输出目录: {feature_dir} (与 ResNet18 分离)")
    print(f"{'='*70}\n")
    sys.stdout.flush()
    
    # 加载模型
    print("加载模型中...")
    yolo = YOLO(ext_cfg["yolo_model"])
    yolo.to(device)
    feat_model = EfficientNetV2MFeatureExtractor().to(device).eval()
    print("✓ 模型加载完成\n")
    sys.stdout.flush()

    index_rows = []
    ucf_root = Path(paths["ucf_root"])

    print(f"\n{'='*70}")
    print(f"开始提取特征：总共 {len(all_df)} 个视频")
    print(f"{'='*70}\n")
    sys.stdout.flush()
    
    total_videos = len(all_df)
    total_start = time.time()
    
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
            print(f"[{idx}/{total_videos}] {Path(video_path).name:50s} | {status:8s} | {n_frames:4d}帧")
        else:
            video_name = Path(video_path).name
            print(f"[{idx}/{total_videos}] {video_name:50s} | 提取中...", end="", flush=True)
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
            video_elapsed = time.time() - video_start
            print(f" ✓ {n_frames:4d}帧 ({video_elapsed:.1f}s)")
            sys.stdout.flush()

        index_rows.append(
            {
                "video_path": video_path,
                "feature_path": str(feat_path.relative_to(output_root)),
                "label": label,
                "split": split,
                "num_frames": n_frames,
                "feature_dim": 1280,  # 记录特征维度
                "model": "EfficientNetV2-M",  # 记录模型
            }
        )

    # 保存索引
    index_df = pd.DataFrame(index_rows)
    index_path = index_dir / "feature_index_efficientnet.csv"
    index_df.to_csv(index_path, index=False)
    print(f"\n✓ 索引已保存: {index_path}")

    # 统计信息
    total_elapsed = time.time() - total_start
    print(f"\n{'='*70}")
    print(f"✓ 特征提取完成!")
    print(f"{'='*70}")
    print(f"总视频数: {len(index_df)}")
    print(f"总耗时: {total_elapsed/3600:.2f} 小时")
    print(f"平均每个视频: {total_elapsed/len(index_df):.1f} 秒")
    print(f"")
    print(f"统计信息:")
    print(f"  - 训练集: {len(index_df[index_df['split']=='train'])} 个")
    print(f"  - 验证集: {len(index_df[index_df['split']=='val'])} 个")
    print(f"  - 测试集: {len(index_df[index_df['split']=='test'])} 个")
    print(f"")
    print(f"特征维度: 1280")
    print(f"存储位置: {feature_dir}")
    print(f"索引文件: {index_path}")
    print(f"{'='*70}\n")
    
    print(f"下一步: 用新的特征重新训练模型")
    print(f"  python -m src.train_lstm --config configs/default.yaml --feature-index {index_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="用 EfficientNetV2-M 提取视频特征")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="配置文件")
    args = parser.parse_args()
    main(args.config)
