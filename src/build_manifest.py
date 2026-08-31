from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils import ensure_dir, load_config, set_seed


VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}
DEFAULT_ANOMALY_CLASSES = [
    "Abuse",
    "Arrest",
    "Arson",
    "Assault",
    "Burglary",
    "Explosion",
    "Fighting",
    "RoadAccidents",
    "Robbery",
    "Shooting",
    "Shoplifting",
    "Stealing",
    "Vandalism",
]


def list_videos(folder: Path) -> list[Path]:
    if not folder.exists():
        raise FileNotFoundError(f"Video folder not found: {folder}")
    return sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS])


def configured_anomaly_classes(manifest_cfg: dict) -> list[str]:
    value = manifest_cfg.get("anomaly_classes", "all")
    if isinstance(value, str):
        if value.lower() == "all":
            return DEFAULT_ANOMALY_CLASSES
        return [item.strip() for item in value.split(",") if item.strip()]
    return [str(item) for item in value]


def add_split(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    manifest_cfg = cfg["manifest"]
    train_ratio = float(manifest_cfg["train_ratio"])
    val_ratio = float(manifest_cfg["val_ratio"])
    test_ratio = 1.0 - train_ratio - val_ratio
    if test_ratio <= 0:
        raise ValueError("train_ratio + val_ratio must be < 1.0")

    stratify_key = df["stratify_key"]
    train_df, temp_df = train_test_split(
        df,
        test_size=(1.0 - train_ratio),
        random_state=int(cfg["seed"]),
        stratify=stratify_key,
    )

    val_frac_in_temp = val_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1.0 - val_frac_in_temp),
        random_state=int(cfg["seed"]),
        stratify=temp_df["stratify_key"],
    )

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()
    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"
    return pd.concat([train_df, val_df, test_df], ignore_index=True)


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    set_seed(int(cfg["seed"]))

    paths = cfg["paths"]
    manifest_cfg = cfg["manifest"]
    ucf_root = Path(paths["ucf_root"])
    videos_root = Path(paths.get("videos_root", ucf_root / "Videos"))
    output_root = ensure_dir(paths["output_root"])

    anomaly_rows = []
    anomaly_classes = configured_anomaly_classes(manifest_cfg)
    max_per_class = int(manifest_cfg.get("max_anomaly_videos_per_class", 0))
    for anomaly_type in anomaly_classes:
        videos = list_videos(videos_root / anomaly_type)
        if max_per_class > 0:
            videos = videos[:max_per_class]
        anomaly_rows.extend(
            {
                "video_path": str(p).replace("\\", "/"),
                "label": 1,
                "anomaly_type": anomaly_type,
                "source_dir": anomaly_type,
                "video_name": p.name,
                "stratify_key": anomaly_type,
            }
            for p in videos
        )

    normal_dirs = manifest_cfg.get(
        "normal_dirs",
        ["Training_Normal_Videos_Anomaly", "Testing_Normal_Videos_Anomaly"],
    )
    normal_rows = []
    seen_normal_names: set[str] = set()
    for normal_dir in normal_dirs:
        for p in list_videos(videos_root / str(normal_dir)):
            if p.name in seen_normal_names:
                continue
            seen_normal_names.add(p.name)
            normal_rows.append(
                {
                    "video_path": str(p).replace("\\", "/"),
                    "label": 0,
                    "anomaly_type": "Normal",
                    "source_dir": str(normal_dir),
                    "video_name": p.name,
                    "stratify_key": "Normal",
                }
            )

    max_normal = int(manifest_cfg.get("max_normal_videos", 0))
    if max_normal > 0:
        normal_rows = normal_rows[:max_normal]

    rows = anomaly_rows + normal_rows
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("No videos found. Please check your config paths.")

    split_df = add_split(df, cfg)
    out_cols = ["video_path", "label", "anomaly_type", "source_dir", "video_name", "split"]
    split_df = split_df[out_cols].sort_values(["split", "label", "anomaly_type", "video_name"])

    manifest_dir = ensure_dir(output_root / "manifests")
    for split in ["train", "val", "test"]:
        split_df[split_df["split"] == split].to_csv(manifest_dir / f"{split}.csv", index=False)
    split_df.to_csv(manifest_dir / "all.csv", index=False)

    summary = (
        split_df.groupby(["split", "label", "anomaly_type"])
        .size()
        .reset_index(name="videos")
        .sort_values(["split", "label", "anomaly_type"])
    )
    summary.to_csv(manifest_dir / "summary_by_split_class.csv", index=False)

    print(f"Saved manifests to: {manifest_dir}")
    print(f"Total videos: {len(split_df)}")
    print(f"Anomaly videos: {len(anomaly_rows)}")
    print(f"Normal videos: {len(normal_rows)}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()
    main(args.config)
