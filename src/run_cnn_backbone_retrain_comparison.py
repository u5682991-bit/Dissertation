from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/default.yaml"
RUN_ROOT = ROOT / "outputs/cnn_backbone_retrain"
SOURCE_MANIFEST_DIR = ROOT / "outputs/manifests"

MODELS = {
    "resnet18": {
        "label": "ResNet18",
        "extract_module": "src.extract_features",
        "feature_index": "indices/feature_index.csv",
        "feature_dim": 512,
    },
    "efficientnetv2_m": {
        "label": "EfficientNetV2-M",
        "extract_module": "src.extract_features_efficientnet",
        "feature_index": "indices/feature_index_efficientnet.csv",
        "feature_dim": 1280,
    },
    "mobilenetv3_large": {
        "label": "MobileNetV3-Large",
        "extract_module": "src.extract_features_mobilenetv3",
        "feature_index": "indices/feature_index_mobilenetv3_large.csv",
        "feature_dim": 960,
    },
}

COLORS = {
    "ResNet18": "#4e79a7",
    "EfficientNetV2-M": "#e15759",
    "MobileNetV3-Large": "#f28e2b",
}


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def write_model_config(base_config: Path, model_key: str) -> Path:
    cfg = load_config(base_config)
    model_root = RUN_ROOT / model_key
    cfg["paths"]["output_root"] = str(model_root).replace("\\", "/")
    config_dir = RUN_ROOT / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / f"{model_key}.yaml"
    with config_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    return config_path


def prepare_model_manifests(model_key: str) -> None:
    if not SOURCE_MANIFEST_DIR.exists():
        raise FileNotFoundError(f"Source manifests not found: {SOURCE_MANIFEST_DIR}")
    dest_dir = RUN_ROOT / model_key / "manifests"
    dest_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        source = SOURCE_MANIFEST_DIR / f"{split}.csv"
        if not source.exists():
            raise FileNotFoundError(f"Missing source manifest: {source}")
        shutil.copy2(source, dest_dir / source.name)


def run_command(command: list[str], *, cwd: Path) -> None:
    print("[RUN] " + " ".join(command), flush=True)
    subprocess.run(command, cwd=str(cwd), check=True)


def run_model(model_key: str, base_config: Path, skip_extract: bool, skip_train: bool, force_train: bool) -> None:
    model = MODELS[model_key]
    model_root = RUN_ROOT / model_key
    run_dir = model_root / "lstm"
    prepare_model_manifests(model_key)
    config_path = write_model_config(base_config, model_key)
    feature_index = model_root / model["feature_index"]

    if not skip_extract:
        run_command(
            [
                sys.executable,
                "-m",
                str(model["extract_module"]),
                "--config",
                str(config_path),
            ],
            cwd=ROOT,
        )
    else:
        print(f"[SKIP] Feature extraction for {model['label']}", flush=True)

    if not feature_index.exists():
        raise FileNotFoundError(
            f"Feature index not found for {model['label']}: {feature_index}. "
            "Run extraction first or remove --skip-extract."
        )

    train_history = run_dir / "checkpoints/train_history.csv"
    if train_history.exists() and not force_train:
        print(
            f"[SKIP] LSTM training for {model['label']} because history already exists: {train_history}",
            flush=True,
        )
        return

    if not skip_train:
        run_command(
            [
                sys.executable,
                "-m",
                "src.train_lstm",
                "--config",
                str(config_path),
                "--feature-index",
                str(feature_index),
                "--run-dir",
                str(run_dir),
            ],
            cwd=ROOT,
        )
    else:
        print(f"[SKIP] LSTM training for {model['label']}", flush=True)


def history_path(model_key: str) -> Path:
    return RUN_ROOT / model_key / "lstm/checkpoints/train_history.csv"


def normalize_history(history: pd.DataFrame) -> pd.DataFrame:
    rename_map = {
        "val_video_auc": "val_auc",
        "val_video_f1": "val_f1",
        "val_video_f2": "val_f2",
        "val_video_precision": "val_precision",
        "val_video_recall": "val_recall",
    }
    out = history.copy()
    for source, target in rename_map.items():
        if source in out.columns and target not in out.columns:
            out[target] = out[source]
    if "val_f2" not in out.columns:
        precision = out["val_precision"].astype(float)
        recall = out["val_recall"].astype(float)
        out["val_f2"] = (5 * precision * recall / (4 * precision + recall)).fillna(0.0)
    return out


def load_histories(model_keys: list[str]) -> dict[str, pd.DataFrame]:
    histories: dict[str, pd.DataFrame] = {}
    missing = []
    for model_key in model_keys:
        path = history_path(model_key)
        if not path.exists():
            missing.append(path)
            continue
        label = str(MODELS[model_key]["label"])
        histories[label] = normalize_history(pd.read_csv(path))
    if missing:
        formatted = "\n".join(f" - {path}" for path in missing)
        raise FileNotFoundError(f"Missing training histories:\n{formatted}")
    return histories


def style_axis(ax: plt.Axes) -> None:
    ax.grid(axis="y", color="#d9dee7", linewidth=0.8, alpha=0.75)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#98a2b3")
    ax.spines["bottom"].set_color("#98a2b3")
    ax.tick_params(colors="#344054", labelsize=8.7)


def plot_metric(ax: plt.Axes, histories: dict[str, pd.DataFrame], metric: str, ylabel: str) -> None:
    for label, history in histories.items():
        ax.plot(
            history["epoch"],
            history[metric],
            color=COLORS[label],
            marker="o",
            markersize=3.6,
            linewidth=2.0,
            alpha=0.9,
            label=label,
        )
    ax.set_ylabel(ylabel)
    style_axis(ax)


def plot_curves(model_keys: list[str]) -> None:
    histories = load_histories(model_keys)
    out_dir = RUN_ROOT / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for model_key in model_keys:
        label = str(MODELS[model_key]["label"])
        history = histories[label]
        best_row = history.loc[history["val_f2"].idxmax()]
        summary_rows.append(
            {
                "model": label,
                "feature_dim": MODELS[model_key]["feature_dim"],
                "epochs_completed": int(history["epoch"].max()),
                "best_epoch_by_val_f2": int(best_row["epoch"]),
                "best_val_f2": float(best_row["val_f2"]),
                "val_f1_at_best_f2": float(best_row["val_f1"]),
                "val_auc_at_best_f2": float(best_row["val_auc"]),
                "val_precision_at_best_f2": float(best_row["val_precision"]),
                "val_recall_at_best_f2": float(best_row["val_recall"]),
            }
        )
    pd.DataFrame(summary_rows).to_csv(out_dir / "cnn_backbone_retrain_summary.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.6), sharex=False)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Training and Validation Curves for CNN Backbone Comparison",
        x=0.06,
        y=0.985,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    fig.text(
        0.06,
        0.948,
        "Each curve is produced by retraining the same LSTM pipeline on full-project features extracted with the selected CNN backbone.",
        ha="left",
        fontsize=9.3,
        color="#667085",
    )

    plot_metric(axes[0, 0], histories, "train_loss", "Training loss")
    plot_metric(axes[0, 1], histories, "val_auc", "Validation Video-Level ROC-AUC")
    plot_metric(axes[1, 0], histories, "val_f2", "Validation Video-Level F2")
    plot_metric(axes[1, 1], histories, "val_recall", "Validation Video-Level Recall")

    max_epoch = max(int(history["epoch"].max()) for history in histories.values())
    for ax in axes.flat:
        ax.set_xlim(0.75, max_epoch + 0.35)
        ax.set_xlabel("Epoch")
        ax.legend(frameon=False, loc="best", fontsize=8.0)

    fig.subplots_adjust(top=0.87, hspace=0.32, wspace=0.22)
    for suffix in ("png", "pdf"):
        fig.savefig(out_dir / f"cnn_backbone_retrain_curves.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Curves written to {out_dir}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Retrain full UCF-Crimes CNN backbone comparison: extract features, train LSTM, plot curves."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=sorted(MODELS.keys()),
        default=list(MODELS.keys()),
        help="CNN backbones to run.",
    )
    parser.add_argument("--skip-extract", action="store_true", help="Use existing feature files and indexes.")
    parser.add_argument("--skip-train", action="store_true", help="Only extract features; do not train LSTM.")
    parser.add_argument("--force-train", action="store_true", help="Retrain even if train_history.csv already exists.")
    parser.add_argument("--plot-only", action="store_true", help="Only plot curves from existing train_history.csv files.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.plot_only:
        plot_curves(args.models)
        return

    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    for model_key in args.models:
        run_model(
            model_key=model_key,
            base_config=args.config,
            skip_extract=bool(args.skip_extract),
            skip_train=bool(args.skip_train),
            force_train=bool(args.force_train),
        )

    if not args.skip_train:
        plot_curves(args.models)


if __name__ == "__main__":
    main()
