from __future__ import annotations

import argparse
import copy
import shutil
import sys
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import torch
import yaml
from sklearn.metrics import confusion_matrix, f1_score, fbeta_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader

from src.decision_logic import DecisionConfig, decide_video_anomaly, fused_pooling, topk_pooling
from src.modeling import LSTMAnomalyNet, SequenceFeatureDataset
from src.utils import ensure_dir, load_config, set_seed


def smooth_1d(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) == 0:
        return values
    kernel = np.ones(window, dtype=np.float32) / float(window)
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    padded = np.pad(values, (pad_left, pad_right), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def apply_temperature(scores: np.ndarray, temperature: float) -> np.ndarray:
    if temperature == 1.0:
        return scores
    return np.power(np.clip(scores, 1e-6, 1.0), 1.0 / temperature, dtype=np.float32)


def to_windows(arr: np.ndarray, seq_len: int, input_size: int) -> np.ndarray:
    if arr.shape[0] < seq_len:
        pad_count = seq_len - arr.shape[0]
        pad = np.repeat(arr[-1:, :], pad_count, axis=0) if arr.shape[0] > 0 else np.zeros((seq_len, input_size), dtype=np.float32)
        arr = np.concatenate([arr, pad], axis=0)

    windows = []
    for start in range(0, max(1, arr.shape[0] - seq_len + 1), seq_len):
        end = start + seq_len
        windows.append(arr[-seq_len:, :] if end > arr.shape[0] else arr[start:end, :])
    return np.stack(windows, axis=0).astype(np.float32)


def resolve_feature_paths(df: pd.DataFrame, output_root: Path) -> pd.DataFrame:
    df = df.copy()
    df["feature_path"] = df["feature_path"].apply(
        lambda p: str(Path(p)) if Path(p).is_absolute() else str(output_root / Path(p))
    )
    return df


def infer_input_size(df: pd.DataFrame) -> int:
    if "feature_dim" in df.columns and df["feature_dim"].notna().any():
        return int(df["feature_dim"].dropna().iloc[0])
    for fp in df["feature_path"]:
        arr = np.load(fp)["features"]
        if arr.ndim == 2 and arr.shape[1] > 0:
            return int(arr.shape[1])
    raise RuntimeError("Could not infer feature dimension.")


def build_loader(df: pd.DataFrame, seq_len: int, batch_size: int) -> DataLoader:
    ds = SequenceFeatureDataset(
        feature_paths=df["feature_path"].tolist(),
        labels=df["label"].tolist(),
        seq_len=seq_len,
    )
    if len(ds) == 0:
        raise RuntimeError("No sequence samples generated. Check feature files.")
    return DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0)


def compute_video_score(
    scores: np.ndarray,
    aggregation: str,
    topk_percent: float,
    w_topk: float,
    w_mean: float,
    w_max: float,
) -> float:
    if len(scores) == 0:
        return 0.5
    if aggregation == "fused":
        return fused_pooling(scores, topk_percent, w_topk, w_mean, w_max)
    if aggregation == "topk":
        return topk_pooling(scores, topk_percent)
    if aggregation == "max":
        return float(np.max(scores))
    return float(np.mean(scores))


def evaluate_video_level(
    model: torch.nn.Module,
    val_df: pd.DataFrame,
    device: torch.device,
    input_size: int,
    seq_len: int,
    params: dict,
) -> dict:
    model.eval()
    labels = []
    preds = []
    video_scores = []

    decision_cfg = DecisionConfig(
        window_threshold_enter=float(params["window_threshold_enter"]),
        window_threshold_exit=float(params["window_threshold_exit"]),
        min_consecutive_enter=int(params["min_consecutive_enter"]),
        min_consecutive_exit=int(params["min_consecutive_exit"]),
        video_threshold=float(params["video_threshold"]),
        w_topk=float(params["w_topk"]),
        w_mean=float(params["w_mean"]),
        w_max=float(params["w_max"]),
        short_video_max_windows=int(params["short_video_max_windows"]),
        short_video_threshold=float(params["short_video_threshold"]),
        short_video_min_consecutive=int(params["short_video_min_consecutive"]),
    )

    with torch.no_grad():
        for _, row in val_df.iterrows():
            arr = np.load(row["feature_path"])["features"].astype(np.float32)
            if arr.ndim != 2 or arr.shape[0] == 0:
                scores = np.array([0.5], dtype=np.float32)
            else:
                windows = to_windows(arr, seq_len, input_size)
                logits = model(torch.from_numpy(windows).to(device))
                scores = torch.sigmoid(logits).cpu().numpy().astype(np.float32)

            scores = apply_temperature(scores, float(params["temperature"]))
            scores = smooth_1d(scores, int(params["smoothing_window"]))
            video_score = compute_video_score(
                scores,
                str(params["aggregation"]),
                float(params["topk_percent"]),
                float(params["w_topk"]),
                float(params["w_mean"]),
                float(params["w_max"]),
            )
            decision = decide_video_anomaly(scores, video_score, decision_cfg)
            labels.append(int(row["label"]))
            preds.append(int(decision.pred_label))
            video_scores.append(float(video_score))

    y = np.array(labels)
    p = np.array(preds)
    s = np.array(video_scores)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    auc = float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else 0.5
    precision = float(precision_score(y, p, zero_division=0))
    recall = float(recall_score(y, p, zero_division=0))
    f1 = float(f1_score(y, p, zero_division=0))
    f2 = float(fbeta_score(y, p, beta=2.0, zero_division=0))
    return {
        "auc": auc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f2": f2,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def suggest_params(trial: optuna.Trial) -> dict:
    w_topk = trial.suggest_float("w_topk_raw", 0.2, 0.85)
    w_mean = trial.suggest_float("w_mean_raw", 0.05, 0.6)
    w_max = trial.suggest_float("w_max_raw", 0.0, 0.35)
    w_sum = max(1e-6, w_topk + w_mean + w_max)
    enter = trial.suggest_float("window_threshold_enter", 0.45, 0.85, step=0.025)
    exit_threshold = trial.suggest_float("window_threshold_exit", 0.20, min(0.75, enter), step=0.025)

    return {
        "seq_len": trial.suggest_categorical("seq_len", [16, 32, 64]),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
        "hidden_size": trial.suggest_categorical("hidden_size", [128, 256, 384]),
        "num_layers": trial.suggest_categorical("num_layers", [1, 2, 3]),
        "dropout": trial.suggest_float("dropout", 0.15, 0.55, step=0.05),
        "learning_rate": trial.suggest_float("learning_rate", 8e-5, 2e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-5, 5e-3, log=True),
        "aggregation": trial.suggest_categorical("aggregation", ["fused", "topk", "mean", "max"]),
        "topk_percent": trial.suggest_float("topk_percent", 0.05, 0.40, step=0.025),
        "w_topk": w_topk / w_sum,
        "w_mean": w_mean / w_sum,
        "w_max": w_max / w_sum,
        "window_threshold_enter": enter,
        "window_threshold_exit": exit_threshold,
        "video_threshold": trial.suggest_float("video_threshold", 0.55, 0.95, step=0.025),
        "min_consecutive_enter": trial.suggest_int("min_consecutive_enter", 1, 3),
        "min_consecutive_exit": trial.suggest_int("min_consecutive_exit", 1, 3),
        "short_video_max_windows": trial.suggest_categorical("short_video_max_windows", [0, 4, 6, 8, 10]),
        "short_video_threshold": trial.suggest_float("short_video_threshold", 0.60, 0.95, step=0.025),
        "short_video_min_consecutive": trial.suggest_int("short_video_min_consecutive", 1, 3),
        "smoothing_window": trial.suggest_categorical("smoothing_window", [1, 3, 5, 7]),
        "temperature": trial.suggest_float("temperature", 0.75, 1.60, step=0.05),
    }


def make_trial_config(base_cfg: dict, params: dict) -> dict:
    cfg = copy.deepcopy(base_cfg)
    cfg["train"]["seq_len"] = int(params["seq_len"])
    cfg["train"]["batch_size"] = int(params["batch_size"])
    cfg["train"]["hidden_size"] = int(params["hidden_size"])
    cfg["train"]["num_layers"] = int(params["num_layers"])
    cfg["train"]["dropout"] = float(params["dropout"])
    cfg["train"]["learning_rate"] = float(params["learning_rate"])
    cfg["train"]["weight_decay"] = float(params["weight_decay"])
    cfg["eval"]["score_aggregation"] = str(params["aggregation"])
    cfg["eval"]["topk_percent"] = float(params["topk_percent"])
    cfg["eval"]["fusion_weights"] = {
        "topk": float(params["w_topk"]),
        "mean": float(params["w_mean"]),
        "max": float(params["w_max"]),
    }
    cfg["eval"]["window_threshold_enter"] = float(params["window_threshold_enter"])
    cfg["eval"]["window_threshold_exit"] = float(params["window_threshold_exit"])
    cfg["eval"]["video_threshold"] = float(params["video_threshold"])
    cfg["eval"]["min_consecutive_enter"] = int(params["min_consecutive_enter"])
    cfg["eval"]["min_consecutive_exit"] = int(params["min_consecutive_exit"])
    cfg["eval"]["short_video_max_windows"] = int(params["short_video_max_windows"])
    cfg["eval"]["short_video_threshold"] = float(params["short_video_threshold"])
    cfg["eval"]["short_video_min_consecutive"] = int(params["short_video_min_consecutive"])
    cfg["eval"]["smoothing_window"] = int(params["smoothing_window"])
    return cfg


def main(
    config_path: str,
    feature_index: str,
    output_dir: str,
    n_trials: int,
    max_epochs: int,
    target_recall: float,
) -> None:
    base_cfg = load_config(config_path)
    set_seed(int(base_cfg["seed"]))

    output_root = Path(base_cfg["paths"]["output_root"])
    index_path = Path(feature_index)
    opt_dir = ensure_dir(output_dir)
    trials_dir = ensure_dir(opt_dir / "trials")
    best_dir = ensure_dir(opt_dir / "best")
    best_ckpt_dir = ensure_dir(best_dir / "checkpoints")

    df = resolve_feature_paths(pd.read_csv(index_path), output_root)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    input_size = infer_input_size(df)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[INFO] Device: {device}")
    print(f"[INFO] Feature index: {index_path}")
    print(f"[INFO] Train videos: {len(train_df)}, val videos: {len(val_df)}, input_dim: {input_size}")
    print(f"[INFO] Trials: {n_trials}, max_epochs/trial: {max_epochs}, target_recall: {target_recall}")
    sys.stdout.flush()

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial)
        trial_dir = ensure_dir(trials_dir / f"trial_{trial.number:03d}")
        train_loader = build_loader(train_df, int(params["seq_len"]), int(params["batch_size"]))
        model = LSTMAnomalyNet(
            input_size=input_size,
            hidden_size=int(params["hidden_size"]),
            num_layers=int(params["num_layers"]),
            dropout=float(params["dropout"]),
        ).to(device)

        num_anomaly = int((train_df["label"] == 1).sum())
        num_normal = int((train_df["label"] == 0).sum())
        pos_weight = num_normal / max(1, num_anomaly)
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(params["learning_rate"]),
            weight_decay=float(params["weight_decay"]),
        )

        best_score = -1.0
        best_metrics: dict | None = None
        best_path = trial_dir / "best_lstm.pt"
        history = []

        print(f"\n[Trial {trial.number}] params={params}")
        sys.stdout.flush()

        for epoch in range(1, max_epochs + 1):
            model.train()
            running_loss = 0.0
            total = 0
            for x, y in train_loader:
                x = x.to(device)
                y = y.to(device)
                optimizer.zero_grad()
                loss = criterion(model(x), y)
                loss.backward()
                optimizer.step()
                running_loss += float(loss.item()) * x.size(0)
                total += x.size(0)

            train_loss = running_loss / max(1, total)
            metrics = evaluate_video_level(model, val_df, device, input_size, int(params["seq_len"]), params)
            recall_penalty = min(1.0, metrics["recall"] / max(1e-6, target_recall))
            score = metrics["f2"] * recall_penalty
            row = {"epoch": epoch, "train_loss": train_loss, "score": score, **metrics}
            history.append(row)

            print(
                f"[Trial {trial.number}] epoch={epoch}/{max_epochs} loss={train_loss:.4f} "
                f"score={score:.4f} f2={metrics['f2']:.4f} f1={metrics['f1']:.4f} "
                f"recall={metrics['recall']:.4f} precision={metrics['precision']:.4f} "
                f"fp={metrics['fp']} fn={metrics['fn']}"
            )
            sys.stdout.flush()

            if score > best_score:
                best_score = score
                best_metrics = metrics
                trial_cfg = make_trial_config(base_cfg, params)
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "config": trial_cfg,
                        "best_val_f1": metrics["f1"],
                        "best_val_auc": metrics["auc"],
                        "best_val_f2": metrics["f2"],
                        "threshold": float(params["video_threshold"]),
                        "feature_index": str(index_path),
                        "input_size": input_size,
                    },
                    best_path,
                )

            trial.report(best_score, epoch)
            if trial.should_prune():
                break

        pd.DataFrame(history).to_csv(trial_dir / "train_history.csv", index=False)
        with open(trial_dir / "config.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(make_trial_config(base_cfg, params), f, sort_keys=False)
        if best_metrics is not None:
            trial.set_user_attr("best_metrics", best_metrics)
            trial.set_user_attr("checkpoint", str(best_path))
        return best_score

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=int(base_cfg["seed"])),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    trials_df = study.trials_dataframe()
    trials_df.to_csv(opt_dir / "trials.csv", index=False)

    best_trial = study.best_trial
    best_trial_dir = trials_dir / f"trial_{best_trial.number:03d}"
    shutil.copyfile(best_trial_dir / "best_lstm.pt", best_ckpt_dir / "best_lstm.pt")
    shutil.copyfile(best_trial_dir / "config.yaml", best_dir / "optimal_config.yaml")
    shutil.copyfile(best_trial_dir / "train_history.csv", best_ckpt_dir / "train_history.csv")

    print("\n[DONE] Bayesian full optimization complete")
    print(f"[DONE] Best trial: {best_trial.number}, objective={best_trial.value:.4f}")
    print(f"[DONE] Best config: {best_dir / 'optimal_config.yaml'}")
    print(f"[DONE] Best checkpoint: {best_ckpt_dir / 'best_lstm.pt'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--feature-index", type=str, default="outputs/indices/feature_index_mobilenetv3_large_hybrid_roi.csv")
    parser.add_argument("--output-dir", type=str, default="outputs/bayesian_full_optimization")
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--max-epochs", type=int, default=12)
    parser.add_argument("--target-recall", type=float, default=0.75)
    args = parser.parse_args()
    main(
        config_path=args.config,
        feature_index=args.feature_index,
        output_dir=args.output_dir,
        n_trials=args.n_trials,
        max_epochs=args.max_epochs,
        target_recall=args.target_recall,
    )
