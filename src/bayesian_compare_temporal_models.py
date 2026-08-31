from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import torch
import yaml
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset

from src.utils import ensure_dir, load_config, set_seed


MODEL_NAMES = ("mlp_mil", "tcn_mil", "transformer_mil", "temporal_attention")
FULL_TRIALS = {
    "mlp_mil": 40,
    "tcn_mil": 50,
    "transformer_mil": 60,
    "temporal_attention": 40,
}


class VideoWindowDataset(Dataset):
    def __init__(self, df: pd.DataFrame, seq_len: int, max_windows: int) -> None:
        self.rows = df.reset_index(drop=True)
        self.seq_len = int(seq_len)
        self.max_windows = int(max_windows)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows.iloc[idx]
        arr = np.load(row["feature_path"])["features"].astype(np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0:
            feature_dim = int(row.get("feature_dim", 1))
            arr = np.zeros((1, feature_dim), dtype=np.float32)

        windows = []
        for start in range(0, arr.shape[0], self.seq_len):
            chunk = arr[start : start + self.seq_len]
            if chunk.shape[0] > 0:
                windows.append(chunk.mean(axis=0))
        x = np.stack(windows, axis=0).astype(np.float32)

        if x.shape[0] > self.max_windows:
            idxs = np.linspace(0, x.shape[0] - 1, self.max_windows, dtype=np.int64)
            x = x[idxs]

        return torch.from_numpy(x), torch.tensor(float(row["label"]), dtype=torch.float32), str(row["video_path"])


def collate_video_windows(batch):
    xs, ys, paths = zip(*batch)
    max_len = max(x.shape[0] for x in xs)
    feat_dim = xs[0].shape[1]
    padded = torch.zeros((len(xs), max_len, feat_dim), dtype=torch.float32)
    mask = torch.zeros((len(xs), max_len), dtype=torch.bool)
    for i, x in enumerate(xs):
        n = x.shape[0]
        padded[i, :n] = x
        mask[i, :n] = True
    return padded, mask, torch.stack(list(ys)), list(paths)


class MlpMilAnomalyNet(torch.nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        topk_percent: float,
    ) -> None:
        super().__init__()
        self.topk_percent = float(topk_percent)
        layers: list[torch.nn.Module] = [torch.nn.LayerNorm(input_size)]
        in_dim = input_size
        for i in range(int(num_layers)):
            out_dim = max(32, int(hidden_size) // (2**i))
            layers.extend([torch.nn.Linear(in_dim, out_dim), torch.nn.GELU(), torch.nn.Dropout(float(dropout))])
            in_dim = out_dim
        layers.append(torch.nn.Linear(in_dim, 1))
        self.scorer = torch.nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        instance_logits = self.scorer(x).squeeze(-1).masked_fill(~mask, -1e9)
        return topk_mil_logits(instance_logits, mask, self.topk_percent), instance_logits


class TemporalBlock(torch.nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        pad = (int(kernel_size) - 1) * int(dilation) // 2
        self.net = torch.nn.Sequential(
            torch.nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation),
            torch.nn.GroupNorm(1, channels),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation),
            torch.nn.GroupNorm(1, channels),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class TcnMilAnomalyNet(torch.nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_blocks: int,
        kernel_size: int,
        dropout: float,
        topk_percent: float,
    ) -> None:
        super().__init__()
        self.topk_percent = float(topk_percent)
        self.input = torch.nn.Sequential(
            torch.nn.LayerNorm(input_size),
            torch.nn.Linear(input_size, hidden_size),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
        )
        self.blocks = torch.nn.ModuleList(
            [TemporalBlock(hidden_size, kernel_size=kernel_size, dilation=2**i, dropout=dropout) for i in range(num_blocks)]
        )
        self.head = torch.nn.Sequential(torch.nn.LayerNorm(hidden_size), torch.nn.Linear(hidden_size, 1))

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        h = self.input(x).transpose(1, 2)
        for block in self.blocks:
            h = block(h)
        h = h.transpose(1, 2)
        instance_logits = self.head(h).squeeze(-1).masked_fill(~mask, -1e9)
        return topk_mil_logits(instance_logits, mask, self.topk_percent), instance_logits


class TransformerMilAnomalyNet(torch.nn.Module):
    def __init__(
        self,
        input_size: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float,
        topk_percent: float,
        max_windows: int,
    ) -> None:
        super().__init__()
        self.topk_percent = float(topk_percent)
        self.input = torch.nn.Sequential(
            torch.nn.LayerNorm(input_size),
            torch.nn.Linear(input_size, d_model),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
        )
        self.pos = torch.nn.Embedding(max_windows, d_model)
        layer = torch.nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = torch.nn.TransformerEncoder(layer, num_layers=num_layers)
        self.head = torch.nn.Sequential(torch.nn.LayerNorm(d_model), torch.nn.Linear(d_model, 1))

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        batch, steps, _ = x.shape
        pos_ids = torch.arange(steps, device=x.device).unsqueeze(0).expand(batch, steps)
        h = self.input(x) + self.pos(pos_ids)
        h = self.encoder(h, src_key_padding_mask=~mask)
        instance_logits = self.head(h).squeeze(-1).masked_fill(~mask, -1e9)
        return topk_mil_logits(instance_logits, mask, self.topk_percent), instance_logits


class TemporalAttentionNet(torch.nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        attention_temperature: float,
    ) -> None:
        super().__init__()
        self.attention_temperature = float(attention_temperature)
        self.proj = torch.nn.Sequential(
            torch.nn.LayerNorm(input_size),
            torch.nn.Linear(input_size, hidden_size),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
        )
        self.encoder = torch.nn.LSTM(
            hidden_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        encoded_size = hidden_size * 2
        self.instance_head = torch.nn.Sequential(
            torch.nn.LayerNorm(encoded_size),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(encoded_size, 1),
        )
        self.attention_head = torch.nn.Sequential(
            torch.nn.LayerNorm(encoded_size),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(encoded_size, hidden_size),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden_size, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        h = self.proj(x)
        h, _ = self.encoder(h)
        instance_logits = self.instance_head(h).squeeze(-1)
        attn_logits = self.attention_head(h).squeeze(-1) / self.attention_temperature
        attn_logits = attn_logits.masked_fill(~mask, -1e9)
        attn = torch.softmax(attn_logits, dim=1)
        video_logits = (attn * instance_logits).sum(dim=1)
        return video_logits, instance_logits, attn


def topk_mil_logits(instance_logits: torch.Tensor, mask: torch.Tensor, topk_percent: float) -> torch.Tensor:
    video_logits = []
    for logits, valid in zip(instance_logits, mask):
        n_valid = int(valid.sum().item())
        k = max(1, int(math.ceil(n_valid * float(topk_percent))))
        video_logits.append(torch.topk(logits[valid], k=k).values.mean())
    return torch.stack(video_logits)


def attention_entropy_loss(attn: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    eps = 1e-8
    valid_attn = attn.masked_fill(~mask, 0.0)
    entropy = -(valid_attn * torch.log(valid_attn + eps)).sum(dim=1)
    denom = torch.log(mask.sum(dim=1).float().clamp_min(2.0))
    return (entropy / denom).mean()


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


def metric_dict(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    preds = (scores >= threshold).astype(np.int32)
    auc = 0.5 if len(np.unique(labels)) < 2 else float(roc_auc_score(labels, scores))
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    return {
        "auc": auc,
        "accuracy": float(accuracy_score(labels, preds)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "f_beta": float(fbeta_score(labels, preds, beta=2.0, zero_division=0)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "threshold": float(threshold),
    }


def select_threshold(labels: np.ndarray, scores: np.ndarray, target_recall: float) -> tuple[dict, pd.DataFrame]:
    rows = []
    for threshold in np.round(np.arange(0.01, 1.0, 0.01), 2):
        row = metric_dict(labels, scores, float(threshold))
        row["meets_target"] = int(row["recall"] >= target_recall)
        rows.append(row)
    df = pd.DataFrame(rows)
    meets = df[df["meets_target"] == 1]
    if len(meets):
        best = meets.sort_values(["f_beta", "fp", "fn", "f1"], ascending=[False, True, True, False]).iloc[0]
    else:
        best = df.sort_values(["f_beta", "f1"], ascending=[False, False]).iloc[0]
    return best.to_dict(), df


def build_loader(df: pd.DataFrame, params: dict, shuffle: bool) -> DataLoader:
    ds = VideoWindowDataset(df, seq_len=int(params["seq_len"]), max_windows=int(params["max_windows"]))
    return DataLoader(
        ds,
        batch_size=int(params["batch_size"]),
        shuffle=shuffle,
        num_workers=0,
        collate_fn=collate_video_windows,
    )


def predict_scores(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    model.eval()
    video_rows = []
    attention_rows = []
    with torch.no_grad():
        for x, mask, y, paths in loader:
            x, mask = x.to(device), mask.to(device)
            out = model(x, mask)
            if len(out) == 3:
                logits, instance_logits, attn = out
                attn_np = attn.masked_fill(~mask, 0.0).cpu().numpy()
            else:
                logits, instance_logits = out
                attn_np = None
            video_scores = torch.sigmoid(logits).cpu().numpy()
            instance_scores = torch.sigmoid(instance_logits.masked_fill(~mask, 0.0)).cpu().numpy()
            lengths = mask.sum(1).cpu().numpy()
            for i, path in enumerate(paths):
                n = int(lengths[i])
                valid_scores = instance_scores[i, :n]
                video_rows.append(
                    {
                        "video_path": path,
                        "label": int(y[i].item()),
                        "video_score": float(video_scores[i]),
                        "num_windows": n,
                        "max_window_score": float(valid_scores.max()) if n else 0.0,
                        "mean_window_score": float(valid_scores.mean()) if n else 0.0,
                    }
                )
                if attn_np is not None:
                    for j in range(n):
                        attention_rows.append(
                            {
                                "video_path": path,
                                "label": int(y[i].item()),
                                "window_idx": j,
                                "window_score": float(instance_scores[i, j]),
                                "attention": float(attn_np[i, j]),
                            }
                        )
    return pd.DataFrame(video_rows), pd.DataFrame(attention_rows) if attention_rows else None


def suggest_params(model_name: str, trial: optuna.Trial, search_space: str = "full") -> dict:
    compact = search_space == "compact"
    if compact:
        seq_choices = [32, 64] if model_name != "temporal_attention" else [16, 32, 96]
        lr_high = 8e-4 if model_name == "mlp_mil" else 5e-4
        dropout_high = 0.40 if model_name in {"mlp_mil", "temporal_attention"} else 0.35
        max_window_choices = [128, 256] if model_name != "mlp_mil" else [256, 512]
    else:
        seq_choices = [16, 32, 64, 96]
        lr_high = 2e-3 if model_name == "mlp_mil" else 1e-3
        dropout_high = 0.60 if model_name in {"mlp_mil", "temporal_attention"} else 0.55
        max_window_choices = [128, 256, 512]

    common = {
        "seq_len": trial.suggest_categorical("seq_len", seq_choices),
        "learning_rate": trial.suggest_float("learning_rate", 5e-5, lr_high, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-3 if compact else 5e-3, log=True),
        "dropout": trial.suggest_float("dropout", 0.20, dropout_high, step=0.05),
        "max_windows": trial.suggest_categorical("max_windows", max_window_choices),
    }

    if model_name == "mlp_mil":
        common.update(
            {
                "hidden_size": trial.suggest_categorical("hidden_size", [128, 256] if compact else [128, 256, 512, 768]),
                "num_layers": trial.suggest_int("num_layers", 1, 2 if compact else 4),
                "topk_percent": trial.suggest_float("topk_percent", 0.25 if compact else 0.05, 0.40, step=0.025),
                "batch_size": trial.suggest_categorical("batch_size", [16, 32] if compact else [16, 32, 64, 128]),
            }
        )
    elif model_name == "tcn_mil":
        common.update(
            {
                "hidden_size": trial.suggest_categorical("hidden_size", [128, 256] if compact else [128, 256, 384, 512]),
                "num_blocks": trial.suggest_int("num_blocks", 2, 3 if compact else 5),
                "kernel_size": trial.suggest_categorical("kernel_size", [3, 5, 7]),
                "topk_percent": trial.suggest_float("topk_percent", 0.15 if compact else 0.05, 0.30 if compact else 0.40, step=0.025),
                "batch_size": trial.suggest_categorical("batch_size", [16, 32] if compact else [8, 16, 32, 64]),
            }
        )
    elif model_name == "transformer_mil":
        d_model_nhead = trial.suggest_categorical(
            "d_model_nhead",
            (
                ["128x4", "128x8", "256x4", "256x8"]
                if compact
                else [
                "128x4",
                "128x8",
                "256x4",
                "256x8",
                "384x4",
                "384x8",
                "384x12",
                ]
            ),
        )
        d_model, nhead = [int(v) for v in d_model_nhead.split("x")]
        common.update(
            {
                "d_model": d_model,
                "nhead": nhead,
                "d_model_nhead": d_model_nhead,
                "num_layers": trial.suggest_int("num_layers", 1, 3 if compact else 4),
                "dim_feedforward": trial.suggest_categorical("dim_feedforward", [512, 1024] if compact else [256, 512, 1024, 1536]),
                "topk_percent": trial.suggest_float("topk_percent", 0.15 if compact else 0.05, 0.30 if compact else 0.40, step=0.025),
                "batch_size": trial.suggest_categorical("batch_size", [8, 16] if compact else [4, 8, 16]),
            }
        )
    elif model_name == "temporal_attention":
        common.update(
            {
                "hidden_size": trial.suggest_categorical("hidden_size", [64, 128, 256] if compact else [64, 128, 256, 384]),
                "num_layers": trial.suggest_int("num_layers", 1, 2 if compact else 3),
                "attention_temperature": trial.suggest_float("attention_temperature", 0.5, 1.2 if compact else 2.0, step=0.1),
                "entropy_weight": trial.suggest_categorical("entropy_weight", [0.0, 0.001] if compact else [0.0, 0.001, 0.005, 0.01]),
                "batch_size": trial.suggest_categorical("batch_size", [16, 32] if compact else [8, 16, 32, 64]),
            }
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return common


def build_model(model_name: str, input_size: int, params: dict) -> torch.nn.Module:
    if model_name == "mlp_mil":
        return MlpMilAnomalyNet(
            input_size=input_size,
            hidden_size=int(params["hidden_size"]),
            num_layers=int(params["num_layers"]),
            dropout=float(params["dropout"]),
            topk_percent=float(params["topk_percent"]),
        )
    if model_name == "tcn_mil":
        return TcnMilAnomalyNet(
            input_size=input_size,
            hidden_size=int(params["hidden_size"]),
            num_blocks=int(params["num_blocks"]),
            kernel_size=int(params["kernel_size"]),
            dropout=float(params["dropout"]),
            topk_percent=float(params["topk_percent"]),
        )
    if model_name == "transformer_mil":
        return TransformerMilAnomalyNet(
            input_size=input_size,
            d_model=int(params["d_model"]),
            nhead=int(params["nhead"]),
            num_layers=int(params["num_layers"]),
            dim_feedforward=int(params["dim_feedforward"]),
            dropout=float(params["dropout"]),
            topk_percent=float(params["topk_percent"]),
            max_windows=int(params["max_windows"]),
        )
    if model_name == "temporal_attention":
        return TemporalAttentionNet(
            input_size=input_size,
            hidden_size=int(params["hidden_size"]),
            num_layers=int(params["num_layers"]),
            dropout=float(params["dropout"]),
            attention_temperature=float(params["attention_temperature"]),
        )
    raise ValueError(f"Unknown model: {model_name}")


def train_one_model(
    model_name: str,
    cfg: dict,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    input_size: int,
    output_dir: Path,
    n_trials: int,
    max_epochs: int,
    target_recall: float,
    seed: int,
    search_space: str,
    retrain_best_epochs: int,
) -> dict:
    model_dir = ensure_dir(output_dir / model_name)
    trials_dir = ensure_dir(model_dir / "trials")
    best_dir = ensure_dir(model_dir / "best")
    pred_dir = ensure_dir(best_dir / "predictions")
    ckpt_dir = ensure_dir(best_dir / "checkpoints")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    num_anomaly = int((train_df["label"] == 1).sum())
    num_normal = int((train_df["label"] == 0).sum())
    pos_weight = num_normal / max(1, num_anomaly)

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(model_name, trial, search_space=search_space)
        trial_dir = ensure_dir(trials_dir / f"trial_{trial.number:03d}")
        set_seed(seed + trial.number)
        train_loader = build_loader(train_df, params, shuffle=True)
        val_loader = build_loader(val_df, params, shuffle=False)
        model = build_model(model_name, input_size, params).to(device)
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(params["learning_rate"]), weight_decay=float(params["weight_decay"]))
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=4, min_lr=1e-6)

        best_score = -1.0
        best_row: dict | None = None
        best_threshold = 0.5
        best_sweep: pd.DataFrame | None = None
        history = []
        best_path = trial_dir / f"best_{model_name}.pt"
        no_improve = 0

        print(f"\n[{model_name} Trial {trial.number}] params={params}")
        sys.stdout.flush()

        for epoch in range(1, max_epochs + 1):
            model.train()
            total_loss = 0.0
            total_count = 0
            for x, mask, y, _paths in train_loader:
                x, mask, y = x.to(device), mask.to(device), y.to(device)
                optimizer.zero_grad()
                out = model(x, mask)
                if model_name == "temporal_attention":
                    logits, _instance_logits, attn = out
                    loss = criterion(logits, y) + float(params["entropy_weight"]) * attention_entropy_loss(attn, mask)
                else:
                    logits, _instance_logits = out
                    loss = criterion(logits, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                total_loss += float(loss.item()) * x.size(0)
                total_count += x.size(0)

            val_scores, _ = predict_scores(model, val_loader, device)
            labels = val_scores["label"].to_numpy(dtype=np.int32)
            scores = val_scores["video_score"].to_numpy(dtype=np.float32)
            threshold_row, sweep = select_threshold(labels, scores, target_recall)
            score = float(threshold_row["f_beta"])
            scheduler.step(score)
            row = {
                "epoch": epoch,
                "train_loss": total_loss / max(1, total_count),
                **{f"val_{k}": v for k, v in threshold_row.items() if k != "meets_target"},
                "selection_score": score,
            }
            history.append(row)
            print(
                f"[{model_name} Trial {trial.number}] epoch={epoch}/{max_epochs} "
                f"loss={row['train_loss']:.4f} val_f2={score:.4f} "
                f"val_f1={row['val_f1']:.4f} recall={row['val_recall']:.4f} "
                f"precision={row['val_precision']:.4f} fp={row['val_fp']} fn={row['val_fn']}"
            )
            sys.stdout.flush()

            if score > best_score:
                best_score = score
                best_row = row
                best_threshold = float(threshold_row["threshold"])
                best_sweep = sweep
                no_improve = 0
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "model_name": model_name,
                        "input_size": input_size,
                        "params": params,
                        "threshold": best_threshold,
                        "best_val": best_row,
                        "config": cfg,
                    },
                    best_path,
                )
            else:
                no_improve += 1
                if no_improve >= int(cfg["train"].get("early_stopping_patience", 8)):
                    break

            trial.report(best_score, epoch)
            if trial.should_prune():
                break

        pd.DataFrame(history).to_csv(trial_dir / "train_history.csv", index=False)
        with open(trial_dir / "params.json", "w", encoding="utf-8") as f:
            json.dump(params, f, indent=2)
        if best_sweep is not None:
            best_sweep.to_csv(trial_dir / "val_threshold_sweep_best_epoch.csv", index=False)
        if best_row is not None:
            trial.set_user_attr("best_val", best_row)
            trial.set_user_attr("threshold", best_threshold)
            trial.set_user_attr("checkpoint", str(best_path))
        return best_score

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    study.trials_dataframe().to_csv(model_dir / "trials.csv", index=False)

    best_trial = study.best_trial
    best_trial_dir = trials_dir / f"trial_{best_trial.number:03d}"
    best_ckpt_src = Path(best_trial.user_attrs["checkpoint"])
    best_ckpt_dst = ckpt_dir / best_ckpt_src.name
    shutil.copyfile(best_ckpt_src, best_ckpt_dst)
    shutil.copyfile(best_trial_dir / "train_history.csv", ckpt_dir / "train_history.csv")
    shutil.copyfile(best_trial_dir / "val_threshold_sweep_best_epoch.csv", pred_dir / "val_threshold_sweep.csv")
    shutil.copyfile(best_trial_dir / "params.json", best_dir / "best_params.json")

    checkpoint = torch.load(best_ckpt_dst, map_location=device)
    params = checkpoint["params"]
    threshold = float(checkpoint["threshold"])

    if retrain_best_epochs > 0:
        set_seed(seed + 10000 + int(best_trial.number))
        train_loader = build_loader(train_df, params, shuffle=True)
        val_loader = build_loader(val_df, params, shuffle=False)
        model = build_model(model_name, input_size, params).to(device)
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(params["learning_rate"]), weight_decay=float(params["weight_decay"]))
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=4, min_lr=1e-6)
        retrain_history = []
        retrain_best_score = -1.0
        retrain_best_threshold = threshold
        retrain_best_path = ckpt_dir / f"retrained_best_{model_name}.pt"
        retrain_sweep: pd.DataFrame | None = None
        no_improve = 0

        print(f"[{model_name}] Retraining best trial {best_trial.number} for up to {retrain_best_epochs} epochs")
        sys.stdout.flush()
        for epoch in range(1, retrain_best_epochs + 1):
            model.train()
            total_loss = 0.0
            total_count = 0
            for x, mask, y, _paths in train_loader:
                x, mask, y = x.to(device), mask.to(device), y.to(device)
                optimizer.zero_grad()
                out = model(x, mask)
                if model_name == "temporal_attention":
                    logits, _instance_logits, attn = out
                    loss = criterion(logits, y) + float(params["entropy_weight"]) * attention_entropy_loss(attn, mask)
                else:
                    logits, _instance_logits = out
                    loss = criterion(logits, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                total_loss += float(loss.item()) * x.size(0)
                total_count += x.size(0)

            val_scores, _ = predict_scores(model, val_loader, device)
            labels = val_scores["label"].to_numpy(dtype=np.int32)
            scores = val_scores["video_score"].to_numpy(dtype=np.float32)
            threshold_row, sweep = select_threshold(labels, scores, target_recall)
            score = float(threshold_row["f_beta"])
            scheduler.step(score)
            row = {
                "epoch": epoch,
                "train_loss": total_loss / max(1, total_count),
                **{f"val_{k}": v for k, v in threshold_row.items() if k != "meets_target"},
                "selection_score": score,
            }
            retrain_history.append(row)
            print(
                f"[{model_name} Retrain] epoch={epoch}/{retrain_best_epochs} "
                f"loss={row['train_loss']:.4f} val_f2={score:.4f} "
                f"val_f1={row['val_f1']:.4f} recall={row['val_recall']:.4f} "
                f"precision={row['val_precision']:.4f} fp={row['val_fp']} fn={row['val_fn']}"
            )
            sys.stdout.flush()

            if score > retrain_best_score:
                retrain_best_score = score
                retrain_best_threshold = float(threshold_row["threshold"])
                retrain_sweep = sweep
                no_improve = 0
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "model_name": model_name,
                        "input_size": input_size,
                        "params": params,
                        "threshold": retrain_best_threshold,
                        "best_val": row,
                        "config": cfg,
                        "source_best_trial": int(best_trial.number),
                        "retrained_epochs": int(retrain_best_epochs),
                    },
                    retrain_best_path,
                )
            else:
                no_improve += 1
                if no_improve >= int(cfg["train"].get("early_stopping_patience", 8)):
                    break

        pd.DataFrame(retrain_history).to_csv(ckpt_dir / "retrain_history.csv", index=False)
        if retrain_sweep is not None:
            retrain_sweep.to_csv(pred_dir / "val_threshold_sweep_retrained.csv", index=False)
        best_ckpt_dst = retrain_best_path
        threshold = retrain_best_threshold
        best_trial_value = retrain_best_score
    else:
        best_trial_value = float(best_trial.value)

    checkpoint = torch.load(best_ckpt_dst, map_location=device)
    params = checkpoint["params"]
    threshold = float(checkpoint["threshold"])
    model = build_model(model_name, input_size, params).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    summary = {
        "model": model_name,
        "best_trial": int(best_trial.number),
        "search_best_val_f2": float(best_trial.value),
        "best_val_f2": float(best_trial_value),
        "retrain_best_epochs": int(retrain_best_epochs),
        "threshold": threshold,
        **params,
    }

    for split_name, split_df in [("val", val_df), ("test", test_df)]:
        loader = build_loader(split_df, params, shuffle=False)
        scores_df, attention_df = predict_scores(model, loader, device)
        labels = scores_df["label"].to_numpy(dtype=np.int32)
        scores = scores_df["video_score"].to_numpy(dtype=np.float32)
        metrics = metric_dict(labels, scores, threshold)
        scores_df["pred_label"] = (scores >= threshold).astype(np.int32)
        scores_df.to_csv(pred_dir / f"{split_name}_video_scores.csv", index=False)
        pd.DataFrame([{**{"model": model_name, "split": split_name, "num_videos": len(scores_df)}, **metrics}]).to_csv(
            pred_dir / f"{split_name}_metrics.csv", index=False
        )
        if attention_df is not None:
            attention_df.to_csv(pred_dir / f"{split_name}_attention_scores.csv", index=False)
        summary.update({f"{split_name}_{k}": v for k, v in metrics.items()})

    with open(best_dir / "best_config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(summary, f, sort_keys=False)
    return summary


def write_markdown_summary(output_dir: Path, summaries: list[dict]) -> None:
    rows = []
    for item in summaries:
        rows.append(
            {
                "Model": item["model"],
                "Best Trial": item["best_trial"],
                "Val F2": item["best_val_f2"],
                "Test AUC": item["test_auc"],
                "Test Precision": item["test_precision"],
                "Test Recall": item["test_recall"],
                "Test F1": item["test_f1"],
                "Test F2": item["test_f_beta"],
                "FP": item["test_fp"],
                "FN": item["test_fn"],
            }
        )
    perf = pd.DataFrame(rows)

    lines = [
        "# Bayesian Temporal Model Comparison",
        "",
        "All comparison models use the same mixed MobileNetV3-Large HybridROI + SceneFallback feature index.",
        "",
        "## Test Performance",
        "",
        perf.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Best Hyperparameters",
        "",
    ]
    for item in summaries:
        lines.append(f"### {item['model']}")
        keys = [k for k in item.keys() if not k.startswith(("val_", "test_")) and k not in {"model"}]
        param_df = pd.DataFrame([{"Parameter": k, "Value": item[k]} for k in keys])
        lines.append(param_df.to_markdown(index=False))
        lines.append("")
    (output_dir / "MODEL_TRAINING_DETAILS.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bayesian optimization for temporal comparison models.")
    parser.add_argument("--config", default="outputs/bayesian_full_optimization/best/optimal_config.yaml")
    parser.add_argument("--feature-index", default="outputs/optimization_rounds/round_007/feature_index_mixed_hybrid_scene_fallback.csv")
    parser.add_argument("--output-dir", default="outputs/comparisons_bayesian_full")
    parser.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=MODEL_NAMES)
    parser.add_argument("--n-trials", type=int, default=40)
    parser.add_argument("--trials-plan", choices=["uniform", "full"], default="uniform")
    parser.add_argument("--search-space", choices=["full", "compact"], default="full")
    parser.add_argument("--max-epochs", type=int, default=20)
    parser.add_argument("--retrain-best-epochs", type=int, default=0)
    parser.add_argument("--target-recall", type=float, default=0.75)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["seed"])
    set_seed(seed)
    output_root = Path(cfg["paths"]["output_root"])
    output_dir = ensure_dir(args.output_dir)
    feature_index = Path(args.feature_index)
    df = resolve_feature_paths(pd.read_csv(feature_index), output_root)
    input_size = infer_input_size(df)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    print(f"[INFO] Models: {args.models}")
    print(f"[INFO] Feature index: {feature_index}")
    print(f"[INFO] Input dim: {input_size}")
    print(f"[INFO] Train/val/test videos: {len(train_df)}/{len(val_df)}/{len(test_df)}")
    print(f"[INFO] Trials/model: {args.n_trials}, max_epochs/trial: {args.max_epochs}")
    sys.stdout.flush()

    search_space = {
        "models": args.models,
        "feature_index": str(feature_index),
        "selection_metric": "validation F2",
        "target_recall": args.target_recall,
        "n_trials": args.n_trials,
        "trials_plan": args.trials_plan,
        "search_space": args.search_space,
        "full_trials": FULL_TRIALS,
        "max_epochs": args.max_epochs,
        "retrain_best_epochs": args.retrain_best_epochs,
    }
    with open(output_dir / "BAYESIAN_SEARCH_SPACE.json", "w", encoding="utf-8") as f:
        json.dump(search_space, f, indent=2)

    summaries = []
    for model_name in args.models:
        model_trials = FULL_TRIALS[model_name] if args.trials_plan == "full" else int(args.n_trials)
        summary = train_one_model(
            model_name=model_name,
            cfg=cfg,
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            input_size=input_size,
            output_dir=output_dir,
            n_trials=model_trials,
            max_epochs=int(args.max_epochs),
            target_recall=float(args.target_recall),
            seed=seed,
            search_space=args.search_space,
            retrain_best_epochs=int(args.retrain_best_epochs),
        )
        summaries.append(summary)
        pd.DataFrame(summaries).to_csv(output_dir / "comparison_summary.csv", index=False)
        write_markdown_summary(output_dir, summaries)

    print(f"[DONE] Wrote summary: {output_dir / 'comparison_summary.csv'}")
    print(f"[DONE] Wrote details: {output_dir / 'MODEL_TRAINING_DETAILS.md'}")


if __name__ == "__main__":
    main()
