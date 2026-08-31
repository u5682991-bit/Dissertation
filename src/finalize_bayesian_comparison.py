from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd
import torch
import yaml

from src.bayesian_compare_temporal_models import (
    MODEL_NAMES,
    build_loader,
    build_model,
    infer_input_size,
    metric_dict,
    predict_scores,
    resolve_feature_paths,
    write_markdown_summary,
)
from src.utils import ensure_dir, load_config


def find_best_trial(model_dir: Path, model_name: str) -> tuple[Path, dict]:
    rows = []
    for trial_dir in sorted((model_dir / "trials").glob("trial_*")):
        history_path = trial_dir / "train_history.csv"
        params_path = trial_dir / "params.json"
        ckpt_path = trial_dir / f"best_{model_name}.pt"
        if not history_path.exists() or not params_path.exists() or not ckpt_path.exists():
            continue
        hist = pd.read_csv(history_path)
        if hist.empty or "selection_score" not in hist.columns:
            continue
        best_idx = hist["selection_score"].astype(float).idxmax()
        best_row = hist.loc[best_idx].to_dict()
        with open(params_path, "r", encoding="utf-8") as f:
            params = json.load(f)
        rows.append(
            {
                "trial_dir": trial_dir,
                "checkpoint": ckpt_path,
                "params": params,
                "best_row": best_row,
                "score": float(best_row["selection_score"]),
            }
        )
    if not rows:
        raise RuntimeError(f"No completed trials found for {model_name}: {model_dir}")
    best = max(rows, key=lambda item: item["score"])
    return best["trial_dir"], best


def finalize_model(model_name: str, cfg: dict, df: pd.DataFrame, input_size: int, output_dir: Path) -> dict:
    model_dir = output_dir / model_name
    trial_dir, best = find_best_trial(model_dir, model_name)
    best_dir = ensure_dir(model_dir / "best_partial")
    pred_dir = ensure_dir(best_dir / "predictions")
    ckpt_dir = ensure_dir(best_dir / "checkpoints")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    best_ckpt_dst = ckpt_dir / best["checkpoint"].name
    shutil.copyfile(best["checkpoint"], best_ckpt_dst)
    shutil.copyfile(trial_dir / "train_history.csv", ckpt_dir / "train_history.csv")
    shutil.copyfile(trial_dir / "params.json", best_dir / "best_params.json")
    sweep = trial_dir / "val_threshold_sweep_best_epoch.csv"
    if sweep.exists():
        shutil.copyfile(sweep, pred_dir / "val_threshold_sweep.csv")

    checkpoint = torch.load(best_ckpt_dst, map_location=device)
    params = checkpoint.get("params", best["params"])
    threshold = float(checkpoint.get("threshold", best["best_row"].get("val_threshold", 0.5)))
    model = build_model(model_name, input_size, params).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    summary = {
        "model": model_name,
        "best_trial": int(trial_dir.name.split("_")[-1]),
        "completed_trials": len(list((model_dir / "trials").glob("trial_*"))),
        "best_val_f2": float(best["score"]),
        "threshold": threshold,
        "train_videos": len(train_df),
        "val_videos": len(val_df),
        "test_videos": len(test_df),
        **params,
    }

    for split_name, split_df in [("val", val_df), ("test", test_df)]:
        loader = build_loader(split_df, params, shuffle=False)
        scores_df, attention_df = predict_scores(model, loader, device)
        labels = scores_df["label"].to_numpy(dtype=int)
        scores = scores_df["video_score"].to_numpy(dtype=float)
        metrics = metric_dict(labels, scores, threshold)
        scores_df["pred_label"] = (scores >= threshold).astype(int)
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Finalize partial Bayesian temporal comparison runs.")
    parser.add_argument("--config", default="outputs/bayesian_full_optimization/best/optimal_config.yaml")
    parser.add_argument("--feature-index", default="outputs/optimization_rounds/round_007/feature_index_mixed_hybrid_scene_fallback.csv")
    parser.add_argument("--output-dir", default="outputs/comparisons_bayesian_full")
    parser.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=MODEL_NAMES)
    args = parser.parse_args()

    cfg = load_config(args.config)
    output_root = Path(cfg["paths"]["output_root"])
    output_dir = Path(args.output_dir)
    df = resolve_feature_paths(pd.read_csv(args.feature_index), output_root)
    input_size = infer_input_size(df)

    summaries = []
    for model_name in args.models:
        model_dir = output_dir / model_name
        if not (model_dir / "trials").exists():
            print(f"[SKIP] No trials for {model_name}")
            continue
        summary = finalize_model(model_name, cfg, df, input_size, output_dir)
        summaries.append(summary)
        print(f"[DONE] {model_name}: best_trial={summary['best_trial']} test_f2={summary['test_f_beta']:.4f}")

    pd.DataFrame(summaries).to_csv(output_dir / "comparison_summary_partial.csv", index=False)
    write_markdown_summary(output_dir, summaries)
    print(f"[DONE] Wrote {output_dir / 'comparison_summary_partial.csv'}")


if __name__ == "__main__":
    main()
