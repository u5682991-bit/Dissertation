from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from src.decision_logic import DecisionConfig
from src.grid_search import (
    evaluate_config,
    infer_input_size,
    resolve_feature_paths,
    smooth_1d,
    to_windows,
)
from src.modeling import LSTMAnomalyNet
from src.utils import ensure_dir, load_config, set_seed


def extract_window_scores(
    df: pd.DataFrame,
    model: LSTMAnomalyNet,
    device: torch.device,
    seq_len: int,
    input_size: int,
    smoothing_window: int,
) -> tuple[list[np.ndarray], list[int]]:
    window_scores_list: list[np.ndarray] = []
    labels_list: list[int] = []

    with torch.no_grad():
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Scoring videos"):
            arr = np.load(row["feature_path"])["features"].astype(np.float32)
            if arr.ndim != 2 or arr.shape[0] == 0:
                probs = np.array([0.5], dtype=np.float32)
            else:
                windows = to_windows(arr, seq_len, input_size)
                x = torch.from_numpy(windows).to(device)
                logits = model(x)
                probs = torch.sigmoid(logits).cpu().numpy().astype(np.float32)

            window_scores_list.append(smooth_1d(probs, smoothing_window))
            labels_list.append(int(row["label"]))

    return window_scores_list, labels_list


def main(
    config_path: str,
    split: str,
    target_recall: float,
    feature_index: str,
    checkpoint: str,
    output_dir: str,
) -> None:
    cfg = load_config(config_path)
    set_seed(int(cfg["seed"]))

    paths = cfg["paths"]
    tr_cfg = cfg["train"]
    ev_cfg = cfg["eval"]

    output_root = Path(paths["output_root"])
    index_path = Path(feature_index)
    ckpt_path = Path(checkpoint)

    df = resolve_feature_paths(pd.read_csv(index_path), output_root)
    split_df = df[df["split"] == split].reset_index(drop=True)
    if len(split_df) == 0:
        raise RuntimeError(f"No rows found for split={split}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device)
    input_size = infer_input_size(df, ckpt)

    model = LSTMAnomalyNet(
        input_size=input_size,
        hidden_size=int(tr_cfg["hidden_size"]),
        num_layers=int(tr_cfg["num_layers"]),
        dropout=float(tr_cfg["dropout"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    print(f"Using device: {device}")
    print(f"Feature index: {index_path}")
    print(f"Checkpoint: {ckpt_path}")
    print(f"Input feature dim: {input_size}")
    print(f"Split: {split} ({len(split_df)} videos)")

    window_scores_list, labels_list = extract_window_scores(
        split_df,
        model,
        device,
        seq_len=int(tr_cfg["seq_len"]),
        input_size=input_size,
        smoothing_window=int(ev_cfg["smoothing_window"]),
    )

    aggregation = str(ev_cfg.get("score_aggregation", "fused"))

    topk_percent_list = [0.10, 0.15, 0.20, 0.25, 0.30]
    topk_weights = [0.45, 0.50, 0.55, 0.60]
    mean_weights = [0.35, 0.45, 0.50, 0.55]
    max_weights = [0.04, 0.06, 0.08, 0.10]
    window_enter_thresholds = [0.60, 0.65, 0.70, 0.75, 0.80]
    window_exit_thresholds = [0.40, 0.45, 0.50, 0.55]
    video_thresholds = [0.625, 0.650, 0.675, 0.700, 0.725]
    min_consecutive_enter_list = [1, 2, 3, 4, 5]
    min_consecutive_exit_list = [1, 2]

    total = (
        len(topk_percent_list)
        * len(topk_weights)
        * len(mean_weights)
        * len(max_weights)
        * len(window_enter_thresholds)
        * len(window_exit_thresholds)
        * len(video_thresholds)
        * len(min_consecutive_enter_list)
        * len(min_consecutive_exit_list)
    )
    print(f"Testing {total} expanded configurations")

    results = []
    pbar = tqdm(total=total, desc="Expanded grid search")
    for topk_percent in topk_percent_list:
        for w_topk in topk_weights:
            for w_mean in mean_weights:
                for w_max in max_weights:
                    weight_sum = w_topk + w_mean + w_max
                    w_topk_norm = w_topk / weight_sum
                    w_mean_norm = w_mean / weight_sum
                    w_max_norm = w_max / weight_sum

                    for w_enter in window_enter_thresholds:
                        for w_exit in window_exit_thresholds:
                            for v_thresh in video_thresholds:
                                for min_cons_enter in min_consecutive_enter_list:
                                    for min_cons_exit in min_consecutive_exit_list:
                                        config = DecisionConfig(
                                            window_threshold_enter=w_enter,
                                            window_threshold_exit=w_exit,
                                            min_consecutive_enter=min_cons_enter,
                                            min_consecutive_exit=min_cons_exit,
                                            video_threshold=v_thresh,
                                            w_topk=w_topk_norm,
                                            w_mean=w_mean_norm,
                                            w_max=w_max_norm,
                                        )
                                        metrics = evaluate_config(
                                            window_scores_list,
                                            labels_list,
                                            config,
                                            aggregation,
                                            topk_percent,
                                        )
                                        results.append(
                                            {
                                                "topk_percent": topk_percent,
                                                "w_topk": w_topk_norm,
                                                "w_mean": w_mean_norm,
                                                "w_max": w_max_norm,
                                                "window_enter": w_enter,
                                                "window_exit": w_exit,
                                                "video_threshold": v_thresh,
                                                "min_cons_enter": min_cons_enter,
                                                "min_cons_exit": min_cons_exit,
                                                "meets_target": int(metrics["recall"] >= target_recall),
                                                **metrics,
                                            }
                                        )
                                        pbar.update(1)
    pbar.close()

    results_df = pd.DataFrame(results)
    search_dir = ensure_dir(output_dir)
    result_path = Path(search_dir) / f"grid_search_expanded_results_{split}.csv"
    results_df.to_csv(result_path, index=False)

    meets = results_df[results_df["meets_target"] == 1].copy()
    print(f"Saved: {result_path}")
    print(f"Total configurations: {len(results_df)}")
    print(f"Configurations meeting Recall >= {target_recall:.2f}: {len(meets)}")

    if len(meets) > 0:
        best = meets.sort_values(
            ["fp", "fn", "f1", "fbeta", "precision"],
            ascending=[True, True, False, False, False],
        ).iloc[0]
    else:
        best = results_df.sort_values(["fbeta", "f1"], ascending=[False, False]).iloc[0]

    print("\nBest configuration:")
    for key in [
        "topk_percent",
        "w_topk",
        "w_mean",
        "w_max",
        "window_enter",
        "window_exit",
        "video_threshold",
        "min_cons_enter",
        "min_cons_exit",
        "recall",
        "precision",
        "f1",
        "fbeta",
        "auc",
        "tp",
        "fp",
        "fn",
        "tn",
    ]:
        print(f"  {key}: {best[key]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Expanded post-processing grid search")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    parser.add_argument("--target-recall", type=float, default=0.75)
    parser.add_argument("--feature-index", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    args = parser.parse_args()
    main(
        config_path=args.config,
        split=args.split,
        target_recall=args.target_recall,
        feature_index=args.feature_index,
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
    )
