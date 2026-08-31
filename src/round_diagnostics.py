from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def smooth_1d(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) == 0:
        return values
    kernel = np.ones(window, dtype=np.float32) / float(window)
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    padded = np.pad(values, (pad_left, pad_right), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def max_consecutive_true(mask: np.ndarray) -> int:
    best = 0
    current = 0
    for value in mask:
        if bool(value):
            current += 1
            best = max(best, current)
        else:
            current = 0
    return int(best)


def hysteresis_mask(scores: np.ndarray, enter: float, exit_: float) -> np.ndarray:
    mask = np.zeros(len(scores), dtype=bool)
    state = False
    for idx, score in enumerate(scores):
        if state:
            state = bool(score >= exit_)
        else:
            state = bool(score >= enter)
        mask[idx] = state
    return mask


def topk_mean(scores: np.ndarray, percent: float) -> float:
    if len(scores) == 0:
        return 0.5
    k = max(1, int(len(scores) * percent))
    return float(np.mean(np.partition(scores, -k)[-k:]))


def metrics_from_predictions(df: pd.DataFrame, pred_col: str, score_col: str, split: str, beta: float) -> dict:
    y_true = df["label"].astype(int).to_numpy()
    y_pred = df[pred_col].astype(int).to_numpy()
    y_score = df[score_col].astype(float).to_numpy()
    auc = 0.5 if len(np.unique(y_true)) < 2 else float(roc_auc_score(y_true, y_score))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "split": split,
        "num_videos": int(len(df)),
        "auc": auc,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "f_beta": float(fbeta_score(y_true, y_pred, beta=beta, zero_division=0)),
        "beta": float(beta),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    }


def per_type_metrics(df: pd.DataFrame, pred_col: str, score_col: str) -> pd.DataFrame:
    rows = []
    normal_df = df[df["label"].astype(int) == 0]
    anomaly_df = df[df["label"].astype(int) == 1]
    if len(normal_df) > 0:
        fp = int((normal_df[pred_col].astype(int) == 1).sum())
        rows.append(
            {
                "anomaly_type": "Normal",
                "support": int(len(normal_df)),
                "recall": np.nan,
                "false_positive_rate": float(fp / len(normal_df)),
                "mean_score": float(normal_df[score_col].mean()),
                "max_score": float(normal_df[score_col].max()),
                "tp": 0,
                "fp": fp,
                "fn": 0,
                "tn": int(len(normal_df) - fp),
            }
        )
    for anomaly_type, class_df in anomaly_df.groupby("anomaly_type"):
        tp = int((class_df[pred_col].astype(int) == 1).sum())
        fn = int((class_df[pred_col].astype(int) == 0).sum())
        rows.append(
            {
                "anomaly_type": anomaly_type,
                "support": int(len(class_df)),
                "recall": float(tp / len(class_df)) if len(class_df) else np.nan,
                "false_positive_rate": np.nan,
                "mean_score": float(class_df[score_col].mean()),
                "max_score": float(class_df[score_col].max()),
                "tp": tp,
                "fp": 0,
                "fn": fn,
                "tn": 0,
            }
        )
    return pd.DataFrame(rows).sort_values(["anomaly_type"]).reset_index(drop=True)


def add_window_stats(video_df: pd.DataFrame, window_df: pd.DataFrame, smoothing_window: int) -> pd.DataFrame:
    rows = []
    for video_name, group in window_df.groupby("video_name"):
        scores = group.sort_values("window_idx")["score_smoothed"].astype(float).to_numpy()
        raw_scores = group.sort_values("window_idx")["score_raw"].astype(float).to_numpy()
        rows.append(
            {
                "video_name": video_name,
                "window_mean": float(np.mean(scores)) if len(scores) else np.nan,
                "window_max": float(np.max(scores)) if len(scores) else np.nan,
                "window_topk_25": topk_mean(scores, 0.25),
                "window_raw_max": float(np.max(raw_scores)) if len(raw_scores) else np.nan,
                "num_windows_from_window_file": int(len(scores)),
                "max_consecutive_ge_0475": max_consecutive_true(scores >= 0.475),
                "max_consecutive_ge_0550": max_consecutive_true(scores >= 0.55),
                "max_consecutive_ge_0650": max_consecutive_true(scores >= 0.65),
                "resmoothed_max_w5": float(np.max(smooth_1d(raw_scores, smoothing_window))) if len(raw_scores) else np.nan,
            }
        )
    stats_df = pd.DataFrame(rows)
    return video_df.merge(stats_df, on="video_name", how="left")


def recompute_decisions(
    video_df: pd.DataFrame,
    window_df: pd.DataFrame,
    video_threshold: float,
    enter: float,
    exit_: float,
    min_enter: int,
    short_max_windows: int,
    short_threshold: float,
    short_min_consecutive: int,
) -> pd.Series:
    decisions: dict[str, int] = {}
    for video_name, group in window_df.groupby("video_name"):
        scores = group.sort_values("window_idx")["score_smoothed"].astype(float).to_numpy()
        mask = hysteresis_mask(scores, enter=enter, exit_=exit_)
        max_persistent = max_consecutive_true(mask)
        row = video_df.loc[video_df["video_name"] == video_name].iloc[0]
        video_score = float(row["score_smoothed"])
        num_windows = int(len(scores))
        effective_min = min(max(1, int(min_enter)), max(1, num_windows))
        base_pred = max_persistent >= effective_min and video_score >= video_threshold
        rescue = (
            (not base_pred)
            and short_max_windows > 0
            and num_windows <= short_max_windows
            and video_score >= short_threshold
            and max_persistent >= max(1, int(short_min_consecutive))
        )
        decisions[video_name] = int(base_pred or rescue)
    return video_df["video_name"].map(decisions).fillna(0).astype(int)


def make_error_table(df: pd.DataFrame) -> pd.DataFrame:
    errors = df[df["label"].astype(int) != df["pred_label"].astype(int)].copy()
    errors["error_type"] = np.where(errors["label"].astype(int) == 1, "FN", "FP")
    columns = [
        "error_type",
        "video_name",
        "anomaly_type",
        "label",
        "pred_label",
        "score_smoothed",
        "video_score",
        "num_windows",
        "window_mean",
        "window_max",
        "window_topk_25",
        "max_consecutive_anomaly",
        "max_consecutive_ge_0475",
        "max_consecutive_ge_0550",
        "max_consecutive_ge_0650",
        "short_video_rescue",
        "video_path",
    ]
    return errors[[col for col in columns if col in errors.columns]].sort_values(
        ["error_type", "anomaly_type", "score_smoothed"], ascending=[True, True, False]
    )


def run_round_1(prediction_dir: Path, output_dir: Path, beta: float, smoothing_window: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []

    for split in ["val", "test"]:
        video_file = prediction_dir / f"{split}_video_scores.csv"
        window_file = prediction_dir / f"{split}_window_scores.csv"
        if not video_file.exists() or not window_file.exists():
            raise FileNotFoundError(f"Missing prediction files for split={split} in {prediction_dir}")

        video_df = pd.read_csv(video_file)
        window_df = pd.read_csv(window_file)
        video_df = add_window_stats(video_df, window_df, smoothing_window=smoothing_window)

        baseline = metrics_from_predictions(video_df, "pred_label", "score_smoothed", split, beta)
        baseline["round"] = 1
        baseline["experiment"] = "baseline_existing_predictions"
        summary_rows.append(baseline)

        per_type_metrics(video_df, "pred_label", "score_smoothed").to_csv(
            output_dir / f"{split}_per_type_baseline.csv", index=False
        )
        make_error_table(video_df).to_csv(output_dir / f"{split}_errors_baseline.csv", index=False)

        if split == "val":
            first = video_df.iloc[0]
            enter = float(first.get("window_threshold_enter", 0.475))
            exit_ = float(first.get("window_threshold_exit", 0.25))
            min_enter = int(first.get("min_consecutive_enter", 2))
            short_max_windows = int(first.get("short_video_max_windows", 6))
            short_threshold = float(first.get("short_video_threshold", 0.775))
            short_min_consecutive = int(first.get("short_video_min_consecutive", 3))
            sweep_rows = []
            for threshold in np.round(np.arange(0.35, 0.801, 0.025), 3):
                pred_col = f"pred_at_{threshold:.3f}"
                video_df[pred_col] = recompute_decisions(
                    video_df=video_df,
                    window_df=window_df,
                    video_threshold=float(threshold),
                    enter=enter,
                    exit_=exit_,
                    min_enter=min_enter,
                    short_max_windows=short_max_windows,
                    short_threshold=short_threshold,
                    short_min_consecutive=short_min_consecutive,
                )
                row = metrics_from_predictions(video_df, pred_col, "score_smoothed", split, beta)
                row["video_threshold"] = float(threshold)
                row["window_threshold_enter"] = enter
                row["window_threshold_exit"] = exit_
                row["min_consecutive_enter"] = min_enter
                row["short_video_threshold"] = short_threshold
                sweep_rows.append(row)
            sweep_df = pd.DataFrame(sweep_rows).sort_values(
                ["f_beta", "f1", "recall", "precision"], ascending=[False, False, False, False]
            )
            sweep_df.to_csv(output_dir / "val_video_threshold_sweep.csv", index=False)

    pd.DataFrame(summary_rows).to_csv(output_dir / "round_001_summary.csv", index=False)


def extract_decision_defaults(video_df: pd.DataFrame) -> dict:
    first = video_df.iloc[0]
    return {
        "enter": float(first.get("window_threshold_enter", 0.475)),
        "exit": float(first.get("window_threshold_exit", 0.25)),
        "min_enter": int(first.get("min_consecutive_enter", 2)),
        "short_max_windows": int(first.get("short_video_max_windows", 6)),
        "short_threshold": float(first.get("short_video_threshold", 0.775)),
        "short_min_consecutive": int(first.get("short_video_min_consecutive", 3)),
    }


def evaluate_decision_config(
    video_df: pd.DataFrame,
    window_df: pd.DataFrame,
    split: str,
    beta: float,
    video_threshold: float,
    short_threshold: float,
    short_min_consecutive: int,
    defaults: dict,
) -> tuple[dict, pd.DataFrame]:
    scored_df = video_df.copy()
    scored_df["pred_round2"] = recompute_decisions(
        video_df=scored_df,
        window_df=window_df,
        video_threshold=video_threshold,
        enter=float(defaults["enter"]),
        exit_=float(defaults["exit"]),
        min_enter=int(defaults["min_enter"]),
        short_max_windows=int(defaults["short_max_windows"]),
        short_threshold=short_threshold,
        short_min_consecutive=short_min_consecutive,
    )
    row = metrics_from_predictions(scored_df, "pred_round2", "score_smoothed", split, beta)
    row.update(
        {
            "video_threshold": float(video_threshold),
            "window_threshold_enter": float(defaults["enter"]),
            "window_threshold_exit": float(defaults["exit"]),
            "min_consecutive_enter": int(defaults["min_enter"]),
            "short_video_max_windows": int(defaults["short_max_windows"]),
            "short_video_threshold": float(short_threshold),
            "short_video_min_consecutive": int(short_min_consecutive),
        }
    )
    return row, scored_df


def run_round_2(
    prediction_dir: Path,
    output_dir: Path,
    beta: float,
    smoothing_window: int,
    max_val_fp: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    data = {}
    for split in ["val", "test"]:
        video_df = pd.read_csv(prediction_dir / f"{split}_video_scores.csv")
        window_df = pd.read_csv(prediction_dir / f"{split}_window_scores.csv")
        video_df = add_window_stats(video_df, window_df, smoothing_window=smoothing_window)
        data[split] = (video_df, window_df)

    val_video_df, val_window_df = data["val"]
    defaults = extract_decision_defaults(val_video_df)

    video_thresholds = np.round(np.arange(0.50, 0.701, 0.025), 3)
    short_thresholds = np.round(np.arange(0.475, 0.626, 0.025), 3).tolist() + [0.675, 0.725, 0.775]
    short_min_values = [1, 2, 3]

    rows = []
    for video_threshold in video_thresholds:
        for short_threshold in short_thresholds:
            for short_min in short_min_values:
                row, _ = evaluate_decision_config(
                    video_df=val_video_df,
                    window_df=val_window_df,
                    split="val",
                    beta=beta,
                    video_threshold=float(video_threshold),
                    short_threshold=float(short_threshold),
                    short_min_consecutive=int(short_min),
                    defaults=defaults,
                )
                rows.append(row)

    grid_df = pd.DataFrame(rows).sort_values(
        ["f_beta", "f1", "recall", "precision"], ascending=[False, False, False, False]
    )
    grid_df.to_csv(output_dir / "val_short_rescue_grid.csv", index=False)

    constrained = grid_df[grid_df["fp"].astype(int) <= int(max_val_fp)].copy()
    selected = constrained.iloc[0] if len(constrained) else grid_df.iloc[0]
    selected.to_frame().T.to_csv(output_dir / "round_002_selected_config.csv", index=False)

    test_video_df, test_window_df = data["test"]
    test_metrics, test_scored = evaluate_decision_config(
        video_df=test_video_df,
        window_df=test_window_df,
        split="test",
        beta=beta,
        video_threshold=float(selected["video_threshold"]),
        short_threshold=float(selected["short_video_threshold"]),
        short_min_consecutive=int(selected["short_video_min_consecutive"]),
        defaults=defaults,
    )
    pd.DataFrame([test_metrics]).to_csv(output_dir / "test_metrics_selected_config.csv", index=False)
    per_type_metrics(test_scored, "pred_round2", "score_smoothed").to_csv(
        output_dir / "test_per_type_selected_config.csv", index=False
    )
    error_df = test_scored.copy()
    error_df["pred_label"] = error_df["pred_round2"]
    make_error_table(error_df).to_csv(output_dir / "test_errors_selected_config.csv", index=False)


def resolve_feature_path(feature_path: str, output_root: Path) -> Path:
    path = Path(feature_path)
    return path if path.is_absolute() else output_root / path


def npz_feature_stats(path: Path) -> dict:
    if not path.exists():
        return {
            "feature_file_exists": False,
            "npz_feature_rows": np.nan,
            "npz_feature_dim": np.nan,
            "npz_kept_frames": np.nan,
            "npz_roi_detected": np.nan,
            "npz_roi_reused": np.nan,
        }
    with np.load(path) as data:
        features = data["features"] if "features" in data else np.zeros((0, 0), dtype=np.float32)
        kept = data["kept_frame_indices"] if "kept_frame_indices" in data else np.zeros((0,), dtype=np.int64)
        roi_source = data["roi_source"] if "roi_source" in data else np.zeros((0,), dtype=np.int8)
        rows = int(features.shape[0]) if features.ndim >= 1 else 0
        dim = int(features.shape[1]) if features.ndim == 2 else 0
        return {
            "feature_file_exists": True,
            "npz_feature_rows": rows,
            "npz_feature_dim": dim,
            "npz_kept_frames": int(len(kept)),
            "npz_roi_detected": int((roi_source == 1).sum()) if len(roi_source) else 0,
            "npz_roi_reused": int((roi_source == 2).sum()) if len(roi_source) else 0,
        }


def run_round_3(
    prediction_dir: Path,
    feature_index: Path,
    output_root: Path,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    index_df = pd.read_csv(feature_index)
    index_cols = [
        "video_name",
        "feature_path",
        "split",
        "num_frames",
        "sampled_frames",
        "skipped_no_roi",
        "reused_roi",
        "person_or_reuse_ratio",
        "reuse_ratio",
        "empty_features",
        "feature_dim",
        "max_reuse_frames",
    ]
    index_df = index_df[[col for col in index_cols if col in index_df.columns]].copy()

    all_rows = []
    for split in ["val", "test"]:
        video_df = pd.read_csv(prediction_dir / f"{split}_video_scores.csv")
        video_df["outcome"] = np.select(
            [
                (video_df["label"].astype(int) == 1) & (video_df["pred_label"].astype(int) == 1),
                (video_df["label"].astype(int) == 1) & (video_df["pred_label"].astype(int) == 0),
                (video_df["label"].astype(int) == 0) & (video_df["pred_label"].astype(int) == 1),
                (video_df["label"].astype(int) == 0) & (video_df["pred_label"].astype(int) == 0),
            ],
            ["TP", "FN", "FP", "TN"],
            default="unknown",
        )
        merged = video_df.merge(index_df, on="video_name", how="left", suffixes=("", "_index"))
        stats_rows = []
        for _, row in merged.iterrows():
            fpath = resolve_feature_path(str(row.get("feature_path", "")), output_root)
            stats_rows.append(npz_feature_stats(fpath))
        stats_df = pd.DataFrame(stats_rows)
        merged = pd.concat([merged.reset_index(drop=True), stats_df], axis=1)
        merged["round"] = 3
        merged["split"] = split
        all_rows.append(merged)

    coverage_df = pd.concat(all_rows, ignore_index=True)
    coverage_df.to_csv(output_dir / "feature_coverage_all_videos.csv", index=False)

    group_cols = ["split", "outcome", "anomaly_type"]
    summary = (
        coverage_df.groupby(group_cols, dropna=False)
        .agg(
            videos=("video_name", "count"),
            mean_score=("score_smoothed", "mean"),
            mean_num_windows=("num_windows", "mean"),
            median_num_windows=("num_windows", "median"),
            mean_feature_rows=("npz_feature_rows", "mean"),
            median_feature_rows=("npz_feature_rows", "median"),
            empty_feature_files=("empty_features", "sum"),
            mean_person_or_reuse_ratio=("person_or_reuse_ratio", "mean"),
            mean_reuse_ratio=("reuse_ratio", "mean"),
            mean_skipped_no_roi=("skipped_no_roi", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(output_dir / "feature_coverage_by_error_type.csv", index=False)

    target_fns = coverage_df[
        (coverage_df["outcome"] == "FN")
        & (coverage_df["anomaly_type"].isin(["RoadAccidents", "Vandalism"]))
    ].copy()
    detail_cols = [
        "split",
        "video_name",
        "anomaly_type",
        "score_smoothed",
        "num_windows",
        "npz_feature_rows",
        "npz_kept_frames",
        "npz_roi_detected",
        "npz_roi_reused",
        "empty_features",
        "sampled_frames",
        "skipped_no_roi",
        "person_or_reuse_ratio",
        "reuse_ratio",
        "feature_path",
        "video_path",
    ]
    target_fns[[col for col in detail_cols if col in target_fns.columns]].to_csv(
        output_dir / "feature_coverage_target_fns.csv", index=False
    )

    global_summary = pd.DataFrame(
        [
            {
                "split": split,
                "videos": int(len(df)),
                "empty_feature_files": int(df["empty_features"].fillna(0).astype(int).sum()),
                "one_window_videos": int((df["num_windows"].astype(int) == 1).sum()),
                "neutral_score_05_videos": int(np.isclose(df["score_smoothed"].astype(float), 0.5).sum()),
                "fn_target_count": int(
                    (
                        (df["outcome"] == "FN")
                        & (df["anomaly_type"].isin(["RoadAccidents", "Vandalism"]))
                    ).sum()
                ),
            }
            for split, df in coverage_df.groupby("split")
        ]
    )
    global_summary.to_csv(output_dir / "feature_coverage_summary.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int, default=1, choices=[1, 2, 3])
    parser.add_argument("--prediction-dir", type=Path, default=Path("outputs/predictions_video_f2_best"))
    parser.add_argument("--feature-index", type=Path, default=Path("outputs/indices/feature_index_mobilenetv3_large_hybrid_roi.csv"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--beta", type=float, default=2.0)
    parser.add_argument("--smoothing-window", type=int, default=5)
    parser.add_argument("--max-val-fp", type=int, default=45)
    args = parser.parse_args()

    output_dir = args.output_dir or Path(f"outputs/optimization_rounds/round_{args.round:03d}")
    if args.round == 1:
        run_round_1(
            prediction_dir=args.prediction_dir,
            output_dir=output_dir,
            beta=args.beta,
            smoothing_window=args.smoothing_window,
        )
    elif args.round == 2:
        run_round_2(
            prediction_dir=args.prediction_dir,
            output_dir=output_dir,
            beta=args.beta,
            smoothing_window=args.smoothing_window,
            max_val_fp=args.max_val_fp,
        )
    else:
        run_round_3(
            prediction_dir=args.prediction_dir,
            feature_index=args.feature_index,
            output_root=args.output_root,
            output_dir=output_dir,
        )
    print(f"Round {args.round} diagnostics saved to: {output_dir}")


if __name__ == "__main__":
    main()
