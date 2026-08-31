from __future__ import annotations

import json
import os
import pickle
import shutil
import time
import uuid
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path.cwd() / ".ultralytics"))

import cv2
import numpy as np
import pandas as pd
import torch
from flask import Flask, Response, jsonify, redirect, render_template_string, request, send_from_directory, url_for
from torchvision import transforms
from ultralytics import YOLO

from src.decision_logic import DecisionConfig, decide_video_anomaly, fused_pooling
from src.extract_features_mobilenetv3 import MobileNetV3LargeFeatureExtractor
from src.extract_scene_fallback_subset import extract_video_features_scene_fallback
from src.final_realtime_decision import load_manifest
from src.generate_final_demo_assets import draw_overlay
from src.modeling import LSTMAnomalyNet
from src.predict import smooth_1d, to_windows
from src.round11_quality_calibrator import FEATURE_COLUMNS, prepare_features
from src.utils import ensure_dir, load_config, set_seed


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FINAL_DIR = PROJECT_ROOT / "outputs" / "final_realtime_model"
DEMO_DIR = FINAL_DIR / "demo_assets"
UPLOAD_DIR = ensure_dir(FINAL_DIR / "uploaded_videos")
UPLOAD_RESULT_DIR = ensure_dir(FINAL_DIR / "upload_results")
MANIFEST_PATH = FINAL_DIR / "final_model_manifest.json"


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024 * 1024

_RUNTIME: dict[str, object] = {}


def rel(path: Path) -> str:
    return str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")


def load_runtime() -> dict[str, object]:
    if _RUNTIME:
        return _RUNTIME

    manifest = load_manifest(str(MANIFEST_PATH))
    cfg = load_config(PROJECT_ROOT / manifest["base_config"])
    set_seed(int(cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint_path = PROJECT_ROOT / "outputs/final_realtime_model/artifacts/best_lstm.pt"
    calibrator_path = PROJECT_ROOT / "outputs/final_realtime_model/artifacts/quality_calibrator_random_forest.pkl"

    ckpt = torch.load(checkpoint_path, map_location=device)
    input_size = int(ckpt.get("input_size", 960))
    tr_cfg = cfg["train"]
    model = LSTMAnomalyNet(
        input_size=input_size,
        hidden_size=int(tr_cfg["hidden_size"]),
        num_layers=int(tr_cfg["num_layers"]),
        dropout=float(tr_cfg["dropout"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    with calibrator_path.open("rb") as f:
        calibrator = pickle.load(f)

    ext_cfg = cfg["extract"]
    yolo = YOLO(ext_cfg["yolo_model"])
    yolo.to(device)
    feature_model = MobileNetV3LargeFeatureExtractor().to(device).eval()

    _RUNTIME.update(
        {
            "manifest": manifest,
            "cfg": cfg,
            "device": device,
            "model": model,
            "calibrator": calibrator,
            "yolo": yolo,
            "feature_model": feature_model,
            "input_size": input_size,
        }
    )
    return _RUNTIME


def metric_dict(path: str, label: str) -> dict:
    row = pd.read_csv(PROJECT_ROOT / path).iloc[0]
    return {
        "label": label,
        "f2": float(row.get("f_beta", row.get("f2", 0.0))),
        "precision": float(row["precision"]),
        "recall": float(row["recall"]),
        "fp": int(float(row["fp"])),
        "fn": int(float(row["fn"])),
        "tp": int(float(row["tp"])),
        "tn": int(float(row["tn"])),
    }


def dashboard_data() -> dict:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    metrics = [
        metric_dict("outputs/optimization_rounds/round_007/threshold_calibration_wide/test_fp40.csv", "Round 7 Mixed Fallback"),
        metric_dict("outputs/optimization_rounds/round_009_source_aware/test_fp36.csv", "Round 9 Source-Aware"),
        metric_dict("outputs/optimization_rounds/round_011_quality_calibrator/logistic_test_fp30.csv", "Round 11 Quality Logistic"),
        metric_dict("outputs/optimization_rounds/round_012_hard_negative/quality_calibrator_w3/random_forest_test_fp38.csv", "Final Round 12"),
    ]
    final_scores = pd.read_csv(PROJECT_ROOT / "outputs/optimization_rounds/round_012_hard_negative/quality_calibrator_w3/random_forest_test_video_scores_fp38.csv")
    errors = final_scores[final_scores["calibrated_error_type"].isin(["FP", "FN"])].copy()
    fn_rows = (
        errors[errors["calibrated_error_type"].eq("FN")]
        .sort_values("calibrated_score", ascending=False)
        [["video_name", "anomaly_type", "feature_source", "video_score", "calibrated_score", "num_windows"]]
        .to_dict("records")
    )
    fp_rows = (
        errors[errors["calibrated_error_type"].eq("FP")]
        .sort_values("calibrated_score", ascending=False)
        [["video_name", "anomaly_type", "feature_source", "video_score", "calibrated_score", "num_windows"]]
        .head(16)
        .to_dict("records")
    )
    mp4_videos = sorted((DEMO_DIR / "demo_videos").glob("*.mp4"))
    avi_videos = sorted((DEMO_DIR / "demo_videos").glob("*.avi"))
    video_paths = mp4_videos if mp4_videos else avi_videos
    videos = [rel(p) for p in video_paths]
    frame_paths = sorted((DEMO_DIR / "demo_frames").glob("*.jpg"))
    playback_paths = sorted((DEMO_DIR / "demo_playback_frames").glob("*.jpg"))
    if not playback_paths:
        playback_paths = frame_paths
    frames = [rel(p) for p in frame_paths]
    video_by_prefix = {
        path.stem.replace("_final_demo", ""): rel(path)
        for path in video_paths
    }
    grouped_frames: dict[str, list[str]] = {}
    for path in playback_paths:
        marker = "_play_" if "_play_" in path.stem else "_frame_"
        prefix = path.stem.split(marker)[0]
        grouped_frames.setdefault(prefix, []).append(rel(path))
    frame_groups = [
        {
            "name": prefix,
            "frames": grouped_frames[prefix],
            "video": video_by_prefix.get(prefix, ""),
        }
        for prefix in sorted(grouped_frames)
    ]
    selected = pd.read_csv(DEMO_DIR / "selected_demo_videos.csv").to_dict("records") if (DEMO_DIR / "selected_demo_videos.csv").exists() else []
    result_figures = [
        {
            "title": "Confusion Matrix",
            "path": "outputs/thesis_figures/round12_best/01_confusion_matrix_round12_rf_fp38.png",
            "note": "Figure caption: confusion matrix of the final Round 12 operating point.",
        },
        {
            "title": "Per-Class Recall",
            "path": "outputs/thesis_figures/round12_best/02_per_class_recall_round12_rf_fp38.png",
            "note": "Figure caption: recall by anomaly class on the test split.",
        },
        {
            "title": "Calibrated Score Distribution",
            "path": "outputs/thesis_figures/round12_best/03_calibrated_score_distribution_round12_rf_fp38.png",
            "note": "Figure caption: calibrated normal and anomaly score distributions.",
        },
        {
            "title": "Calibration Trade-Off",
            "path": "outputs/thesis_figures/round12_best/04_calibration_tradeoff_round12_rf.png",
            "note": "Figure caption: precision, recall and F2 across false-positive budgets.",
        },
        {
            "title": "Training History",
            "path": "outputs/thesis_figures/round12_best/05_training_history_round12_w3.png",
            "note": "Figure caption: weighted LSTM training loss and validation metrics.",
        },
        {
            "title": "System Architecture",
            "path": "outputs/thesis_figures/round12_best/11_system_architecture.png",
            "note": "Figure caption: end-to-end final anomaly detection pipeline from video input to calibrated dashboard output.",
        },
        {
            "title": "Dashboard Overview",
            "path": "outputs/thesis_figures/round12_best/12_dashboard_overview_summary.png",
            "note": "Figure caption: final dashboard pages, core metrics, and presentation features.",
        },
    ]
    explainability_figures = [
        {
            "title": "RF Calibrator Feature Importance",
            "path": "outputs/thesis_figures/round12_best/06_rf_calibrator_feature_importance.png",
            "note": "Figure caption: feature importance of the final RandomForest quality calibrator.",
        },
        {
            "title": "Correct Detection Case Gallery",
            "path": "outputs/thesis_figures/round12_best/07_case_based_tp_explanation_gallery.png",
            "note": "Figure caption: representative true-positive cases with frames, scores, threshold and temporal persistence.",
        },
        {
            "title": "Decision Margin by Error Type",
            "path": "outputs/thesis_figures/round12_best/08_decision_margin_by_error_type.png",
            "note": "Figure caption: score margin relative to the final threshold, grouped by TP, TN, FP and FN.",
        },
        {
            "title": "False Positive / False Negative Cases",
            "path": "outputs/thesis_figures/round12_best/09_error_case_gallery_fp_fn.png",
            "note": "Figure caption: representative false-positive and false-negative examples with sampled frames.",
        },
        {
            "title": "Window-Level Temporal Timelines",
            "path": "outputs/thesis_figures/round12_best/10_window_score_timeline_cases.png",
            "note": "Figure caption: temporal window scores for representative TP, FP and FN videos.",
        },
    ]
    case_detail_rows = (
        pd.concat(
            [
                final_scores[final_scores["calibrated_error_type"].eq("TP")].sort_values("calibrated_score", ascending=False).head(4),
                final_scores[final_scores["calibrated_error_type"].eq("FP")].sort_values("calibrated_score", ascending=False).head(4),
                final_scores[final_scores["calibrated_error_type"].eq("FN")].sort_values("calibrated_score", ascending=True).head(4),
            ],
            ignore_index=True,
        )[
            [
                "video_name",
                "anomaly_type",
                "calibrated_error_type",
                "video_score",
                "calibrated_score",
                "calibrated_threshold",
                "confidence",
                "max_consecutive_anomaly",
                "num_windows",
            ]
        ].to_dict("records")
    )
    return {
        "manifest": manifest,
        "metrics": metrics,
        "final": metrics[-1],
        "fn_rows": fn_rows,
        "fp_rows": fp_rows,
        "videos": videos,
        "frames": frames,
        "frame_groups": frame_groups,
        "selected": selected,
        "result_figures": result_figures,
        "explainability_figures": explainability_figures,
        "case_detail_rows": case_detail_rows,
        "thesis_assets": result_figures + explainability_figures,
    }


def score_video(video_path: Path, job_dir: Path) -> dict:
    runtime = load_runtime()
    cfg = runtime["cfg"]
    ext_cfg = cfg["extract"]
    tr_cfg = cfg["train"]
    ev_cfg = cfg["eval"]
    device = runtime["device"]
    input_size = int(runtime["input_size"])

    result = extract_video_features_scene_fallback(
        video_path=str(video_path),
        yolo=runtime["yolo"],
        feat_model=runtime["feature_model"],
        device=device,
        sample_fps=float(ext_cfg["sample_fps"]),
        yolo_conf=float(ext_cfg["yolo_conf"]),
        person_class_id=int(ext_cfg["person_class_id"]),
        min_box_area=int(ext_cfg["min_box_area"]),
        image_size=int(ext_cfg["image_size"]),
        max_frames=int(ext_cfg["max_frames_per_video"]),
        max_reuse_frames=int(ext_cfg.get("max_reuse_frames", 12)),
    )
    features = result["features"].astype(np.float32)
    feature_path = job_dir / "features_scene_fallback.npz"
    np.savez_compressed(feature_path, features=features)

    if features.ndim != 2 or features.shape[0] == 0:
        probs = np.array([0.5], dtype=np.float32)
    else:
        windows = to_windows(features, int(tr_cfg["seq_len"]), input_size)
        with torch.no_grad():
            logits = runtime["model"](torch.from_numpy(windows).to(device))
            probs = torch.sigmoid(logits).cpu().numpy().astype(np.float32)

    probs_sm = smooth_1d(probs, int(ev_cfg.get("smoothing_window", 5)))
    fusion_cfg = ev_cfg.get("fusion_weights", {})
    video_score = fused_pooling(
        probs_sm,
        float(ev_cfg.get("topk_percent", 0.15)),
        float(fusion_cfg.get("topk", 0.5256291909881323)),
        float(fusion_cfg.get("mean", 0.3936585373974088)),
        float(fusion_cfg.get("max", 0.08071227161445883)),
    )

    source_decision = {
        "hybrid_video_threshold": 0.7,
        "fallback_video_threshold": 0.925,
        "hybrid_short_threshold": 0.55,
        "fallback_short_threshold": 0.775,
    }
    feature_source = "scene_fallback"
    source_video_threshold = source_decision["fallback_video_threshold"]
    source_short_threshold = source_decision["fallback_short_threshold"]
    decision_cfg = DecisionConfig(
        window_threshold_enter=float(ev_cfg.get("window_threshold_enter", 0.475)),
        window_threshold_exit=float(ev_cfg.get("window_threshold_exit", 0.25)),
        min_consecutive_enter=2,
        min_consecutive_exit=2,
        video_threshold=source_video_threshold,
        short_video_max_windows=6,
        short_video_threshold=source_short_threshold,
        short_video_min_consecutive=1,
    )
    decision = decide_video_anomaly(probs_sm, video_score, decision_cfg)

    fallback_num_frames = int(features.shape[0]) if features.ndim == 2 else 0
    fallback_sampled = int(result["sampled_frame_count"])
    fallback_full = int(result["full_frame_count"])
    fallback_reused = int(result["reused_roi_count"])
    fallback_person_or_reuse_ratio = float((fallback_num_frames - fallback_full) / fallback_sampled) if fallback_sampled > 0 else 0.0
    fallback_full_frame_ratio = float(fallback_full / fallback_num_frames) if fallback_num_frames > 0 else 0.0

    row = {
        "video_path": str(video_path),
        "video_name": video_path.name,
        "label": 0,
        "anomaly_type": "Uploaded",
        "source_dir": "upload",
        "score_raw": float(video_score),
        "score_smoothed": float(video_score),
        "pred_label": int(decision.pred_label),
        "aggregation": "fused",
        "video_score": float(video_score),
        "confidence": float(decision.confidence),
        "window_threshold_enter": float(decision_cfg.window_threshold_enter),
        "window_threshold_exit": float(decision_cfg.window_threshold_exit),
        "video_threshold": float(source_video_threshold),
        "min_consecutive_enter": 2,
        "min_consecutive_exit": 2,
        "max_consecutive_anomaly": int(decision.details["max_consecutive_anomaly"]),
        "base_pred_label": int(decision.details["base_pred_label"]),
        "short_video_rescue": bool(decision.details["short_video_rescue"]),
        "short_video_max_windows": 6,
        "short_video_threshold": float(source_short_threshold),
        "short_video_min_consecutive": 1,
        "num_windows": int(len(probs)),
        "split": "upload",
        "feature_source": feature_source,
        "source_aware_video_threshold": float(source_video_threshold),
        "source_aware_short_threshold": float(source_short_threshold),
        "source_aware_base_pred_label": int(decision.details["base_pred_label"]),
        "source_aware_short_video_rescue": int(decision.details["short_video_rescue"]),
        "fallback_num_frames": fallback_num_frames,
        "fallback_sampled_frames": fallback_sampled,
        "fallback_skipped_no_roi": int(result["skipped_no_roi_count"]),
        "fallback_reused_roi": fallback_reused,
        "fallback_full_frame": fallback_full,
        "fallback_person_or_reuse_ratio": fallback_person_or_reuse_ratio,
        "fallback_full_frame_ratio": fallback_full_frame_ratio,
        "mixed_person_or_reuse_ratio": fallback_person_or_reuse_ratio,
        "mixed_reuse_ratio": float(fallback_reused / fallback_num_frames) if fallback_num_frames > 0 else 0.0,
    }
    row["is_scene_fallback"] = 1
    row["is_short_video"] = int(row["num_windows"] <= 6)
    row["score_margin_video"] = float(row["video_score"] - row["source_aware_video_threshold"])
    row["score_margin_short"] = float(row["video_score"] - row["source_aware_short_threshold"])

    prepared = prepare_features(pd.DataFrame([row]))
    calibrated_score = float(runtime["calibrator"].predict_proba(prepared[FEATURE_COLUMNS])[:, 1][0])
    threshold = float(runtime["manifest"]["quality_calibrator"]["threshold"])
    final_label = int(calibrated_score >= threshold)
    row["calibrated_score"] = calibrated_score
    row["calibrated_threshold"] = threshold
    row["calibrated_pred_label"] = final_label
    row["final_pred_name"] = "ANOMALY" if final_label == 1 else "NORMAL"

    pd.DataFrame([row]).to_csv(job_dir / "final_video_scores.csv", index=False)
    pd.DataFrame(
        {
            "video_path": str(video_path),
            "video_name": video_path.name,
            "window_idx": list(range(len(probs_sm))),
            "score_raw": probs.tolist(),
            "score_smoothed": probs_sm.tolist(),
        }
    ).to_csv(job_dir / "window_scores.csv", index=False)

    annotated_path = job_dir / f"{video_path.stem}_uploaded_detection.avi"
    make_upload_annotation(video_path, row, probs_sm.tolist(), annotated_path)
    row["annotated_video"] = rel(annotated_path)
    row["result_csv"] = rel(job_dir / "final_video_scores.csv")
    return row


def make_upload_annotation(video_path: Path, row: dict, window_scores: list[float], output_path: Path) -> None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 1e-3 else 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"XVID"), fps, (width, height))
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        progress = frame_idx / max(1, total_frames - 1)
        pos = progress * max(0, len(window_scores) - 1)
        lower = int(pos)
        upper = min(lower + 1, len(window_scores) - 1)
        alpha = pos - lower
        window_score = float((1 - alpha) * window_scores[lower] + alpha * window_scores[upper]) if window_scores else 0.5
        annotated = draw_overlay(
            frame,
            video_name=str(row["video_name"]),
            anomaly_type="Uploaded",
            final_score=float(row["calibrated_score"]),
            window_score=window_score,
            threshold=float(row["calibrated_threshold"]),
            pred_name=str(row["final_pred_name"]),
        )
        out.write(annotated)
        frame_idx += 1
    cap.release()
    out.release()


HTML = r"""
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>UCF-Crimes Realtime Anomaly Detection Dashboard</title>
  <style>
    :root { --bg:#f5f7fa; --panel:#fff; --line:#d8dee8; --text:#17202c; --muted:#667085; --blue:#2f65b0; --green:#257a55; --red:#bf3f3a; }
    * { box-sizing:border-box; }
    body { margin:0; font-family:Segoe UI, Arial, sans-serif; background:var(--bg); color:var(--text); letter-spacing:0; }
    header { background:#fff; border-bottom:1px solid var(--line); padding:24px 32px; position:sticky; top:0; z-index:2; }
    header h1 { margin:0 0 8px; font-size:28px; }
    nav { display:flex; gap:8px; flex-wrap:wrap; margin-top:14px; }
    nav a { color:var(--blue); background:#eef4ff; border:1px solid #c8d7f2; border-radius:6px; padding:8px 11px; text-decoration:none; font-weight:700; font-size:13px; }
    nav a.active { background:var(--blue); color:#fff; border-color:var(--blue); }
    main { max-width:1500px; margin:0 auto; padding:22px 32px 48px; }
    section { background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:18px; margin-bottom:18px; }
    h2 { margin:0 0 14px; font-size:19px; }
    .grid { display:grid; gap:14px; }
    .grid4 { grid-template-columns:repeat(4, minmax(0,1fr)); }
    .grid3 { grid-template-columns:repeat(3, minmax(0,1fr)); }
    .grid2 { grid-template-columns:repeat(2, minmax(0,1fr)); }
    .card { border:1px solid var(--line); border-radius:8px; padding:14px; background:#fbfcfe; }
    .metric span { color:var(--muted); font-size:13px; }
    .metric strong { display:block; font-size:30px; margin:7px 0; }
    .pipeline { display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); gap:10px; }
    .step { border-left:4px solid var(--blue); min-height:92px; }
    table { width:100%; border-collapse:collapse; font-size:13px; }
    th,td { text-align:left; padding:8px 9px; border-bottom:1px solid var(--line); vertical-align:top; }
    th { background:#f8fafc; }
    video,img { width:100%; border-radius:8px; border:1px solid var(--line); background:#111827; }
    .gallery { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:12px; }
    .page { display:none; }
    .page.active { display:block; }
    .figure-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; }
    .figure-card { border:1px solid var(--line); border-radius:8px; background:#fbfcfe; overflow:hidden; }
    .figure-card img { width:100%; aspect-ratio:16/9; object-fit:contain; display:block; background:#fff; border:0; border-bottom:1px solid var(--line); border-radius:0; }
    .figure-body { padding:13px; }
    .figure-body h3 { margin:0 0 8px; font-size:16px; }
    .figure-body p { margin:0 0 8px; color:var(--muted); line-height:1.5; }
    .figure-body a { color:var(--blue); font-size:13px; font-weight:700; text-decoration:none; }
    .caption { color:var(--muted); font-size:12px; margin-top:6px; overflow-wrap:anywhere; }
    .frame-player img { aspect-ratio:16/9; object-fit:cover; display:block; }
    .player-controls { display:flex; gap:8px; align-items:center; margin-top:8px; }
    .player-controls button { padding:7px 10px; font-size:12px; }
    .player-controls a { color:var(--blue); font-size:12px; font-weight:600; text-decoration:none; }
    .modal-backdrop { position:fixed; inset:0; display:none; align-items:center; justify-content:center; background:rgba(15,23,42,.78); z-index:20; padding:24px; }
    .modal-backdrop.active { display:flex; }
    .modal-panel { width:min(1120px, 96vw); background:#0f172a; border:1px solid #334155; border-radius:8px; box-shadow:0 24px 80px rgba(0,0,0,.45); overflow:hidden; }
    .modal-header { display:flex; align-items:center; justify-content:space-between; gap:12px; padding:12px 14px; color:#e5e7eb; border-bottom:1px solid #334155; }
    .modal-header strong { font-size:15px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
    .modal-header button { background:#334155; padding:7px 10px; }
    .modal-panel img { width:100%; max-height:72vh; object-fit:contain; display:block; border:0; border-radius:0; background:#000; }
    .modal-controls { display:flex; align-items:center; gap:10px; padding:12px 14px; background:#111827; flex-wrap:wrap; }
    .modal-controls button { padding:8px 12px; background:#2f65b0; }
    .modal-controls a, .modal-controls span { color:#dbeafe; font-size:13px; text-decoration:none; }
    .code { font-family:Consolas, monospace; background:#111827; color:#e5e7eb; padding:12px; border-radius:8px; overflow:auto; font-size:13px; }
    .result { border-left:5px solid var(--green); }
    .danger { border-left-color:var(--red); }
    input,button,select { font:inherit; }
    input[type=file], input[type=text], input[type=number] { border:1px solid var(--line); border-radius:6px; padding:9px; width:100%; background:#fff; }
    button { border:0; border-radius:6px; padding:10px 14px; background:var(--blue); color:white; font-weight:700; cursor:pointer; }
    .muted { color:var(--muted); }
    @media (max-width:1000px) { .grid4,.grid3,.grid2,.pipeline,.gallery,.figure-grid { grid-template-columns:1fr; } main,header { padding-left:16px; padding-right:16px; } }
  </style>
</head>
<body>
  <header>
    <h1>UCF-Crimes Realtime Anomaly Detection Dashboard</h1>
    <nav>
      <a href="#overview" data-page-link="overview">Overview</a>
      <a href="#results" data-page-link="results">Results</a>
      <a href="#explainability" data-page-link="explainability">Explainability</a>
      <a href="#cases" data-page-link="cases">Case Details</a>
      <a href="#timeline" data-page-link="timeline">Temporal Evidence</a>
      <a href="#detection" data-page-link="detection">Detection</a>
      <a href="#demo" data-page-link="demo">Demo</a>
      <a href="#errors" data-page-link="errors">Errors</a>
      <a href="#export" data-page-link="export">Thesis Export</a>
      <a href="#deployment" data-page-link="deployment">Deployment</a>
    </nav>
  </header>
  <main>
    <div id="page-overview" class="page">
    <section id="overview">
      <h2>Final Model Operating Point</h2>
      <div class="grid grid4">
        <div class="card metric"><span>F2 Score</span><strong>{{ "%.4f"|format(data.final.f2) }}</strong><span>Recall-weighted objective</span></div>
        <div class="card metric"><span>Precision</span><strong>{{ "%.4f"|format(data.final.precision) }}</strong><span>False alarms controlled</span></div>
        <div class="card metric"><span>Recall</span><strong>{{ "%.4f"|format(data.final.recall) }}</strong><span>Anomaly coverage</span></div>
        <div class="card metric"><span>FP / FN</span><strong>{{ data.final.fp }} / {{ data.final.fn }}</strong><span>Test split errors</span></div>
      </div>
    </section>

    <section id="pipeline">
      <h2>Realtime Analysis Pipeline</h2>
      <div class="pipeline">
        <div class="card step"><strong>1. Video Source</strong><p class="muted">Uploaded video, local file, camera index, or stream URL.</p></div>
        <div class="card step"><strong>2. ROI + Scene Fallback</strong><p class="muted">YOLO person ROI first; fallback to reused ROI or full frame.</p></div>
        <div class="card step"><strong>3. MobileNetV3 Features</strong><p class="muted">Frame-level visual representation for temporal modeling.</p></div>
        <div class="card step"><strong>4. LSTM Scoring</strong><p class="muted">Window scores, video score, persistence and short-video signals.</p></div>
        <div class="card step"><strong>5. RF Calibration</strong><p class="muted">Final anomaly score and decision threshold 0.305.</p></div>
      </div>
    </section>

    <section>
      <h2>Experiment Progression</h2>
      <table>
        <thead><tr><th>Branch</th><th>F2</th><th>Precision</th><th>Recall</th><th>FP</th><th>FN</th></tr></thead>
        <tbody>
          {% for row in data.metrics %}
          <tr><td>{{ row.label }}</td><td>{{ "%.4f"|format(row.f2) }}</td><td>{{ "%.4f"|format(row.precision) }}</td><td>{{ "%.4f"|format(row.recall) }}</td><td>{{ row.fp }}</td><td>{{ row.fn }}</td></tr>
          {% endfor %}
        </tbody>
      </table>
    </section>
    </div>

    <div id="page-results" class="page">
    <section id="results">
      <h2>Result Visualizations</h2>
      <p class="muted">These figures summarize the final model's quantitative test performance and training behavior.</p>
      <div class="figure-grid">
        {% for fig in data.result_figures %}
        <article class="figure-card">
          <a href="/files/{{ fig.path }}" target="_blank"><img src="/files/{{ fig.path }}" alt="{{ fig.title }}"></a>
          <div class="figure-body">
            <h3>{{ fig.title }}</h3>
            <p>{{ fig.note }}</p>
            <a href="/files/{{ fig.path }}" target="_blank">Open full image</a>
          </div>
        </article>
        {% endfor %}
      </div>
    </section>
    </div>

    <div id="page-explainability" class="page">
    <section id="explainability">
      <h2>Model Explainability</h2>
      <p class="muted">The key thesis-ready visual explanations are grouped on this page: calibrated feature importance, true-positive case evidence, decision margin, and representative mistakes.</p>
      <div class="figure-grid">
        {% for fig in data.explainability_figures %}
        <article class="figure-card">
          <a href="/files/{{ fig.path }}" target="_blank"><img src="/files/{{ fig.path }}" alt="{{ fig.title }}"></a>
          <div class="figure-body">
            <h3>{{ fig.title }}</h3>
            <p>{{ fig.note }}</p>
            <a href="/files/{{ fig.path }}" target="_blank">Open full image</a>
          </div>
        </article>
        {% endfor %}
      </div>
    </section>
    </div>

    <div id="page-cases" class="page">
    <section id="cases">
      <h2>Single-Video Decision Details</h2>
      <p class="muted">Representative TP, FP and FN videos are listed with the exact decision signals used by the final calibrated model.</p>
      <table>
        <thead><tr><th>Video</th><th>Class</th><th>Outcome</th><th>Video Score</th><th>Calibrated</th><th>Threshold</th><th>Confidence</th><th>Max Consecutive</th><th>Windows</th></tr></thead>
        <tbody>
          {% for r in data.case_detail_rows %}
          <tr>
            <td>{{ r.video_name }}</td>
            <td>{{ r.anomaly_type }}</td>
            <td>{{ r.calibrated_error_type }}</td>
            <td>{{ "%.4f"|format(r.video_score) }}</td>
            <td>{{ "%.4f"|format(r.calibrated_score) }}</td>
            <td>{{ "%.4f"|format(r.calibrated_threshold) }}</td>
            <td>{{ "%.4f"|format(r.confidence) }}</td>
            <td>{{ r.max_consecutive_anomaly }}</td>
            <td>{{ r.num_windows }}</td>
          </tr>
          {% endfor %}
        </tbody>
      </table>
    </section>
    </div>

    <div id="page-timeline" class="page">
    <section id="timeline">
      <h2>Window-Level Temporal Evidence</h2>
      <p class="muted">This page uses the saved Round 12 test window scores to show how anomaly responses evolve over time for representative videos.</p>
      <div class="figure-grid">
        {% set fig = data.explainability_figures[-1] %}
        <article class="figure-card">
          <a href="/files/{{ fig.path }}" target="_blank"><img src="/files/{{ fig.path }}" alt="{{ fig.title }}"></a>
          <div class="figure-body">
            <h3>{{ fig.title }}</h3>
            <p>{{ fig.note }}</p>
            <a href="/files/{{ fig.path }}" target="_blank">Open full image</a>
          </div>
        </article>
      </div>
    </section>
    </div>

    <div id="page-detection" class="page">
    <section id="upload">
      <h2>Upload Video Detection</h2>
      <div class="grid grid2">
        <div class="card">
          <form method="post" action="/upload" enctype="multipart/form-data">
            <p class="muted">Upload a video file. The server will run feature extraction, LSTM scoring, RandomForest calibration, and generate an annotated AVI result. This can take time on long videos.</p>
            <input type="file" name="video" accept=".mp4,.avi,.mov,.mkv" required>
            <br><br>
            <button type="submit">Run Detection</button>
          </form>
        </div>
        <div class="card {% if upload_result and upload_result.final_pred_name == 'ANOMALY' %}danger{% elif upload_result %}result{% endif %}">
          <h3>Latest Upload Result</h3>
          {% if upload_result %}
            <p><strong>Prediction:</strong> {{ upload_result.final_pred_name }}</p>
            <p><strong>Final score:</strong> {{ "%.4f"|format(upload_result.calibrated_score) }} / threshold {{ "%.3f"|format(upload_result.calibrated_threshold) }}</p>
            <p><strong>Video score:</strong> {{ "%.4f"|format(upload_result.video_score) }} | <strong>Windows:</strong> {{ upload_result.num_windows }}</p>
            <p><a href="/files/{{ upload_result.annotated_video }}" target="_blank">Open annotated video</a></p>
          {% else %}
            <p class="muted">No upload has been processed in this server session.</p>
          {% endif %}
        </div>
      </div>
    </section>

    <section id="monitor">
      <h2>Realtime Monitoring Module</h2>
      <div class="grid grid2">
        <div class="card">
          <p class="muted">Browser camera preview is available for presentation. Model-connected live monitoring should be run from the same machine that owns the camera or stream URL.</p>
          <video id="cameraPreview" autoplay muted playsinline></video>
          <br><br>
          <button onclick="startPreview()">Start Browser Preview</button>
        </div>
        <div class="card">
          <p class="muted">For a practical near-realtime check, record or upload a short clip and run the upload detector. The same final model package is used for both uploaded files and live stream integration.</p>
          <div class="code">python -m src.final_dashboard_app
# Open http://127.0.0.1:5050
# Use Upload Video Detection for model-connected analysis.</div>
        </div>
      </div>
    </section>
    </div>

    <div id="page-demo" class="page">
    <section id="gallery">
      <h2>Annotated Demo Playback</h2>
      <p class="muted">These previews play the annotated detection frames directly in the browser, so they do not depend on local MP4 codec support. The original generated video file is still available for download.</p>
      <div class="gallery">
        {% for item in data.frame_groups %}
        <div class="frame-player" data-frames='{{ item.frames|tojson }}' data-title="{{ item.name }}" data-video="{{ item.video }}">
          <a class="current-link" href="/files/{{ item.frames[0] }}" target="_blank"><img class="current-frame" src="/files/{{ item.frames[0] }}" alt="{{ item.name }} annotated preview"></a>
          <div class="player-controls">
            <button type="button" onclick="openFrameModal(this)">Play</button>
            <a class="current-open" href="/files/{{ item.frames[0] }}" target="_blank">Open frame</a>
            {% if item.video %}<a href="/files/{{ item.video }}" download>Download video</a>{% endif %}
          </div>
          <div class="caption">{{ item.name }}</div>
        </div>
        {% endfor %}
      </div>
    </section>

    <section>
      <h2>Annotated Key Frames</h2>
      <div class="gallery">
        {% for path in data.frames[:24] %}
        <div>
          <a href="/files/{{ path }}" target="_blank"><img src="/files/{{ path }}"></a>
          <div class="caption">{{ path }}</div>
          <div class="caption"><a href="/files/{{ path }}" target="_blank">Open image</a> · <a href="/files/{{ path }}" download>Download</a></div>
        </div>
        {% endfor %}
      </div>
    </section>
    </div>

    <div id="page-errors" class="page">
    <section id="errors" class="grid grid2">
      <div>
        <h2>Remaining False Negatives</h2>
        <table><thead><tr><th>Video</th><th>Class</th><th>Source</th><th>Calibrated</th></tr></thead>
        <tbody>{% for r in data.fn_rows %}<tr><td>{{ r.video_name }}</td><td>{{ r.anomaly_type }}</td><td>{{ r.feature_source }}</td><td>{{ "%.4f"|format(r.calibrated_score) }}</td></tr>{% endfor %}</tbody></table>
      </div>
      <div>
        <h2>High-Risk False Positives</h2>
        <table><thead><tr><th>Video</th><th>Source</th><th>Calibrated</th><th>Windows</th></tr></thead>
        <tbody>{% for r in data.fp_rows %}<tr><td>{{ r.video_name }}</td><td>{{ r.feature_source }}</td><td>{{ "%.4f"|format(r.calibrated_score) }}</td><td>{{ r.num_windows }}</td></tr>{% endfor %}</tbody></table>
      </div>
    </section>
    </div>

    <div id="page-export" class="page">
    <section id="export">
      <h2>Thesis Figure Export</h2>
      <p class="muted">All thesis-ready figures are collected here with direct links and draft dissertation captions.</p>
      <table>
        <thead><tr><th>Figure</th><th>Path</th><th>Caption</th></tr></thead>
        <tbody>
          {% for fig in data.thesis_assets %}
          <tr>
            <td>{{ fig.title }}</td>
            <td><a href="/files/{{ fig.path }}" target="_blank">{{ fig.path }}</a></td>
            <td>{{ fig.note }}</td>
          </tr>
          {% endfor %}
        </tbody>
      </table>
    </section>
    </div>

    <div id="page-deployment" class="page">
    <section>
      <h2>Deployment Artifacts</h2>
      <div class="code">outputs/final_realtime_model/artifacts/best_lstm.pt
outputs/final_realtime_model/artifacts/quality_calibrator_random_forest.pkl
outputs/final_realtime_model/final_model_manifest.json
src/final_dashboard_app.py
src/final_realtime_decision.py</div>
    </section>
    </div>
  </main>
  <div id="frameModal" class="modal-backdrop" onclick="closeFrameModal(event)">
    <div class="modal-panel" onclick="event.stopPropagation()">
      <div class="modal-header">
        <strong id="modalTitle">Annotated playback</strong>
        <button type="button" onclick="closeFrameModal()">Close</button>
      </div>
      <img id="modalFrame" src="" alt="Expanded annotated playback">
      <div class="modal-controls">
        <button type="button" onclick="stepModal(-1)">Previous</button>
        <button id="modalPlayButton" type="button" onclick="toggleModalPlayback()">Pause</button>
        <button type="button" onclick="stepModal(1)">Next</button>
        <span id="modalCounter">0 / 0</span>
        <a id="modalOpenFrame" href="#" target="_blank">Open frame</a>
        <a id="modalDownloadVideo" href="#" download>Download video</a>
      </div>
    </div>
  </div>
  <script>
    const modalState = { frames: [], index: 0, timer: null, base: '/files/' };

    function showPage(page) {
      const selected = page || 'overview';
      document.querySelectorAll('.page').forEach((node) => node.classList.remove('active'));
      const target = document.getElementById(`page-${selected}`) || document.getElementById('page-overview');
      target.classList.add('active');
      document.querySelectorAll('[data-page-link]').forEach((link) => {
        link.classList.toggle('active', link.dataset.pageLink === selected);
      });
    }

    window.addEventListener('hashchange', () => showPage(location.hash.replace('#', '')));
    showPage(location.hash.replace('#', '') || 'overview');

    function updateModalFrame() {
      const frame = modalState.frames[modalState.index];
      const src = modalState.base + frame;
      document.getElementById('modalFrame').src = src;
      document.getElementById('modalOpenFrame').href = src;
      document.getElementById('modalCounter').textContent = `${modalState.index + 1} / ${modalState.frames.length}`;
    }

    function startModalPlayback() {
      stopModalPlayback();
      modalState.timer = setInterval(() => stepModal(1), 700);
      document.getElementById('modalPlayButton').textContent = 'Pause';
    }

    function stopModalPlayback() {
      if (modalState.timer) clearInterval(modalState.timer);
      modalState.timer = null;
      document.getElementById('modalPlayButton').textContent = 'Play';
    }

    function openFrameModal(button) {
      const player = button.closest('.frame-player');
      modalState.frames = JSON.parse(player.dataset.frames || '[]');
      modalState.index = 0;
      if (!modalState.frames.length) return;
      document.getElementById('modalTitle').textContent = player.dataset.title || 'Annotated playback';
      const video = player.dataset.video || '';
      const download = document.getElementById('modalDownloadVideo');
      download.style.display = video ? 'inline' : 'none';
      download.href = video ? modalState.base + video : '#';
      document.getElementById('frameModal').classList.add('active');
      updateModalFrame();
      startModalPlayback();
    }

    function closeFrameModal(event) {
      if (event && event.target.id !== 'frameModal') return;
      stopModalPlayback();
      document.getElementById('frameModal').classList.remove('active');
    }

    function stepModal(delta) {
      if (!modalState.frames.length) return;
      modalState.index = (modalState.index + delta + modalState.frames.length) % modalState.frames.length;
      updateModalFrame();
    }

    function toggleModalPlayback() {
      if (modalState.timer) stopModalPlayback();
      else startModalPlayback();
    }

    async function startPreview() {
      const video = document.getElementById('cameraPreview');
      const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      video.srcObject = stream;
    }
    document.addEventListener('keydown', (event) => {
      if (!document.getElementById('frameModal').classList.contains('active')) return;
      if (event.key === 'Escape') closeFrameModal();
      if (event.key === 'ArrowLeft') stepModal(-1);
      if (event.key === 'ArrowRight') stepModal(1);
      if (event.key === ' ') {
        event.preventDefault();
        toggleModalPlayback();
      }
    });
  </script>
</body>
</html>
"""


@app.route("/")
def index() -> str:
    return render_template_string(HTML, data=dashboard_data(), upload_result=None)


@app.route("/files/<path:filename>")
def files(filename: str):
    return send_from_directory(PROJECT_ROOT, filename)


@app.route("/upload", methods=["POST"])
def upload():
    video = request.files.get("video")
    if not video or not video.filename:
        return redirect(url_for("index"))
    safe_name = Path(video.filename).name
    job_id = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    job_dir = ensure_dir(UPLOAD_RESULT_DIR / job_id)
    video_path = UPLOAD_DIR / f"{job_id}_{safe_name}"
    video.save(video_path)
    result = score_video(video_path, job_dir)
    return render_template_string(HTML, data=dashboard_data(), upload_result=result)


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "model": "round_012_hn_w3_rf_fp38"})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, debug=False)
