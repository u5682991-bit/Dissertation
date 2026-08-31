from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def read_metric(path: str, name: str) -> dict:
    row = pd.read_csv(PROJECT_ROOT / path).iloc[0]
    return {
        "name": name,
        "f2": float(row.get("f_beta", row.get("f2", 0.0))),
        "precision": float(row["precision"]),
        "recall": float(row["recall"]),
        "fp": int(float(row["fp"])),
        "fn": int(float(row["fn"])),
        "tp": int(float(row["tp"])),
        "tn": int(float(row["tn"])),
    }


def fmt(value: float) -> str:
    return f"{value:.4f}"


def table_rows(rows: list[dict], cols: list[tuple[str, str]]) -> str:
    out = []
    for row in rows:
        cells = []
        for key, kind in cols:
            value = row.get(key, "")
            if kind == "float":
                value = fmt(float(value))
            cells.append(f"<td>{html.escape(str(value))}</td>")
        out.append("<tr>" + "".join(cells) + "</tr>")
    return "\n".join(out)


def asset_link_rows(rows: list[dict]) -> str:
    out = []
    for row in rows:
        path = html.escape(str(row.get("path", "")))
        file = html.escape(str(row.get("file", "")))
        out.append(
            f'<tr><td>{file}</td><td><a href="../../{path}" target="_blank">Open</a> · '
            f'<a href="../../{path}" download>Download</a><br><span class="muted">{path}</span></td></tr>'
        )
    return "\n".join(out)


def frame_player_cards(rows: list[dict]) -> str:
    out = []
    for row in rows:
        frames = row.get("frames", [])
        if not frames:
            continue
        first = html.escape(frames[0])
        name = html.escape(row.get("name", ""))
        frames_json = html.escape(json.dumps(frames))
        video = row.get("video", "")
        video_link = (
            f'<a href="../../{html.escape(video)}" download>Download video</a>'
            if video
            else ""
        )
        out.append(
            f"""
            <div class="frame-player" data-frames="{frames_json}" data-title="{name}" data-video="{html.escape(video)}">
              <a class="current-link" href="../../{first}" target="_blank"><img class="current-frame" src="../../{first}" alt="{name} annotated preview"></a>
              <div class="player-controls">
                <button type="button" onclick="openFrameModal(this)">Play</button>
                <a class="current-open" href="../../{first}" target="_blank">Open frame</a>
                {video_link}
              </div>
              <div class="caption">{name}</div>
            </div>
            """
        )
    return "\n".join(out)


def figure_cards(rows: list[dict], prefix: str = "../../") -> str:
    out = []
    for row in rows:
        path = html.escape(str(row["path"]))
        title = html.escape(str(row["title"]))
        note = html.escape(str(row["note"]))
        out.append(
            f"""
            <article class="figure-card">
              <a href="{prefix}{path}" target="_blank"><img src="{prefix}{path}" alt="{title}"></a>
              <div class="figure-body">
                <h3>{title}</h3>
                <p>{note}</p>
                <a href="{prefix}{path}" target="_blank">Open full image</a>
              </div>
            </article>
            """
        )
    return "\n".join(out)


def grouped_errors(df: pd.DataFrame, error_type: str) -> list[dict]:
    part = df[df["calibrated_error_type"].eq(error_type)].copy()
    grouped = (
        part.groupby(["anomaly_type", "feature_source"], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values(["count", "anomaly_type"], ascending=[False, True])
    )
    return grouped.to_dict("records")


def video_error_rows(df: pd.DataFrame, error_type: str, limit: int = 20) -> list[dict]:
    part = df[df["calibrated_error_type"].eq(error_type)].copy()
    if error_type == "FP":
        part = part.sort_values("calibrated_score", ascending=False)
    else:
        part = part.sort_values("calibrated_score", ascending=False)
    cols = [
        "video_name",
        "anomaly_type",
        "feature_source",
        "video_score",
        "calibrated_score",
        "num_windows",
        "max_consecutive_anomaly",
    ]
    return part[cols].head(limit).to_dict("records")


def metric_cards(final_metric: dict) -> str:
    cards = [
        ("F2", fmt(final_metric["f2"]), "recall-weighted score"),
        ("Precision", fmt(final_metric["precision"]), "normal false alarms controlled"),
        ("Recall", fmt(final_metric["recall"]), "anomaly coverage"),
        ("FP / FN", f"{final_metric['fp']} / {final_metric['fn']}", "test split errors"),
    ]
    return "\n".join(
        f"""
        <article class="metric-card">
          <span>{html.escape(label)}</span>
          <strong>{html.escape(value)}</strong>
          <small>{html.escape(note)}</small>
        </article>
        """
        for label, value, note in cards
    )


def bar_chart(metrics: list[dict]) -> str:
    max_f2 = max(row["f2"] for row in metrics)
    bars = []
    for row in metrics:
        width = max(6.0, row["f2"] / max_f2 * 100.0)
        bars.append(
            f"""
            <div class="bar-row">
              <span class="bar-label">{html.escape(row['name'])}</span>
              <div class="bar-track"><div class="bar-fill" style="width:{width:.1f}%"></div></div>
              <span class="bar-value">{fmt(row['f2'])}</span>
            </div>
            """
        )
    return "\n".join(bars)


def build_dashboard(output_path: str = "outputs/final_realtime_model/dashboard.html") -> None:
    manifest_path = PROJECT_ROOT / "outputs/final_realtime_model/final_model_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    metrics = [
        read_metric("outputs/optimization_rounds/round_007/threshold_calibration_wide/test_fp40.csv", "Round 7 mixed fallback"),
        read_metric("outputs/optimization_rounds/round_009_source_aware/test_fp36.csv", "Round 9 source-aware"),
        read_metric("outputs/optimization_rounds/round_011_quality_calibrator/logistic_test_fp30.csv", "Round 11 quality logistic"),
        read_metric("outputs/optimization_rounds/round_012_hard_negative/quality_calibrator_w3/random_forest_test_fp38.csv", "Final Round 12"),
    ]
    final_metric = metrics[-1]

    final_scores = pd.read_csv(
        PROJECT_ROOT / "outputs/optimization_rounds/round_012_hard_negative/quality_calibrator_w3/random_forest_test_video_scores_fp38.csv"
    )
    error_rows = final_scores[final_scores["calibrated_error_type"].isin(["FP", "FN"])].copy()
    fp_groups = grouped_errors(final_scores, "FP")
    fn_groups = grouped_errors(final_scores, "FN")
    fp_videos = video_error_rows(final_scores, "FP", limit=12)
    fn_videos = video_error_rows(final_scores, "FN", limit=12)
    result_figures = [
        {
            "title": "Confusion Matrix",
            "path": "outputs/thesis_figures/round12_best/01_confusion_matrix_round12_rf_fp38.png",
            "note": "Overall test-set decision counts for the final operating point.",
        },
        {
            "title": "Per-Class Recall",
            "path": "outputs/thesis_figures/round12_best/02_per_class_recall_round12_rf_fp38.png",
            "note": "Class-level anomaly coverage, highlighting classes that still need improvement.",
        },
        {
            "title": "Calibrated Score Distribution",
            "path": "outputs/thesis_figures/round12_best/03_calibrated_score_distribution_round12_rf_fp38.png",
            "note": "Normal and anomaly score separation after RandomForest calibration.",
        },
        {
            "title": "Calibration Trade-Off",
            "path": "outputs/thesis_figures/round12_best/04_calibration_tradeoff_round12_rf.png",
            "note": "Precision, recall and F2 under different validation false-positive budgets.",
        },
        {
            "title": "Training History",
            "path": "outputs/thesis_figures/round12_best/05_training_history_round12_w3.png",
            "note": "Training loss and validation metrics for the weighted LSTM branch.",
        },
        {
            "title": "System Architecture",
            "path": "outputs/thesis_figures/round12_best/11_system_architecture.png",
            "note": "End-to-end final anomaly detection pipeline from video input to calibrated dashboard output.",
        },
        {
            "title": "Dashboard Overview",
            "path": "outputs/thesis_figures/round12_best/12_dashboard_overview_summary.png",
            "note": "Summary of final dashboard pages, core metrics, and presentation features.",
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
    thesis_assets = result_figures + explainability_figures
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

    smoke_path = PROJECT_ROOT / "outputs/final_realtime_model/final_decision_smoke_test.csv"
    smoke_note = "Verified" if smoke_path.exists() else "Not generated"
    demo_root = PROJECT_ROOT / "outputs/final_realtime_model/demo_assets"
    demo_videos = sorted((demo_root / "demo_videos").glob("*.mp4")) if (demo_root / "demo_videos").exists() else []
    demo_frames = sorted((demo_root / "demo_frames").glob("*.jpg")) if (demo_root / "demo_frames").exists() else []
    demo_playback_frames = sorted((demo_root / "demo_playback_frames").glob("*.jpg")) if (demo_root / "demo_playback_frames").exists() else []
    playback_frames = demo_playback_frames if demo_playback_frames else demo_frames
    video_by_prefix = {
        path.stem.replace("_final_demo", ""): str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
        for path in demo_videos
    }
    grouped_frames: dict[str, list[str]] = {}
    for path in playback_frames:
        marker = "_play_" if "_play_" in path.stem else "_frame_"
        prefix = path.stem.split(marker)[0]
        grouped_frames.setdefault(prefix, []).append(str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"))
    frame_groups = [
        {"name": prefix, "frames": grouped_frames[prefix], "video": video_by_prefix.get(prefix, "")}
        for prefix in sorted(grouped_frames)
    ]
    demo_video_rows = [
        {"file": path.name, "path": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")}
        for path in demo_videos[:12]
    ]
    demo_frame_rows = [
        {"file": path.name, "path": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")}
        for path in demo_frames[:12]
    ]

    html_text = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>UCF-Crimes Realtime Anomaly Detection Dashboard</title>
  <style>
    :root {{
      --bg: #f6f7f9;
      --panel: #ffffff;
      --text: #18202a;
      --muted: #667085;
      --line: #d9dee7;
      --red: #c2413b;
      --green: #257a55;
      --blue: #2f65b0;
      --ink: #111827;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: "Segoe UI", Arial, sans-serif;
      color: var(--text);
      background: var(--bg);
      letter-spacing: 0;
    }}
    header {{
      padding: 28px 32px 18px;
      border-bottom: 1px solid var(--line);
      background: #fff;
    }}
    header h1 {{
      margin: 0 0 8px;
      font-size: 28px;
      font-weight: 700;
    }}
    header p {{ margin: 0; color: var(--muted); max-width: 980px; line-height: 1.5; }}
    main {{ padding: 24px 32px 40px; max-width: 1440px; margin: 0 auto; }}
    section {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 20px;
      margin-bottom: 18px;
    }}
    h2 {{ margin: 0 0 14px; font-size: 18px; }}
    .grid {{ display: grid; gap: 14px; }}
    .grid-4 {{ grid-template-columns: repeat(4, minmax(0, 1fr)); }}
    .grid-2 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .metric-card {{
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px;
      background: #fbfcfe;
      min-height: 112px;
    }}
    .metric-card span {{ display: block; color: var(--muted); font-size: 13px; }}
    .metric-card strong {{ display: block; font-size: 30px; margin: 8px 0; color: var(--ink); }}
    .metric-card small {{ color: var(--muted); }}
    .pipeline {{
      display: grid;
      grid-template-columns: repeat(5, minmax(0, 1fr));
      gap: 10px;
    }}
    .step {{
      border: 1px solid var(--line);
      border-left: 4px solid var(--blue);
      border-radius: 8px;
      padding: 12px;
      background: #fbfcfe;
      min-height: 92px;
    }}
    .step strong {{ display: block; margin-bottom: 6px; }}
    .step span {{ color: var(--muted); font-size: 13px; line-height: 1.4; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--line); vertical-align: top; }}
    th {{ color: #344054; background: #f8fafc; font-weight: 650; }}
    .bar-row {{ display: grid; grid-template-columns: 190px 1fr 70px; align-items: center; gap: 12px; margin: 10px 0; }}
    .bar-label {{ font-size: 13px; color: #344054; }}
    .bar-track {{ height: 16px; background: #e7ebf2; border-radius: 4px; overflow: hidden; }}
    .bar-fill {{ height: 100%; background: linear-gradient(90deg, #2f65b0, #257a55); }}
    .bar-value {{ font-variant-numeric: tabular-nums; color: var(--muted); }}
    .code {{
      font-family: Consolas, monospace;
      background: #111827;
      color: #e5e7eb;
      border-radius: 8px;
      padding: 14px;
      overflow-x: auto;
      font-size: 13px;
      line-height: 1.5;
    }}
    .status {{
      display: inline-block;
      border-radius: 999px;
      padding: 4px 9px;
      background: #e8f5ee;
      color: var(--green);
      font-size: 12px;
      font-weight: 650;
    }}
    .warn {{ color: var(--red); font-weight: 650; }}
    .gallery {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }}
    .page-nav {{ display: flex; gap: 8px; flex-wrap: wrap; margin-top: 18px; }}
    .page-nav a {{ color: var(--blue); background: #eef4ff; border: 1px solid #c8d7f2; border-radius: 6px; padding: 8px 11px; text-decoration: none; font-weight: 700; font-size: 13px; }}
    .page-nav a.active {{ background: var(--blue); color: #fff; border-color: var(--blue); }}
    .page {{ display: none; }}
    .page.active {{ display: block; }}
    .figure-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }}
    .figure-card {{ border: 1px solid var(--line); border-radius: 8px; background: #fbfcfe; overflow: hidden; }}
    .figure-card img {{ width: 100%; aspect-ratio: 16 / 9; object-fit: contain; display: block; background: #fff; border-bottom: 1px solid var(--line); }}
    .figure-body {{ padding: 13px; }}
    .figure-body h3 {{ margin: 0 0 8px; font-size: 16px; }}
    .figure-body p {{ margin: 0 0 8px; color: var(--muted); line-height: 1.5; }}
    .figure-body a {{ color: var(--blue); font-size: 13px; font-weight: 700; text-decoration: none; }}
    .caption {{ color: var(--muted); font-size: 12px; margin-top: 6px; overflow-wrap: anywhere; }}
    .frame-player img {{ width: 100%; aspect-ratio: 16 / 9; object-fit: cover; display: block; border-radius: 8px; border: 1px solid var(--line); background: #111827; }}
    .player-controls {{ display: flex; gap: 8px; align-items: center; margin-top: 8px; flex-wrap: wrap; }}
    .player-controls button {{ border: 0; border-radius: 6px; padding: 7px 10px; background: var(--blue); color: #fff; font-weight: 700; cursor: pointer; }}
    .player-controls a {{ color: var(--blue); font-size: 12px; font-weight: 650; text-decoration: none; }}
    .modal-backdrop {{ position: fixed; inset: 0; display: none; align-items: center; justify-content: center; background: rgba(15, 23, 42, .78); z-index: 20; padding: 24px; }}
    .modal-backdrop.active {{ display: flex; }}
    .modal-panel {{ width: min(1120px, 96vw); background: #0f172a; border: 1px solid #334155; border-radius: 8px; box-shadow: 0 24px 80px rgba(0, 0, 0, .45); overflow: hidden; }}
    .modal-header {{ display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 12px 14px; color: #e5e7eb; border-bottom: 1px solid #334155; }}
    .modal-header strong {{ font-size: 15px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
    .modal-header button {{ border: 0; border-radius: 6px; padding: 7px 10px; background: #334155; color: #fff; font-weight: 700; cursor: pointer; }}
    .modal-panel img {{ width: 100%; max-height: 72vh; object-fit: contain; display: block; border: 0; border-radius: 0; background: #000; }}
    .modal-controls {{ display: flex; align-items: center; gap: 10px; padding: 12px 14px; background: #111827; flex-wrap: wrap; }}
    .modal-controls button {{ border: 0; border-radius: 6px; padding: 8px 12px; background: var(--blue); color: #fff; font-weight: 700; cursor: pointer; }}
    .modal-controls a, .modal-controls span {{ color: #dbeafe; font-size: 13px; text-decoration: none; }}
    @media (max-width: 900px) {{
      main, header {{ padding-left: 16px; padding-right: 16px; }}
      .grid-4, .grid-2, .pipeline, .gallery, .figure-grid {{ grid-template-columns: 1fr; }}
      .bar-row {{ grid-template-columns: 1fr; gap: 4px; }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>UCF-Crimes Realtime Anomaly Detection Dashboard</h1>
    <p>Final model version: <strong>{html.escape(manifest["version"])}</strong>. This static page summarizes the model pipeline, final metrics, optimization path, demo assets, and deployment files. For upload detection and realtime monitoring modules, run <strong>start_final_dashboard.bat</strong> and open <strong>http://127.0.0.1:5050</strong>.</p>
    <nav class="page-nav">
      <a href="#overview" data-page-link="overview">Overview</a>
      <a href="#results" data-page-link="results">Results</a>
      <a href="#explainability" data-page-link="explainability">Explainability</a>
      <a href="#cases" data-page-link="cases">Case Details</a>
      <a href="#timeline" data-page-link="timeline">Temporal Evidence</a>
      <a href="#demo" data-page-link="demo">Demo</a>
      <a href="#errors" data-page-link="errors">Errors</a>
      <a href="#export" data-page-link="export">Thesis Export</a>
      <a href="#deployment" data-page-link="deployment">Deployment</a>
    </nav>
  </header>
  <main>
    <div id="page-overview" class="page">
    <section>
      <h2>Final Model Metrics <span class="status">{smoke_note}</span></h2>
      <div class="grid grid-4">
        {metric_cards(final_metric)}
      </div>
    </section>

    <section>
      <h2>Realtime Analysis Pipeline</h2>
      <div class="pipeline">
        <div class="step"><strong>Video / Camera Input</strong><span>Read sampled frames from offline videos or live streams.</span></div>
        <div class="step"><strong>ROI / Scene Fallback</strong><span>Use person ROI first; fall back to scene-level features when reliable ROI is unavailable.</span></div>
        <div class="step"><strong>MobileNetV3 Features</strong><span>Produce 960-dimensional mixed features for temporal modeling.</span></div>
        <div class="step"><strong>LSTM Temporal Score</strong><span>Produce window scores, video score, and persistence features.</span></div>
        <div class="step"><strong>RF Calibrated Decision</strong><span>Final threshold 0.305, output Normal / Anomaly.</span></div>
      </div>
    </section>

    <section class="grid grid-2">
      <div>
        <h2>Optimization Round F2 Comparison</h2>
        {bar_chart(metrics)}
      </div>
      <div>
        <h2>Test-Set Comparison</h2>
        <table>
          <thead><tr><th>分支</th><th>F2</th><th>Precision</th><th>Recall</th><th>FP</th><th>FN</th></tr></thead>
          <tbody>
            {table_rows(metrics, [("name", "str"), ("f2", "float"), ("precision", "float"), ("recall", "float"), ("fp", "str"), ("fn", "str")])}
          </tbody>
        </table>
      </div>
    </section>
    </div>

    <div id="page-results" class="page">
    <section>
      <h2>Result Visualizations</h2>
      <p>These figures summarize the final model's quantitative test performance and training behavior.</p>
      <div class="figure-grid">
        {figure_cards(result_figures)}
      </div>
    </section>
    </div>

    <div id="page-explainability" class="page">
    <section>
      <h2>Model Explainability</h2>
      <p>The most important visual explanations are shown here as a separate thesis-ready page: feature importance, true-positive case evidence, decision margin, and representative mistakes.</p>
      <div class="figure-grid">
        {figure_cards(explainability_figures)}
      </div>
    </section>
    </div>

    <div id="page-cases" class="page">
    <section>
      <h2>Single-Video Decision Details</h2>
      <p>Representative TP, FP and FN videos are listed with the exact decision signals used by the final calibrated model.</p>
      <table>
        <thead><tr><th>Video</th><th>Class</th><th>Outcome</th><th>Video Score</th><th>Calibrated</th><th>Threshold</th><th>Confidence</th><th>Max Consecutive</th><th>Windows</th></tr></thead>
        <tbody>{table_rows(case_detail_rows, [("video_name", "str"), ("anomaly_type", "str"), ("calibrated_error_type", "str"), ("video_score", "float"), ("calibrated_score", "float"), ("calibrated_threshold", "float"), ("confidence", "float"), ("max_consecutive_anomaly", "str"), ("num_windows", "str")])}</tbody>
      </table>
    </section>
    </div>

    <div id="page-timeline" class="page">
    <section>
      <h2>Window-Level Temporal Evidence</h2>
      <p>This page uses the saved Round 12 test window scores to show how anomaly responses evolve over time for representative videos.</p>
      <div class="figure-grid">
        {figure_cards([explainability_figures[-1]])}
      </div>
    </section>
    </div>

    <div id="page-errors" class="page">
    <section class="grid grid-2">
      <div>
        <h2>剩余 FN 分布</h2>
        <table>
          <thead><tr><th>类别</th><th>特征来源</th><th>数量</th></tr></thead>
          <tbody>{table_rows(fn_groups, [("anomaly_type", "str"), ("feature_source", "str"), ("count", "str")])}</tbody>
        </table>
      </div>
      <div>
        <h2>剩余 FP 分布</h2>
        <table>
          <thead><tr><th>类别</th><th>特征来源</th><th>数量</th></tr></thead>
          <tbody>{table_rows(fp_groups, [("anomaly_type", "str"), ("feature_source", "str"), ("count", "str")])}</tbody>
        </table>
      </div>
    </section>

    <section>
      <h2>Remaining False Negative Videos Top 12</h2>
      <table>
        <thead><tr><th>Video</th><th>Class</th><th>Source</th><th>Video Score</th><th>Calibrated Score</th><th>Windows</th><th>Max Consecutive</th></tr></thead>
        <tbody>{table_rows(fn_videos, [("video_name", "str"), ("anomaly_type", "str"), ("feature_source", "str"), ("video_score", "float"), ("calibrated_score", "float"), ("num_windows", "str"), ("max_consecutive_anomaly", "str")])}</tbody>
      </table>
    </section>

    <section>
      <h2>High-Risk False Positive Videos Top 12</h2>
      <table>
        <thead><tr><th>Video</th><th>Class</th><th>Source</th><th>Video Score</th><th>Calibrated Score</th><th>Windows</th><th>Max Consecutive</th></tr></thead>
        <tbody>{table_rows(fp_videos, [("video_name", "str"), ("anomaly_type", "str"), ("feature_source", "str"), ("video_score", "float"), ("calibrated_score", "float"), ("num_windows", "str"), ("max_consecutive_anomaly", "str")])}</tbody>
      </table>
    </section>
    </div>

    <div id="page-export" class="page">
    <section>
      <h2>Thesis Figure Export</h2>
      <p>All thesis-ready figures are collected here with direct links. Use the captions shown on the figure cards as draft dissertation captions.</p>
      <table>
        <thead><tr><th>Figure</th><th>Path</th><th>Caption</th></tr></thead>
        <tbody>{table_rows(thesis_assets, [("title", "str"), ("path", "str"), ("note", "str")])}</tbody>
      </table>
    </section>
    </div>

    <div id="page-demo" class="page">
    <section>
      <h2>Browser-Safe Annotated Playback</h2>
      <p>These previews play annotated detection frames directly in the browser, so the demo remains visible even when local MP4 codecs are unavailable. Original generated video files are still provided as downloads.</p>
      <div class="gallery">
        {frame_player_cards(frame_groups)}
      </div>
    </section>

    <section class="grid grid-2">
      <div>
        <h2>Final Detection Demo Videos</h2>
        <table>
          <thead><tr><th>File</th><th>Path</th></tr></thead>
          <tbody>{asset_link_rows(demo_video_rows)}</tbody>
        </table>
      </div>
      <div>
        <h2>Final Detection Key Frames</h2>
        <table>
          <thead><tr><th>File</th><th>Path</th></tr></thead>
          <tbody>{asset_link_rows(demo_frame_rows)}</tbody>
        </table>
      </div>
    </section>
    </div>

    <div id="page-deployment" class="page">
    <section class="grid grid-2">
      <div>
        <h2>Final Deployment Files</h2>
        <div class="code">outputs/final_realtime_model/artifacts/best_lstm.pt
outputs/final_realtime_model/artifacts/quality_calibrator_random_forest.pkl
outputs/final_realtime_model/final_model_manifest.json
src/final_realtime_decision.py</div>
      </div>
      <div>
        <h2>Final Decision Command</h2>
        <div class="code">python -m src.final_realtime_decision ^
  --input-csv outputs/optimization_rounds/round_012_hard_negative/round_012_audit_w3/round_010_video_audit.csv ^
  --manifest outputs/final_realtime_model/final_model_manifest.json ^
  --output-csv outputs/final_realtime_model/final_decision.csv</div>
      </div>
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
    const modalState = {{ frames: [], index: 0, timer: null, base: '../../' }};

    function showPage(page) {{
      const selected = page || 'overview';
      document.querySelectorAll('.page').forEach((node) => node.classList.remove('active'));
      const target = document.getElementById(`page-${{selected}}`) || document.getElementById('page-overview');
      target.classList.add('active');
      document.querySelectorAll('[data-page-link]').forEach((link) => {{
        link.classList.toggle('active', link.dataset.pageLink === selected);
      }});
    }}

    window.addEventListener('hashchange', () => showPage(location.hash.replace('#', '')));
    showPage(location.hash.replace('#', '') || 'overview');

    function updateModalFrame() {{
      const frame = modalState.frames[modalState.index];
      const src = modalState.base + frame;
      document.getElementById('modalFrame').src = src;
      document.getElementById('modalOpenFrame').href = src;
      document.getElementById('modalCounter').textContent = `${{modalState.index + 1}} / ${{modalState.frames.length}}`;
    }}

    function startModalPlayback() {{
      stopModalPlayback();
      modalState.timer = setInterval(() => stepModal(1), 700);
      document.getElementById('modalPlayButton').textContent = 'Pause';
    }}

    function stopModalPlayback() {{
      if (modalState.timer) clearInterval(modalState.timer);
      modalState.timer = null;
      document.getElementById('modalPlayButton').textContent = 'Play';
    }}

    function openFrameModal(button) {{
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
    }}

    function closeFrameModal(event) {{
      if (event && event.target.id !== 'frameModal') return;
      stopModalPlayback();
      document.getElementById('frameModal').classList.remove('active');
    }}

    function stepModal(delta) {{
      if (!modalState.frames.length) return;
      modalState.index = (modalState.index + delta + modalState.frames.length) % modalState.frames.length;
      updateModalFrame();
    }}

    function toggleModalPlayback() {{
      if (modalState.timer) stopModalPlayback();
      else startModalPlayback();
    }}
    document.addEventListener('keydown', (event) => {{
      if (!document.getElementById('frameModal').classList.contains('active')) return;
      if (event.key === 'Escape') closeFrameModal();
      if (event.key === 'ArrowLeft') stepModal(-1);
      if (event.key === 'ArrowRight') stepModal(1);
      if (event.key === ' ') {{
        event.preventDefault();
        toggleModalPlayback();
      }}
    }});
  </script>
</body>
</html>
"""

    out_path = PROJECT_ROOT / output_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_text, encoding="utf-8")
    print(f"[OK] Dashboard written: {out_path}")


if __name__ == "__main__":
    build_dashboard()
