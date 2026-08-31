"""
贝叶斯超参数优化脚本 - 使用Optuna优化Transformer推理参数
优化目标：融合权重、阈值、平滑窗口等推理参数
"""

import argparse
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import optuna
import pandas as pd
import torch
import yaml
from optuna.samplers import TPESampler
from sklearn.metrics import f1_score

from src.modeling import TransformerAnomalyNet
from src.utils import ensure_dir, load_config


# ============ 工具函数 ============

def smooth_1d(values: np.ndarray, window: int = 5) -> np.ndarray:
    """1D平滑（卷积）"""
    if len(values) == 0:
        return values
    kernel = np.ones(window) / window
    # 边界填充
    padded = np.pad(values, (window // 2, window // 2), mode="edge")
    smoothed = np.convolve(padded, kernel, mode="valid")
    return smoothed[: len(values)]


def topk_pooling(scores: np.ndarray, k_percent: float = 0.1) -> float:
    """Top-K 池化"""
    if len(scores) == 0:
        return 0.0
    k = max(1, int(len(scores) * k_percent))
    topk_scores = np.partition(scores, -k)[-k:]
    return float(np.mean(topk_scores))


def fused_pooling(topk_score: float, mean_score: float, max_score: float, 
                   w_topk: float, w_mean: float, w_max: float) -> float:
    """融合池化"""
    return w_topk * topk_score + w_mean * mean_score + w_max * max_score


def apply_hysteresis_logic(scores: np.ndarray, threshold_enter: float, threshold_exit: float) -> np.ndarray:
    """双阈值迟滞逻辑"""
    binary = np.zeros(len(scores), dtype=int)
    state = 0  # 0: 正常, 1: 异常
    
    for i, score in enumerate(scores):
        if state == 0:
            if score >= threshold_enter:
                state = 1
                binary[i] = 1
        else:
            if score < threshold_exit:
                state = 0
                binary[i] = 0
            else:
                binary[i] = 1
    
    return binary


def check_continuity(binary_signal: np.ndarray, min_consecutive_enter: int, min_consecutive_exit: int) -> list:
    """检查连续性，返回异常段的帧索引列表"""
    segments = []
    
    if len(binary_signal) == 0:
        return segments
    
    current_segment = []
    
    for i, val in enumerate(binary_signal):
        if val == 1:
            current_segment.append(i)
        else:
            if len(current_segment) >= min_consecutive_enter:
                segments.append(np.array(current_segment))
            current_segment = []
    
    # 末尾段
    if len(current_segment) >= min_consecutive_enter:
        segments.append(np.array(current_segment))
    
    return segments


def load_test_data(output_dir: Path, split: str = "test") -> tuple:
    """加载测试集视频特征"""
    index_path = output_dir / "indices" / "feature_index.csv"
    if not index_path.exists():
        raise FileNotFoundError(f"特征索引文件不存在: {index_path}")
    
    df = pd.read_csv(index_path)
    df = df[df["split"] == split].reset_index(drop=True)
    
    # 加载标签
    labels = {}
    for _, row in df.iterrows():
        video_path = row["video_path"]
        # 从路径中提取视频名称
        video_name = Path(video_path).stem
        # 检查是否为异常视频
        label = row.get("label", (0 if "Normal" in video_name else 1))
        labels[video_name] = label
    
    return df, labels


def predict_with_params(
    model: torch.nn.Module,
    output_dir: Path,
    df: pd.DataFrame,
    labels: Dict[str, int],
    device: torch.device,
    w_topk: float,
    w_mean: float,
    w_max: float,
    window_threshold_enter: float,
    window_threshold_exit: float,
    video_threshold: float,
    min_consecutive_enter: int,
    min_consecutive_exit: int,
    topk_percent: float,
    smoothing_window: int,
) -> tuple:
    """
    用给定参数进行预测
    返回 (predictions, labels)
    """
    predictions = []
    true_labels = []
    
    model.eval()
    
    with torch.no_grad():
        for _, row in df.iterrows():
            video_path = row["video_path"]
            video_name = Path(video_path).stem
            feature_path = output_dir / row["feature_path"]
            
            if not feature_path.exists():
                continue
            
            true_label = labels.get(video_name, -1)
            if true_label == -1:
                continue
            
            # 加载特征
            data = np.load(feature_path)
            features = torch.from_numpy(data).float().to(device)  # (T, 512)
            
            # 模型推理 - 逐帧
            frame_scores = []
            T = features.shape[0]
            max_len = 512
            
            if T > max_len:
                features = features[:max_len]
                T = max_len
            
            # 对每一帧进行推理
            for t in range(1, T + 1):
                x = features[:t].unsqueeze(0)  # (1, t, 512)
                logit = model(x)  # (1, 1)
                score = torch.sigmoid(logit).item()
                frame_scores.append(score)
            
            frame_scores = np.array(frame_scores)
            
            # 平滑
            smoothed_scores = smooth_1d(frame_scores, window=smoothing_window)
            
            # 应用双阈值迟滞
            binary_signal = apply_hysteresis_logic(
                smoothed_scores,
                threshold_enter=window_threshold_enter,
                threshold_exit=window_threshold_exit,
            )
            
            # 检查连续性
            anomaly_segments = check_continuity(
                binary_signal,
                min_consecutive_enter=min_consecutive_enter,
                min_consecutive_exit=min_consecutive_exit,
            )
            
            # 融合池化
            if len(anomaly_segments) > 0:
                # 有异常段，计算融合分数
                anomaly_frames = np.concatenate(anomaly_segments)
                scores_in_anomaly = frame_scores[anomaly_frames]
                
                topk_score = topk_pooling(scores_in_anomaly, k_percent=topk_percent)
                mean_score = np.mean(scores_in_anomaly)
                max_score = np.max(scores_in_anomaly)
                
                video_score = fused_pooling(
                    topk_score=topk_score,
                    mean_score=mean_score,
                    max_score=max_score,
                    w_topk=w_topk,
                    w_mean=w_mean,
                    w_max=w_max,
                )
            else:
                # 无异常段
                video_score = 0.0
            
            # 做出最终决策
            pred_label = 1 if video_score >= video_threshold else 0
            
            predictions.append(pred_label)
            true_labels.append(true_label)
    
    return np.array(predictions), np.array(true_labels)


def objective(trial: optuna.Trial, model: torch.nn.Module, output_dir: Path, df: pd.DataFrame, 
              labels: Dict[str, int], device: torch.device) -> float:
    """贝叶斯优化的目标函数 - 返回F1分数"""
    
    # 定义搜索空间
    w_topk = trial.suggest_float("w_topk", 0.3, 0.7, step=0.05)
    w_mean = trial.suggest_float("w_mean", 0.2, 0.5, step=0.05)
    w_max = 1.0 - w_topk - w_mean  # 权重和为1
    
    # 确保权重合法
    if w_max < 0 or w_max > 1:
        raise optuna.TrialPruned()
    
    window_threshold_enter = trial.suggest_float("window_threshold_enter", 0.55, 0.75, step=0.05)
    window_threshold_exit = trial.suggest_float("window_threshold_exit", 0.35, 0.55, step=0.05)
    video_threshold = trial.suggest_float("video_threshold", 0.55, 0.75, step=0.05)
    
    min_consecutive_enter = trial.suggest_int("min_consecutive_enter", 1, 3)
    min_consecutive_exit = trial.suggest_int("min_consecutive_exit", 1, 2)
    topk_percent = trial.suggest_float("topk_percent", 0.05, 0.25, step=0.05)
    smoothing_window = trial.suggest_int("smoothing_window", 3, 11, step=2)
    
    print(f"\n[Trial {trial.number}] 尝试参数:")
    print(f"  融合权重: TopK={w_topk:.2f}, Mean={w_mean:.2f}, Max={w_max:.2f}")
    print(f"  双阈值: enter={window_threshold_enter:.2f}, exit={window_threshold_exit:.2f}")
    print(f"  视频阈值: {video_threshold:.2f}")
    print(f"  连续性: enter={min_consecutive_enter}, exit={min_consecutive_exit}")
    print(f"  其他: topk_percent={topk_percent:.2f}, smoothing_window={smoothing_window}")
    sys.stdout.flush()
    
    try:
        predictions, true_labels = predict_with_params(
            model=model,
            output_dir=output_dir,
            df=df,
            labels=labels,
            device=device,
            w_topk=w_topk,
            w_mean=w_mean,
            w_max=w_max,
            window_threshold_enter=window_threshold_enter,
            window_threshold_exit=window_threshold_exit,
            video_threshold=video_threshold,
            min_consecutive_enter=min_consecutive_enter,
            min_consecutive_exit=min_consecutive_exit,
            topk_percent=topk_percent,
            smoothing_window=smoothing_window,
        )
        
        if len(true_labels) == 0:
            return 0.0
        
        # 计算F1分数（优化目标）
        f1 = f1_score(true_labels, predictions, zero_division=0)
        print(f"  → F1={f1:.4f}")
        sys.stdout.flush()
        
        return f1
    
    except Exception as e:
        print(f"  × 错误: {e}")
        sys.stdout.flush()
        raise optuna.TrialPruned()


def main():
    parser = argparse.ArgumentParser(description="贝叶斯优化 Transformer 推理参数")
    parser.add_argument("--config", type=str, default="configs/transformer_config.yaml", help="配置文件路径")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"], help="数据集划分")
    parser.add_argument("--n-trials", type=int, default=100, help="优化试验次数")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="设备")
    args = parser.parse_args()
    
    # 加载配置
    cfg = load_config(args.config)
    output_dir = Path(cfg["paths"]["output_root"])
    device = torch.device(args.device)
    
    print("=" * 70)
    print("[INFO] Transformer 推理参数贝叶斯优化")
    print("=" * 70)
    print(f"配置文件: {args.config}")
    print(f"数据集: {args.split}")
    print(f"优化试验数: {args.n_trials}")
    print(f"设备: {device}")
    print("=" * 70)
    
    # 加载特征
    df, labels = load_test_data(output_dir, split=args.split)
    print(f"加载 {len(df)} 个视频")
    print(f"异常: {sum(1 for l in labels.values() if l == 1)}")
    print(f"正常: {sum(1 for l in labels.values() if l == 0)}")
    print("=" * 70)
    
    # 加载模型
    ckpt_path = output_dir / "transformer" / "checkpoints" / "best_transformer.pt"
    if not ckpt_path.exists():
        print(f"错误: 模型文件不存在 {ckpt_path}")
        return
    
    model = TransformerAnomalyNet(
        input_size=512,
        d_model=cfg["train"]["d_model"],
        nhead=cfg["train"]["nhead"],
        num_layers=cfg["train"]["num_layers"],
        dim_feedforward=cfg["train"]["dim_feedforward"],
        dropout=cfg["train"]["dropout"],
    ).to(device)
    
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    print(f"模型已加载: {ckpt_path}")
    print("=" * 70)
    
    # 创建优化器
    sampler = TPESampler(seed=cfg["seed"])
    study = optuna.create_study(
        sampler=sampler,
        direction="maximize",
        study_name="transformer_inference_params",
    )
    
    # 运行优化
    study.optimize(
        lambda trial: objective(trial, model, output_dir, df, labels, device),
        n_trials=args.n_trials,
    )
    
    # 输出最优参数
    print("\n" + "=" * 70)
    print("[结果] 最优参数")
    print("=" * 70)
    best_trial = study.best_trial
    
    print(f"最佳F1分数: {best_trial.value:.4f}")
    print("\n最优参数:")
    for key, value in best_trial.params.items():
        print(f"  {key}: {value}")
    print("=" * 70)
    
    # 保存最优参数到配置文件
    best_cfg = cfg.copy()
    best_cfg["eval"]["fusion_weights"]["topk"] = best_trial.params["w_topk"]
    best_cfg["eval"]["fusion_weights"]["mean"] = best_trial.params["w_mean"]
    best_cfg["eval"]["fusion_weights"]["max"] = best_trial.params.get("w_max", 1.0 - best_trial.params["w_topk"] - best_trial.params["w_mean"])
    best_cfg["eval"]["window_threshold_enter"] = best_trial.params["window_threshold_enter"]
    best_cfg["eval"]["window_threshold_exit"] = best_trial.params["window_threshold_exit"]
    best_cfg["eval"]["video_threshold"] = best_trial.params["video_threshold"]
    best_cfg["eval"]["min_consecutive_enter"] = best_trial.params["min_consecutive_enter"]
    best_cfg["eval"]["min_consecutive_exit"] = best_trial.params["min_consecutive_exit"]
    best_cfg["eval"]["topk_percent"] = best_trial.params["topk_percent"]
    best_cfg["eval"]["smoothing_window"] = best_trial.params["smoothing_window"]
    
    output_config_path = Path("configs") / f"transformer_optimal_{args.split}.yaml"
    ensure_dir(output_config_path.parent)
    with open(output_config_path, "w") as f:
        yaml.dump(best_cfg, f, default_flow_style=False)
    
    print(f"\n✓ 最优配置已保存: {output_config_path}")
    
    # 保存优化历史
    trials_df = study.trials_dataframe()
    output_dir.mkdir(parents=True, exist_ok=True)
    history_path = output_dir / "transformer" / "predictions" / f"bayesian_optimization_{args.split}.csv"
    ensure_dir(history_path.parent)
    trials_df.to_csv(history_path, index=False)
    print(f"✓ 优化历史已保存: {history_path}")


if __name__ == "__main__":
    main()
