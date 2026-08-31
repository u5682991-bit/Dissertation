"""
异常检测判定逻辑：支持双阈值迟滞、分开的进入/退出持续性约束
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import NamedTuple


class WindowAnomalyMask(NamedTuple):
    """窗口级异常掩码"""
    is_anomaly: np.ndarray  # 布尔数组，每个窗口是否异常
    max_consecutive: int  # 最大连续异常窗口数


class VideoDecision(NamedTuple):
    """视频级决策结果"""
    pred_label: int  # 0: 正常，1: 异常
    video_score: float  # 视频级分数（用于可视化或记录）
    confidence: float  # 可信度（0-1），基于持续性窗口数
    details: dict  # 其他细节，用于调试


@dataclass
class DecisionConfig:
    """判定配置"""
    # 窗口级：进入异常的阈值（较高，防尖峰）
    window_threshold_enter: float = 0.70
    # 窗口级：退出异常的阈值（较低，防频繁切换）
    window_threshold_exit: float = 0.55
    
    # 进入异常所需连续窗口数
    min_consecutive_enter: int = 2
    # 退出异常所需连续正常窗口数
    min_consecutive_exit: int = 2
    
    # 视频级阈值（用于视频分数判定，可选）
    video_threshold: float = 0.60
    
    # 融合权重（Top-K, Mean, Max）
    w_topk: float = 0.6
    w_mean: float = 0.3
    w_max: float = 0.1

    # Optional short-video rescue rule. Disabled when max_windows <= 0.
    short_video_max_windows: int = 0
    short_video_threshold: float = 0.0
    short_video_min_consecutive: int = 1


def compute_window_anomaly_with_hysteresis(
    window_scores: np.ndarray,
    config: DecisionConfig,
) -> WindowAnomalyMask:
    """
    使用双阈值迟滞计算窗口异常掩码
    
    原理：
    - 进入异常：分数 >= window_threshold_enter
    - 退出异常：分数 < window_threshold_exit
    - 这样在两个阈值之间的分数不会导致频繁切换
    
    参数：
        window_scores: 窗口级分数数组 (num_windows,)
        config: 判定配置
    
    返回：
        WindowAnomalyMask（是否异常 + 最大连续数）
    """
    if len(window_scores) == 0:
        return WindowAnomalyMask(
            is_anomaly=np.array([], dtype=bool),
            max_consecutive=0
        )
    
    is_anomaly = np.zeros(len(window_scores), dtype=bool)
    state = False  # 当前是否在异常状态
    
    for i, score in enumerate(window_scores):
        if state:
            # 已经在异常状态，需要分数 < exit 阈值才退出
            if score < config.window_threshold_exit:
                state = False
                is_anomaly[i] = False
            else:
                is_anomaly[i] = True
        else:
            # 未在异常状态，需要分数 >= enter 阈值才进入
            if score >= config.window_threshold_enter:
                state = True
                is_anomaly[i] = True
            else:
                is_anomaly[i] = False
    
    # 计算最大连续异常窗口数
    max_consecutive = 0
    curr_consecutive = 0
    for anomaly in is_anomaly:
        if anomaly:
            curr_consecutive += 1
            max_consecutive = max(max_consecutive, curr_consecutive)
        else:
            curr_consecutive = 0
    
    return WindowAnomalyMask(
        is_anomaly=is_anomaly,
        max_consecutive=max_consecutive
    )


def check_persistent_anomaly(
    is_anomaly: np.ndarray,
    min_consecutive_enter: int,
    min_consecutive_exit: int,
) -> int:
    """
    检查是否存在持续异常段
    
    参数：
        is_anomaly: 窗口异常掩码
        min_consecutive_enter: 进入异常所需连续窗口数
        min_consecutive_exit: 保持异常状态所需最少连续数
    
    返回：
        最长持续异常的连续窗口数；0 表示无持续异常
    """
    if len(is_anomaly) == 0:
        return 0
    
    max_persistent = 0
    curr_consecutive = 0
    
    for anomaly in is_anomaly:
        if anomaly:
            curr_consecutive += 1
        else:
            # 如果当前段长度 >= min_consecutive_enter，记录为有效异常段
            if curr_consecutive >= min_consecutive_enter:
                max_persistent = max(max_persistent, curr_consecutive)
            curr_consecutive = 0
    
    # 处理末尾可能的异常段
    if curr_consecutive >= min_consecutive_enter:
        max_persistent = max(max_persistent, curr_consecutive)
    
    return max_persistent


def decide_video_anomaly(
    window_scores: np.ndarray,
    video_score: float,
    config: DecisionConfig,
) -> VideoDecision:
    """
    决定视频是否为异常
    
    流程：
    1. 计算窗口异常掩码（双阈值迟滞）
    2. 检查是否存在持续异常段
    3. 可选：检查视频级分数
    
    参数：
        window_scores: 窗口级分数数组
        video_score: 视频级分数（已聚合）
        config: 判定配置
    
    返回：
        VideoDecision（预测标签 + 置信度 + 细节）
    """
    # 第一步：双阈值迟滞
    mask = compute_window_anomaly_with_hysteresis(window_scores, config)
    
    num_windows = len(window_scores)
    effective_min_consecutive_enter = min(
        max(1, int(config.min_consecutive_enter)),
        max(1, int(num_windows)),
    )
    effective_min_consecutive_exit = min(
        max(1, int(config.min_consecutive_exit)),
        max(1, int(num_windows)),
    )

    # 第二步：检查持续异常
    max_persistent = check_persistent_anomaly(
        mask.is_anomaly,
        effective_min_consecutive_enter,
        effective_min_consecutive_exit,
    )
    
    # 第三步：判定
    is_persistent_anomaly = max_persistent >= effective_min_consecutive_enter
    
    # 可选：结合视频级分数进一步确认
    is_video_score_high = video_score >= config.video_threshold
    
    # 最终决策：既要持续异常的窗口段，也可以参考视频分数
    base_pred = bool(is_persistent_anomaly and is_video_score_high)

    short_video_rescue = False
    if int(config.short_video_max_windows) > 0:
        short_video_rescue = bool(
            (not base_pred)
            and num_windows <= int(config.short_video_max_windows)
            and video_score >= float(config.short_video_threshold)
            and max_persistent >= max(1, int(config.short_video_min_consecutive))
        )

    pred_label = int(base_pred or short_video_rescue)
    
    # 置信度：基于最大连续异常窗口比例
    confidence = 0.0
    if len(window_scores) > 0:
        confidence = float(max_persistent) / float(len(window_scores))
    
    details = {
        'num_windows': num_windows,
        'max_consecutive_anomaly': max_persistent,
        'is_persistent_anomaly': bool(is_persistent_anomaly),
        'is_video_score_high': bool(is_video_score_high),
        'base_pred_label': int(base_pred),
        'short_video_rescue': bool(short_video_rescue),
        'short_video_max_windows': int(config.short_video_max_windows),
        'short_video_threshold': float(config.short_video_threshold),
        'short_video_min_consecutive': int(config.short_video_min_consecutive),
        'window_threshold_enter': config.window_threshold_enter,
        'window_threshold_exit': config.window_threshold_exit,
        'min_consecutive_enter': config.min_consecutive_enter,
        'min_consecutive_exit': config.min_consecutive_exit,
        'effective_min_consecutive_enter': effective_min_consecutive_enter,
        'effective_min_consecutive_exit': effective_min_consecutive_exit,
        'video_threshold': config.video_threshold,
        'video_score': video_score,
    }
    
    return VideoDecision(
        pred_label=pred_label,
        video_score=video_score,
        confidence=confidence,
        details=details,
    )


# ============================================================================
# 融合池化函数（从 predict.py 迁移，保持兼容）
# ============================================================================

def topk_pooling(scores: np.ndarray, k_percent: float = 0.1) -> float:
    """Top-K 池化"""
    if len(scores) == 0:
        return 0.5
    k = max(1, int(len(scores) * k_percent))
    top_scores = np.partition(scores, -k)[-k:]
    return float(np.mean(top_scores))


def fused_pooling(
    scores: np.ndarray,
    k_percent: float,
    w_topk: float = 0.6,
    w_mean: float = 0.3,
    w_max: float = 0.1,
) -> float:
    """融合池化（Top-K + Mean + Max）"""
    if len(scores) == 0:
        return 0.5
    
    weight_sum = float(w_topk + w_mean + w_max)
    if weight_sum <= 0:
        w_topk, w_mean, w_max = 0.6, 0.3, 0.1
        weight_sum = 1.0
    
    w_topk /= weight_sum
    w_mean /= weight_sum
    w_max /= weight_sum
    
    return float(
        w_topk * topk_pooling(scores, k_percent)
        + w_mean * float(np.mean(scores))
        + w_max * float(np.max(scores))
    )
