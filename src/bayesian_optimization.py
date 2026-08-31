"""
贝叶斯超参数优化脚本 - 使用Optuna进行LSTM异常检测模型优化
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import torch
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader

from src.modeling import LSTMAnomalyNet, SequenceFeatureDataset
from src.utils import ensure_dir, load_config, set_seed


def build_loader(df: pd.DataFrame, seq_len: int, batch_size: int, num_workers: int, shuffle: bool) -> DataLoader:
    """构建数据加载器"""
    ds = SequenceFeatureDataset(
        feature_paths=df["feature_path"].tolist(),
        labels=df["label"].tolist(),
        seq_len=seq_len,
    )
    if len(ds) == 0:
        raise RuntimeError("No sequence samples generated. Check feature files.")
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)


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


def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device, threshold: float) -> dict:
    """评估模型性能"""
    model.eval()
    probs = []
    ys = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logit = model(x)
            p = torch.sigmoid(logit)
            probs.extend(p.cpu().numpy().tolist())
            ys.extend(y.cpu().numpy().tolist())

    probs_np = np.array(probs)
    ys_np = np.array(ys)
    pred_np = (probs_np >= threshold).astype(np.int32)

    if len(np.unique(ys_np)) < 2:
        auc = 0.5
    else:
        auc = float(roc_auc_score(ys_np, probs_np))

    f1 = float(f1_score(ys_np, pred_np, zero_division=0))
    precision, recall = 0.0, 0.0
    if pred_np.sum() > 0:
        precision = float((pred_np * ys_np).sum() / pred_np.sum())
    if ys_np.sum() > 0:
        recall = float((pred_np * ys_np).sum() / ys_np.sum())

    return {"auc": auc, "f1": f1, "precision": precision, "recall": recall}


def objective(
    trial: optuna.Trial,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    device: torch.device,
    base_cfg: dict,
    input_size: int,
) -> float:
    """贝叶斯优化的目标函数 - 返回F1分数"""
    
    # 定义搜索空间
    seq_len = trial.suggest_categorical("seq_len", [16, 32, 64])
    batch_size = trial.suggest_categorical("batch_size", [32, 64, 128])
    hidden_size = trial.suggest_categorical("hidden_size", [64, 128, 256])
    num_layers = trial.suggest_categorical("num_layers", [1, 2])
    dropout = trial.suggest_float("dropout", 0.35, 0.65, step=0.05)
    learning_rate = trial.suggest_float("learning_rate", 1e-4, 8e-4, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-4, 3e-3, log=True)
    
    print(f"\n[Trial {trial.number}] 尝试参数:")
    print(f"  seq_len={seq_len}, batch_size={batch_size}, hidden_size={hidden_size}")
    print(f"  num_layers={num_layers}, dropout={dropout:.2f}")
    print(f"  learning_rate={learning_rate:.2e}, weight_decay={weight_decay:.2e}")
    sys.stdout.flush()
    
    try:
        # 构建模型
        model = LSTMAnomalyNet(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
        ).to(device)
        
        # 构建数据加载器
        train_loader = build_loader(train_df, seq_len=seq_len, batch_size=batch_size, num_workers=0, shuffle=True)
        val_loader = build_loader(val_df, seq_len=seq_len, batch_size=batch_size, num_workers=0, shuffle=False)
        
        # 计算类权重
        num_anomaly = (train_df["label"] == 1).sum()
        num_normal = (train_df["label"] == 0).sum()
        pos_weight = num_normal / max(1, num_anomaly)
        
        # 损失函数和优化器
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        
        # 简化训练：只训练5个epoch进行快速评估
        max_epochs = 6
        best_val_f1 = -1.0
        epochs_no_improve = 0
        threshold = float(base_cfg["eval"]["threshold"])
        
        for epoch in range(1, max_epochs + 1):
            model.train()
            running_loss = 0.0
            total = 0
            
            for x, y in train_loader:
                x = x.to(device)
                y = y.to(device)
                
                optimizer.zero_grad()
                logit = model(x)
                loss = criterion(logit, y)
                loss.backward()
                optimizer.step()
                
                bs = x.size(0)
                running_loss += loss.item() * bs
                total += bs
            
            # 验证
            val_metrics = evaluate(model, val_loader, device=device, threshold=threshold)
            val_f1 = val_metrics["f1"]
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
            
            # 中途停止：如果F1太低，提前退出
            if epoch == 1 and val_f1 < 0.1:
                print(f"  [提前退出] Epoch 1 F1={val_f1:.4f} 过低，跳过此组合")
                return 0.0  # 返回很低的分数，Optuna会避免这个区域
        
        print(f"  [完成] 最佳F1={best_val_f1:.4f}")
        sys.stdout.flush()
        return best_val_f1
        
    except Exception as e:
        print(f"  [错误] {e}")
        sys.stdout.flush()
        return 0.0


def main(
    config_path: str,
    n_trials: int = 20,
    feature_index: str | None = None,
    output_dir: str | None = None,
) -> None:
    """主优化流程"""
    
    cfg = load_config(config_path)
    set_seed(int(cfg["seed"]))
    
    paths = cfg["paths"]
    output_root = ensure_dir(paths["output_root"])
    index_path = Path(feature_index) if feature_index else Path(output_root) / "indices" / "feature_index.csv"
    opt_dir = ensure_dir(Path(output_dir) if output_dir else Path(output_root) / "bayesian_optimization")
    
    if not index_path.exists():
        raise FileNotFoundError(f"feature index not found: {index_path}")
    
    # 加载数据
    df = resolve_feature_paths(pd.read_csv(index_path), Path(output_root))
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    input_size = infer_input_size(df)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"[INFO] 贝叶斯超参数优化")
    print(f"{'='*60}")
    print(f"设备: {device}")
    print(f"训练集: {len(train_df)} 视频，验证集: {len(val_df)} 视频")
    print(f"优化目标: 最大化验证F1分数")
    print(f"最大试验数: {n_trials}")
    print(f"{'='*60}\n")
    sys.stdout.flush()
    
    # 创建Optuna研究对象（使用TPE采样器进行贝叶斯优化）
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=int(cfg["seed"])),
    )
    
    # 优化
    study.optimize(
        lambda trial: objective(trial, train_df, val_df, device, cfg, input_size),
        n_trials=n_trials,
        show_progress_bar=True,
    )
    
    # 显示结果
    print(f"\n{'='*60}")
    print(f"[DONE] 优化完成！")
    print(f"{'='*60}")
    
    best_trial = study.best_trial
    print(f"\n最佳F1分数: {best_trial.value:.4f}")
    print(f"\n最优超参数:")
    for key, value in best_trial.params.items():
        print(f"  {key}: {value}")
    study.trials_dataframe().to_csv(opt_dir / "trials.csv", index=False)
    
    # 保存最优配置
    optimal_config = cfg.copy()
    optimal_config["train"]["seq_len"] = best_trial.params["seq_len"]
    optimal_config["train"]["batch_size"] = best_trial.params["batch_size"]
    optimal_config["train"]["hidden_size"] = best_trial.params["hidden_size"]
    optimal_config["train"]["num_layers"] = best_trial.params["num_layers"]
    optimal_config["train"]["dropout"] = best_trial.params["dropout"]
    optimal_config["train"]["learning_rate"] = best_trial.params["learning_rate"]
    optimal_config["train"]["weight_decay"] = best_trial.params["weight_decay"]
    
    # 保存到新配置文件
    import yaml
    optimal_config["train"]["lr_patience"] = 3
    optimal_config["train"]["early_stopping_patience"] = 5
    optimal_config_path = opt_dir / "optimal_config.yaml"
    
    with open(optimal_config_path, "w", encoding="utf-8") as f:
        yaml.dump(optimal_config, f, default_flow_style=False, allow_unicode=True)
    
    print(f"\n最优配置已保存: {optimal_config_path}")
    print(f"\n下一步: 使用最优配置重新训练")
    print(f"命令: python src/train_lstm.py --config configs/optimal_config.yaml")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--n-trials", type=int, default=20, help="贝叶斯优化的试验次数")
    parser.add_argument("--feature-index", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()
    
    main(
        args.config,
        n_trials=args.n_trials,
        feature_index=args.feature_index,
        output_dir=args.output_dir,
    )
