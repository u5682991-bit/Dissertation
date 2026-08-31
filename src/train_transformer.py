"""
Transformer异常检测模型训练脚本
- 处理可变长序列
- 使用全序列自注意力建模
- 输出: outputs/transformer/checkpoints/best_transformer.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.modeling import TransformerAnomalyNet, VariableLengthSequenceDataset
from src.utils import ensure_dir, load_config, set_seed


def collate_variable_length(batch):
    """
    自定义collate函数：处理可变长序列的批处理
    填充到批内最长序列的长度
    """
    sequences = []
    labels = []
    
    for x, y in batch:
        sequences.append(x)
        labels.append(y)
    
    # 找最长序列
    max_len = max(seq.shape[0] for seq in sequences)
    
    # 填充所有序列到相同长度
    padded_sequences = []
    for seq in sequences:
        if seq.shape[0] < max_len:
            pad_len = max_len - seq.shape[0]
            # 使用末尾填充
            pad = torch.zeros(pad_len, seq.shape[1], dtype=seq.dtype)
            seq = torch.cat([seq, pad], dim=0)
        padded_sequences.append(seq)
    
    # 堆叠为张量
    sequences_tensor = torch.stack(padded_sequences, dim=0)  # (batch, max_len, 512)
    labels_tensor = torch.stack(labels, dim=0)  # (batch,)
    
    return sequences_tensor, labels_tensor


def build_loader(
    df: pd.DataFrame,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
) -> DataLoader:
    """构建可变长数据加载器"""
    ds = VariableLengthSequenceDataset(
        feature_paths=df["feature_path"].tolist(),
        labels=df["label"].tolist(),
    )
    
    if len(ds) == 0:
        raise RuntimeError("No sequence samples generated. Check feature files.")
    
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_variable_length,
    )


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
) -> dict:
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
    
    # 计算指标
    from sklearn.metrics import roc_auc_score, f1_score
    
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
    
    return {
        "auc": auc,
        "f1": f1,
        "precision": precision,
        "recall": recall,
    }


def main(config_path: str) -> None:
    """Transformer模型训练主流程"""
    
    cfg = load_config(config_path)
    set_seed(int(cfg["seed"]))
    
    paths = cfg["paths"]
    train_cfg = cfg["train"]
    
    # 使用Transformer专用的输出目录
    output_root = Path(paths["output_root"]).parent / "outputs" / "transformer"
    ensure_dir(output_root)
    
    index_path = Path(paths["output_root"]) / "indices" / "feature_index.csv"
    if not index_path.exists():
        raise FileNotFoundError("feature_index.csv not found. Run extract_features.py first.")
    
    # 加载数据
    df = pd.read_csv(index_path)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"\n{'='*70}")
    print(f"[INFO] Transformer 异常检测模型训练")
    print(f"{'='*70}")
    print(f"设备: {device}")
    print(f"训练集: {len(train_df)} 视频 (包含{(train_df['label']==1).sum()}个异常)")
    print(f"验证集: {len(val_df)} 视频 (包含{(val_df['label']==1).sum()}个异常)")
    print(f"输出目录: {output_root}")
    print(f"{'='*70}\n")
    sys.stdout.flush()
    
    # 构建数据加载器
    train_loader = build_loader(
        train_df,
        batch_size=int(train_cfg["batch_size"]),
        num_workers=0,
        shuffle=True,
    )
    val_loader = build_loader(
        val_df,
        batch_size=int(train_cfg["batch_size"]),
        num_workers=0,
        shuffle=False,
    )
    
    # 初始化模型
    model = TransformerAnomalyNet(
        input_size=512,
        d_model=int(train_cfg.get("d_model", 256)),
        nhead=int(train_cfg.get("nhead", 8)),
        num_layers=int(train_cfg.get("num_layers", 4)),
        dim_feedforward=int(train_cfg.get("dim_feedforward", 1024)),
        dropout=float(train_cfg.get("dropout", 0.2)),
    ).to(device)
    
    # 计算类权重（处理不平衡）
    num_anomaly = (train_df["label"] == 1).sum()
    num_normal = (train_df["label"] == 0).sum()
    pos_weight = float(num_normal) / max(1, float(num_anomaly))
    
    print(f"类权重: pos_weight={pos_weight:.2f} (正常{num_normal}个, 异常{num_anomaly}个)")
    print(f"模型参数: d_model={train_cfg.get('d_model', 256)}, nhead={train_cfg.get('nhead', 8)}, "
          f"num_layers={train_cfg.get('num_layers', 4)}")
    print()
    
    # 损失函数和优化器
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, device=device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    
    # 学习率调度（可选）
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
    )
    
    # 训练循环
    epochs = int(train_cfg["epochs"])
    best_val_f1 = -1.0
    best_epoch = -1
    patience = 5
    patience_counter = 0
    
    ckpt_dir = ensure_dir(output_root / "checkpoints")
    history = []
    
    print(f"{'Epoch':<6} {'Train Loss':<12} {'Val AUC':<10} {'Val F1':<10} {'Val Recall':<10}")
    print("-" * 60)
    
    for epoch in range(1, epochs + 1):
        # 训练阶段
        model.train()
        train_loss = 0.0
        total_samples = 0
        
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            
            optimizer.zero_grad()
            logit = model(x)
            loss = criterion(logit, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            batch_size = x.shape[0]
            train_loss += loss.item() * batch_size
            total_samples += batch_size
        
        train_loss /= total_samples
        
        # 验证阶段
        val_metrics = evaluate(model, val_loader, device=device, threshold=0.5)
        val_f1 = val_metrics["f1"]
        val_auc = val_metrics["auc"]
        val_recall = val_metrics["recall"]
        
        print(f"{epoch:<6} {train_loss:<12.4f} {val_auc:<10.4f} {val_f1:<10.4f} {val_recall:<10.4f}")
        sys.stdout.flush()
        
        # 保存最优模型
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            patience_counter = 0
            ckpt_path = ckpt_dir / "best_transformer.pt"
            torch.save(model.state_dict(), ckpt_path)
        else:
            patience_counter += 1
        
        # 记录历史
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_auc": val_auc,
            "val_f1": val_f1,
            "val_recall": val_recall,
        })
        
        # 学习率调整
        scheduler.step(val_f1)
        
        # 早停
        if patience_counter >= patience:
            print(f"\n早停触发 (patience={patience})")
            break
    
    print("-" * 60)
    print(f"\n✓ 训练完成!")
    print(f"最佳模型: Epoch {best_epoch}, F1={best_val_f1:.4f}")
    print(f"模型路径: {ckpt_dir / 'best_transformer.pt'}")
    
    # 保存历史记录
    history_df = pd.DataFrame(history)
    history_path = ckpt_dir / "train_history.csv"
    history_df.to_csv(history_path, index=False)
    print(f"历史记录: {history_path}")
    print(f"\n{'='*70}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Transformer模型训练")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/transformer_config.yaml",
        help="配置文件路径",
    )
    args = parser.parse_args()
    
    main(args.config)
