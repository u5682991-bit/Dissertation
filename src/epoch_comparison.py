"""
训练轮次对比脚本：快速对比 8/16/24 epochs 的效果
使用快速验证集评估，不需要全部重新训练
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, f1_score

from src.modeling import LSTMAnomalyNet, SequenceFeatureDataset
from src.utils import ensure_dir, load_config


def train_epoch(model, dataloader, optimizer, device):
    """单个 epoch 的训练"""
    model.train()
    total_loss = 0
    
    for features, labels in tqdm(dataloader, desc="训练", leave=False):
        features = features.to(device)
        labels = labels.to(device)
        
        logits = model(features)
        loss_fn = nn.BCEWithLogitsLoss()
        loss = loss_fn(logits, labels.squeeze(1))
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
    
    avg_loss = total_loss / len(dataloader)
    return avg_loss


def eval_epoch(model, dataloader, device):
    """验证 epoch"""
    model.eval()
    all_logits = []
    all_labels = []
    
    with torch.no_grad():
        for features, labels in tqdm(dataloader, desc="验证", leave=False):
            features = features.to(device)
            labels = labels.to(device)
            
            logits = model(features)
            all_logits.append(logits.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    
    all_logits = np.concatenate(all_logits)
    all_labels = np.concatenate(all_labels).squeeze()
    
    probs = torch.sigmoid(torch.FloatTensor(all_logits)).numpy()
    
    auc = roc_auc_score(all_labels, probs)
    f1 = f1_score(all_labels, (probs >= 0.5).astype(int))
    
    return auc, f1


def train_with_epochs(model, train_loader, val_loader, num_epochs, 
                     learning_rate, device, checkpoint_dir):
    """训练指定数量的 epochs"""
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=0.0001
    )
    
    best_auc = 0
    best_epoch = 0
    history = []
    
    for epoch in range(num_epochs):
        train_loss = train_epoch(model, train_loader, optimizer, device)
        val_auc, val_f1 = eval_epoch(model, val_loader, device)
        
        print(f"Epoch {epoch+1:2}/{num_epochs} | Loss: {train_loss:.4f} | "
              f"Val AUC: {val_auc:.4f} | Val F1: {val_f1:.4f}")
        
        history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'val_auc': val_auc,
            'val_f1': val_f1
        })
        
        if val_auc > best_auc:
            best_auc = val_auc
            best_epoch = epoch + 1
            # 保存最佳模型（这会覆盖之前的）
            torch.save(model.state_dict(), checkpoint_dir / "best_lstm.pt")
    
    return model, history, best_auc, best_epoch


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    paths = cfg["paths"]
    tr_cfg = cfg["train"]
    
    output_root = Path(paths["output_root"])
    index_path = output_root / "indices" / "feature_index.csv"
    
    if not index_path.exists():
        raise FileNotFoundError("Need feature_index.csv before training.")
    
    # 加载特征
    df = pd.read_csv(index_path)
    
    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    
    train_features = []
    train_labels = []
    for _, row in train_df.iterrows():
        arr = np.load(row["feature_path"])["features"].astype(np.float32)
        train_features.append(arr)
        train_labels.append(int(row["label"]))
    
    val_features = []
    val_labels = []
    for _, row in val_df.iterrows():
        arr = np.load(row["feature_path"])["features"].astype(np.float32)
        val_features.append(arr)
        val_labels.append(int(row["label"]))
    
    # 创建 DataLoader
    train_dataset = SequenceFeatureDataset(train_features, train_labels, 
                                          seq_len=int(tr_cfg["seq_len"]))
    train_loader = DataLoader(train_dataset, 
                             batch_size=int(tr_cfg["batch_size"]),
                             shuffle=True)
    
    val_dataset = SequenceFeatureDataset(val_features, val_labels,
                                        seq_len=int(tr_cfg["seq_len"]))
    val_loader = DataLoader(val_dataset,
                           batch_size=int(tr_cfg["batch_size"]),
                           shuffle=False)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_dir = ensure_dir(output_root / "checkpoints")
    
    # 对比三种 epoch 数
    epoch_configs = [8, 16, 24]
    results = []
    
    print(f"\n{'='*80}")
    print("训练轮次对比实验（8/16/24 epochs）")
    print(f"{'='*80}\n")
    
    for num_epochs in epoch_configs:
        print(f"\n→ 开始训练 {num_epochs} epochs...")
        print("-" * 80)
        
        # 重新初始化模型（随机权重）
        set_seed = lambda s: (
            __import__('random').seed(s),
            np.random.seed(s),
            torch.manual_seed(s),
            torch.cuda.manual_seed_all(s) if torch.cuda.is_available() else None
        )
        set_seed(42)
        
        model = LSTMAnomalyNet(
            input_size=512,
            hidden_size=int(tr_cfg["hidden_size"]),
            num_layers=int(tr_cfg["num_layers"]),
            dropout=float(tr_cfg["dropout"]),
        ).to(device)
        
        model, history, best_auc, best_epoch = train_with_epochs(
            model, train_loader, val_loader, num_epochs,
            learning_rate=float(tr_cfg["learning_rate"]),
            device=device,
            checkpoint_dir=checkpoint_dir
        )
        
        print(f"✓ 最佳性能：Epoch {best_epoch}, Val AUC = {best_auc:.4f}")
        
        results.append({
            'num_epochs': num_epochs,
            'best_epoch': best_epoch,
            'best_auc': best_auc,
            'final_auc': history[-1]['val_auc'],
            'final_f1': history[-1]['val_f1'],
        })
    
    # 输出对比结果
    print(f"\n{'='*80}")
    print("对比结果汇总")
    print(f"{'='*80}")
    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False))
    
    # 找最佳的
    best_idx = results_df['best_auc'].idxmax()
    best_row = results_df.iloc[best_idx]
    
    print(f"\n✓ 最佳配置：{int(best_row['num_epochs'])} epochs，Best AUC = {best_row['best_auc']:.4f}")
    
    # 保存结果
    results_df.to_csv(output_root / "predictions" / "epoch_comparison.csv", index=False)
    print(f"\n✓ 对比结果已保存")
    
    print(f"\n💡 建议：")
    print(f"   - 使用 {int(best_row['num_epochs'])} epochs 进行最终训练")
    print(f"   - 可在配置文件中修改 epochs 为 {int(best_row['num_epochs'])}")
    print(f"   - 配置文件: configs/default.yaml -> train.epochs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()
    main(args.config)
