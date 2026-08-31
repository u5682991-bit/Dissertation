from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class LSTMAnomalyNet(torch.nn.Module):
    def __init__(
        self,
        input_size: int = 512,
        hidden_size: int = 256,
        num_layers: int = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        real_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = torch.nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=real_dropout,
        )
        self.head = torch.nn.Sequential(
            torch.nn.LayerNorm(hidden_size),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        logit = self.head(last).squeeze(1)
        return logit


class LSTMAttentionAnomalyNet(torch.nn.Module):
    def __init__(
        self,
        input_size: int = 512,
        hidden_size: int = 256,
        num_layers: int = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        real_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = torch.nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=real_dropout,
        )
        self.attention = torch.nn.Sequential(
            torch.nn.LayerNorm(hidden_size),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_size, hidden_size // 2),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden_size // 2, 1),
        )
        self.head = torch.nn.Sequential(
            torch.nn.LayerNorm(hidden_size),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_size, 1),
        )

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        out, _ = self.lstm(x)
        attn_logits = self.attention(out).squeeze(-1)
        attn = torch.softmax(attn_logits, dim=1)
        clip_repr = torch.sum(out * attn.unsqueeze(-1), dim=1)
        logit = self.head(clip_repr).squeeze(1)
        if return_attention:
            return logit, attn
        return logit


class SequenceFeatureDataset(Dataset):
    def __init__(self, feature_paths: list[str], labels: list[int], seq_len: int) -> None:
        self.seq_len = seq_len
        self.samples: list[tuple[np.ndarray, int]] = []

        for fp, y in zip(feature_paths, labels):
            arr = np.load(fp)["features"].astype(np.float32)
            if arr.ndim != 2 or arr.shape[1] == 0:
                continue

            if arr.shape[0] < seq_len:
                pad_count = seq_len - arr.shape[0]
                feature_dim = arr.shape[1]
                pad = (
                    np.repeat(arr[-1:, :], pad_count, axis=0)
                    if arr.shape[0] > 0
                    else np.zeros((pad_count, feature_dim), dtype=np.float32)
                )
                arr = np.concatenate([arr, pad], axis=0)

            for start in range(0, max(1, arr.shape[0] - seq_len + 1), seq_len):
                end = start + seq_len
                if end > arr.shape[0]:
                    chunk = arr[-seq_len:, :]
                else:
                    chunk = arr[start:end, :]
                self.samples.append((chunk, int(y)))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x, y = self.samples[idx]
        return torch.from_numpy(x), torch.tensor(float(y), dtype=torch.float32)


class TransformerAnomalyNet(torch.nn.Module):
    """
    Transformer异常检测模型 - 充分利用全序列自注意力
    
    架构：
    - 输入：(batch, T, 512) 可变长特征序列
    - 嵌入：512 → d_model (位置编码)
    - Transformer Encoder：多头自注意力 + 前向网络
    - 输出头：最后一帧 → (batch,) 异常概率
    """
    def __init__(
        self,
        input_size: int = 512,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 1024,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.input_size = input_size
        
        # 嵌入层：512 → d_model
        self.embed = torch.nn.Linear(input_size, d_model)
        
        # 位置编码（可学习）
        self.pos_encoder = torch.nn.Embedding(512, d_model)  # 支持最长512帧序列
        
        # Transformer Encoder
        encoder_layer = torch.nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="relu",
        )
        self.transformer_encoder = torch.nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )
        
        # 输出头
        self.head = torch.nn.Sequential(
            torch.nn.LayerNorm(d_model),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(d_model, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        参数：
            x: (batch, T, 512) 特征序列
        
        返回：
            logits: (batch,) 异常得分
        """
        batch_size, seq_len, _ = x.shape
        
        # 嵌入到d_model维
        x = self.embed(x)  # (batch, T, d_model)
        
        # 添加位置编码
        positions = torch.arange(seq_len, dtype=torch.long, device=x.device).unsqueeze(0)
        pos_emb = self.pos_encoder(positions)  # (1, T, d_model)
        x = x + pos_emb
        
        # Transformer处理：全序列自注意力
        x = self.transformer_encoder(x)  # (batch, T, d_model)
        
        # 使用最后一帧的输出作为视频级表示
        x = x[:, -1, :]  # (batch, d_model)
        
        # 输出层
        logit = self.head(x).squeeze(1)  # (batch,)
        return logit


class VariableLengthSequenceDataset(Dataset):
    """
    可变长序列数据集 - Transformer专用
    
    不固定窗口大小，直接使用原始序列长度。
    每个视频作为一个样本（不再分割成多个窗口）。
    """
    def __init__(self, feature_paths: list[str], labels: list[int]) -> None:
        self.feature_paths = feature_paths
        self.labels = labels
        self.samples: list[tuple[np.ndarray, int, str]] = []
        
        # 加载所有特征
        for fp, y in zip(feature_paths, labels):
            arr = np.load(fp)["features"].astype(np.float32)
            if arr.ndim != 2 or arr.shape[1] == 0:
                continue
            
            # 如果序列太长，进行下采样（保留重要帧）
            max_len = 512
            if arr.shape[0] > max_len:
                # 均匀下采样
                indices = np.linspace(0, arr.shape[0] - 1, max_len, dtype=int)
                arr = arr[indices, :]
            
            self.samples.append((arr, int(y), fp))
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x, y, _ = self.samples[idx]
        return torch.from_numpy(x), torch.tensor(float(y), dtype=torch.float32)
