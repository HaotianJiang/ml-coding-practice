
import math
import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, List



# Scaled dot-product attention
def scaled_dot_product_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Optional[Tensor] = None
) -> Tensor:
    """
    计算缩放点积注意力
    
    Args:
        query (Tensor): 查询张量，shape: (batch_size, num_heads, seq_len_q, d_k)
        key (Tensor): 键张量，shape: (batch_size, num_heads, seq_len_k, d_k)
        value (Tensor): 值张量，shape: (batch_size, num_heads, seq_len_v, d_v)
        mask (Optional[Tensor]): 可选的掩码张量，shape: (batch_size, 1, seq_len_q, seq_len_k)
    
    Returns:
        Tensor: 注意力输出，shape: (batch_size, num_heads, seq_len_q, d_v)
    """
    d_k = query.size(-1)
    
    # 计算点积注意力得分
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    #scores = query @ key.transpose(-2, -1) / math.sqrt(d_k)

    # 应用掩码（如果提供）
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    
    # 计算注意力权重
    attn_weights = torch.softmax(scores, dim=-1) # shape: (batch_size, num_heads, seq_len_q, seq_len_k)
    
    # 计算加权值
    output = attn_weights @ value # shape: (batch_size, num_heads, seq_len_q, d_v)
    
    return output

# Multi-head attention
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        """
        多头注意力机制初始化
        
        Args:
            d_model (int): 模型的隐藏维度
            num_heads (int): 注意力头的数量
        """
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_k = d_model // num_heads
        self.num_heads = num_heads
        
        self.linear_q = nn.Linear(d_model, d_model) # nn.parameter(torch.randn(d_model, d_model) * 0.01)
        self.linear_k = nn.Linear(d_model, d_model)
        self.linear_v = nn.Linear(d_model, d_model)
        self.linear_out = nn.Linear(d_model, d_model)
    
    def forward(self, query: Tensor, key: Tensor, value: Tensor, mask: Optional[Tensor] = None) -> Tensor:

        # Shape of query/key/value: (batch_size, seq_len, d_model)
        B, T, D = query.shape

        # 线性变换并分割为多个头
        query = self.linear_q(query)
        # shape: (batch_size, seq_len, num_heads, d_k)
        query = query.view(B, T, self.num_heads, self.d_k) 
        query = query.transpose(1, 2) # shape: (batch_size, num_heads, seq_len, d_k)

        key = self.linear_k(key).view(B, T, self.num_heads, self.d_k).transpose(1, 2)
        value = self.linear_v(value).view(B, T, self.num_heads, self.d_k).transpose(1, 2)
        
        # 计算多头注意力, shape: (batch_size, num_heads, seq_len, d_k)
        attn_output = scaled_dot_product_attention(query, key, value, mask)
        
        # 合并多个头
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, self.num_heads * self.d_k)
        
        # 最后的线性变换
        output = self.linear_out(attn_output)
        
        return output
    
import torch.nn.functional as F
# Position-wise Feed-Forward Network
class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        """
        位置前馈网络初始化
        
        Args:
            d_model (int): 模型的隐藏维度
            d_ff (int): 前馈网络的中间维度
        """
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
    
    def forward(self, x: Tensor) -> Tensor:
        """
        前向传播
        
        Args:
            x (Tensor): 输入张量，shape: (batch_size, seq_len, d_model)
        
        Returns:
            Tensor: 输出张量，shape: (batch_size, seq_len, d_model)
        """
        return self.linear2(F.relu(self.linear1(x)))
   
# Layer Normalization
class LayerNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6):
        """
        层归一化初始化
        
        Args:
            d_model (int): 模型的隐藏维度
            eps (float): 防止除零的小常数
        """
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))
        self.eps = eps
    
    def forward(self, x: Tensor) -> Tensor:
        """
        前向传播
        
        Args:
            x (Tensor): 输入张量，shape: (batch_size, seq_len, d_model)
        
        Returns:
            Tensor: 输出张量，shape: (batch_size, seq_len, d_model)
        """
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True)
        return self.gamma * (x - mean) / (std + self.eps) + self.beta
    

# Transformer Encoder Layer
class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        """
        Transformer 编码器层初始化
        
        Args:
            d_model (int): 模型的隐藏维度
            num_heads (int): 注意力头的数量
            d_ff (int): 前馈网络的中间维度
            dropout (float): dropout 概率
        """
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff)
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """
        前向传播
        
        Args:
            x (Tensor): 输入张量，shape: (batch_size, seq_len, d_model)
            mask (Optional[Tensor]): 可选的掩码张量，shape: (batch_size, 1, seq_len, seq_len)
        
        Returns:
            Tensor: 输出张量，shape: (batch_size, seq_len, d_model)
        """
        # 自注意力子层
        attn_output = self.self_attn(x, x, x, mask)
        x = x + self.dropout(attn_output)
        x = self.norm1(x)
        
        # 前馈网络子层
        ff_output = self.feed_forward(x)
        x = x + self.dropout(ff_output)
        x = self.norm2(x) # shape: (batch_size, seq_len, d_model)
        
        return x
    

# A training loop template with transformer encoder
def train_transformer_encoder(
    model: nn.Module,
    X_train: Tensor,
    y_train: Tensor,
    learning_rate: float = 0.001,
    num_epochs: int = 10,
    batch_size: int = 32,
    optimizer_cls = torch.optim.Adam,
) -> None:
    """
    使用梯度下降训练 Transformer 编码器模型
    
    Args:
        model (nn.Module): Transformer 编码器模型
        X_train (Tensor): 训练特征，shape: (num_samples, seq_len, d_model)
        y_train (Tensor): 训练标签，shape: (num_samples, num_classes)
        learning_rate (float): 学习率
        num_epochs (int): 训练轮数
        batch_size (int): 每个批次的样本数
        optimizer_cls: 优化器类，默认为 torch.optim.Adam
    """
    optimizer = optimizer_cls(model.parameters(), lr=learning_rate)
    num_samples = X_train.shape[0]
    
    for epoch in range(num_epochs):
        # 打乱数据
        perm = torch.randperm(num_samples)
        X_shuffled = X_train[perm]
        y_shuffled = y_train[perm]
        
        for i in range(0, num_samples, batch_size):
            X_batch = X_shuffled[i:i+batch_size]
            y_batch = y_shuffled[i:i+batch_size]
            
            # 前向传播
            logits = model(X_batch)  # shape: (batch_size, seq_len, d_model)
            logits = logits.mean(dim=1)  # 池化到 (batch_size, d_model)
            
            # 计算交叉熵损失
            loss_fn = nn.CrossEntropyLoss()
            loss = loss_fn(logits, y_batch)
            
            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


