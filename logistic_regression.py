
import math
import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, List


class logistic_regression_model(nn.Module):
    def __init__(self, input_dim: int):
        super(logistic_regression_model, self).__init__()
        self.w = nn.Parameter(torch.randn(input_dim, 1) * 0.01) # 权重参数，初始化为小随机值
        self.b = nn.Parameter(torch.zeros(1))  # 偏置参数，初始化为0

    def forward(self, x: Tensor) -> Tensor:
        logits = x @ self.w + self.b
        probs = torch.sigmoid(logits)
        return probs


# 面试最友好的 logistic Regression 模板（PyTorch 版，无 autograd/optimizer）
def train_logistic_regression(
    model: nn.Module,
    X_train: Tensor,
    y_train: Tensor,
    learning_rate: float = 0.01,
    num_epochs: int = 1000,
    batch_size: int = 32,
) -> None:          
    """
    使用梯度下降训练逻辑回归模型（无 autograd/optimizer）
    
    Args:
        model (nn.Module): 逻辑回归模型
        X_train (Tensor): 训练特征，shape: (num_samples, num_features)
        y_train (Tensor): 训练标签，shape: (num_samples, 1)         
        learning_rate (float): 学习率
        num_epochs (int): 训练轮数
        batch_size (int): 每个批次的样本数
    """
    num_samples = X_train.shape[0]
    
    for epoch in range(num_epochs):
        # 打乱数据
        perm = torch.randperm(num_samples)
        X_shuffled = X_train[perm]
        y_shuffled = y_train[perm]
        
        for i in range(0, num_samples, batch_size):
            X_batch = X_shuffled[i:i+batch_size] # 形状为 (B, D)
            y_batch = y_shuffled[i:i+batch_size].view(-1, 1)  # 确保 y_batch 形状为 (B, 1)
            
            # 前向传播
            y_pred = model(X_batch) # shape 为 (B, 1)
            
            # 计算二元交叉熵损失
            epsilon = 1e-8  # 防止 log(0)
            loss = -torch.mean(y_batch * torch.log(y_pred + epsilon) + (1 - y_batch) * torch.log(1 - y_pred + epsilon))
            
            # 手动计算梯度
            # BCE 对 y_pred 的求导是 (y_pred - y_batch) / (y_pred * (1 - y_pred) * N)
            # sigmoid 的导数是 y_pred * (1 - y_pred)
            # 综合起来链式法则，梯度简化为 (y_pred - y_batch) / N
            grad_y_pred = (y_pred - y_batch) / y_batch.size(0)  # shape: (B, 1)
            
            grad_w = X_batch.t() @ grad_y_pred  # 权重梯度，shape: (D, 1)
            grad_b = torch.sum(grad_y_pred)  # 偏置梯度，shape: (1,)
            
            # 更新参数
            with torch.no_grad():
                model.w -= learning_rate * grad_w
                model.b -= learning_rate * grad_b

# 使用梯度下降训练逻辑回归模型（有 autograd/ 无 optimizer）
def train_logistic_regression_autograd(
    model: nn.Module,
    X_train: Tensor,
    y_train: Tensor,
    learning_rate: float = 0.01,
    num_epochs: int = 1000,
    batch_size: int = 32,   
) -> None:          
    """
    使用梯度下降训练逻辑回归模型（有 autograd/ 无 optimizer）               

    Args:   
        model (nn.Module): 逻辑回归模型
        X_train (Tensor): 训练特征，shape: (num_samples, num_features)
        y_train (Tensor): 训练标签，shape: (num_samples, 1)
        learning_rate (float): 学习率           
        num_epochs (int): 训练轮数          
        batch_size (int): 每个批次的样本数
    """ 
    num_samples = X_train.shape[0]

    for _ in range(num_epochs):
        # 打乱数据
        permutation= torch.randperm(num_samples)
        X_shuffled = X_train[permutation]
        y_shuffled = y_train[permutation]

        for i in range(0, num_samples, batch_size):
            X_batch = X_shuffled[i:i+batch_size]
            y_batch = y_shuffled[i:i+batch_size].view(-1, 1)

            # 前向传播
            y_pred = model(X_batch)

            # 计算二元交叉熵损失
            epsilon = 1e-8  # 防止 log(0)
            loss = -torch.mean(y_batch * torch.log(y_pred + epsilon) + (1 - y_batch) * torch.log(1 - y_pred + epsilon))

            # 反向传播计算梯度
            loss.backward()

            # 更新参数
            with torch.no_grad():
                model.w -= learning_rate * model.w.grad
                model.b -= learning_rate * model.b.grad

                # 清零梯度
                model.w.grad.zero_()
                model.b.grad.zero_()

# 使用梯度下降训练逻辑回归模型（有 autograd/ 有 optimizer）
def train_logistic_regression_optimizer(
    model: nn.Module,
    X_train: Tensor,
    y_train: Tensor,
    learning_rate: float = 0.01,
    num_epochs: int = 1000,
    batch_size: int = 32,   
) -> None:          
    """
    使用梯度下降训练逻辑回归模型（有 autograd/ 有 optimizer）               

    Args:   
        model (nn.Module): 逻辑回归模型
        X_train (Tensor): 训练特征，shape: (num_samples, num_features)
        y_train (Tensor): 训练标签，shape: (num_samples, 1)
        learning_rate (float): 学习率   
        num_epochs (int): 训练轮数
        batch_size (int): 每个批次的样本数    
    """
    from torch import optim

    optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
    num_samples = X_train.shape[0]
    #criterion = nn.BCEWithLogitsLoss()
    for _ in range(num_epochs):
        # 打乱数据
        permutation= torch.randperm(num_samples)
        X_shuffled = X_train[permutation]
        y_shuffled = y_train[permutation]

        for i in range(0, num_samples, batch_size):
            X_batch = X_shuffled[i:i+batch_size]
            y_batch = y_shuffled[i:i+batch_size].view(-1, 1)

            # 前向传播
            y_pred = model(X_batch)

            # 计算二元交叉熵损失
            epsilon = 1e-8  # 防止 log(0)
            loss = -torch.mean(y_batch * torch.log(y_pred + epsilon) + (1 - y_batch) * torch.log(1 - y_pred + epsilon))
            # loss = criterion(y_pred, y_batch)
            
            # 反向传播计算梯度
            loss.backward()

            # 更新参数
            optimizer.step()
            optimizer.zero_grad()