
import math
import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, List

# 面试最友好的 Linear Regression 模板（PyTorch 版，无 autograd/optimizer）
class LinearRegressionModel(nn.Module):
    def __init__(self, input_dim: int):
        """
        线性回归模型初始化
        
        Args:
            input_dim (int): 输入特征的维度
        """
        super(LinearRegressionModel, self).__init__()
        self.w = nn.Parameter(torch.randn(input_dim, 1) * 0.01)  # 权重参数，初始化为小随机值
        self.b = nn.Parameter(torch.zeros(1))  # 偏置参数，初始化为0
        #self.linear = nn.Linear(input_dim, 1)  # 线性层，输出维度为1
        

    def forward(self, x: Tensor) -> Tensor:
        """
        前向传播
        
        Args:
            x (Tensor): 输入特征，shape: (batch_size, input_dim)
        
        Returns:
            Tensor: 预测值，shape: (batch_size, 1)
        """
        return x @ self.w + self.b  # shape: (batch_size, 1)
        #return self.linear(x)

# 使用梯度下降训练线性回归模型（无 autograd/optimizer）
def train_linear_regression(
    model: nn.Module,
    X_train: Tensor,
    y_train: Tensor,
    learning_rate: float = 0.01,
    num_epochs: int = 1000,
    batch_size: int = 32,
) -> None:          
    """
    使用梯度下降训练线性回归模型（无 autograd/optimizer）
    
    Args:
        model (nn.Module): 线性回归模型，包含一个线性层 nn.Linear
        X_train (Tensor): 训练特征，shape: (num_samples, num_features)
        y_train (Tensor): 训练标签，shape: (num_samples, 1) 或 (num_samples,)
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
            
            # 计算均方误差损失
            loss = torch.mean((y_pred - y_batch) ** 2)
            
            # 手动计算梯度
            grad_y_pred = 2.0 * (y_pred - y_batch) / y_batch.size(0)  # shape: (B, 1)
            
            grad_w = X_batch.t() @ grad_y_pred  # 权重梯度，shape: (D, 1)
            grad_b = torch.sum(grad_y_pred)  # 偏置梯度，shape: (1,)
            
            # 更新参数
            with torch.no_grad():
                model.w -= learning_rate * grad_w
                model.b -= learning_rate * grad_b
        
  
# 使用梯度下降训练线性回归模型（有 autograd/ 无 optimizer）
def train_linear_regression_autograd(
    model: nn.Module,
    X_train: Tensor,
    y_train: Tensor,
    learning_rate: float = 0.01,
    num_epochs: int = 1000,
    batch_size: int = 32,   
) -> None:          
    """
    使用梯度下降训练线性回归模型（有 autograd/ 无 optimizer）               

    Args:   
        model (nn.Module): 线性回归模型，包含一个线性层 nn.Linear
        X_train (Tensor): 训练特征，shape: (num_samples, num_features)
        y_train (Tensor): 训练标签，shape: (num_samples, 1) 或 (num_samples,)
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

            # 计算均方误差损失
            loss = torch.mean((y_pred - y_batch) ** 2)

            # 反向传播计算梯度
            loss.backward()

            # 更新参数
            with torch.no_grad():
                model.w -= learning_rate * model.w.grad
                model.b -= learning_rate * model.b.grad

                # 清零梯度
                model.w.grad.zero_()
                model.b.grad.zero_()


# 使用梯度下降训练线性回归模型（有 autograd/ 有 optimizer）
def train_linear_regression_optimizer(
    model: nn.Module,
    X_train: Tensor,
    y_train: Tensor,
    learning_rate: float = 0.01,
    num_epochs: int = 1000,
    batch_size: int = 32,   
) -> None:          
    """
    使用梯度下降训练线性回归模型（有 autograd/ 有 optimizer）               

    Args:   
        model (nn.Module): 线性回归模型，包含一个线性层 nn.Linear
        X_train (Tensor): 训练特征，shape: (num_samples, num_features
        y_train (Tensor): 训练标签，shape: (num_samples, 1) 或 (num_samples,)
        learning_rate (float): 学习率           
        num_epochs (int): 训练轮数          
        batch_size (int): 每个批次的样本数    
    """
    from torch import optim

    optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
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

            # 计算均方误差损失
            loss = torch.mean((y_pred - y_batch) ** 2)

            # 反向传播计算梯度
            loss.backward()

            # 更新参数
            optimizer.step()
            optimizer.zero_grad()
