# 写一个小模型（logistic regression / softmax / MLP）+ 训练 loop

# 采样/negative mining

# 实现某个 ranking loss（pairwise / InfoNCE）

import math
import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, List


def softmax_stable(logits):
    """
    Compute softmax in a numerically stable way.
    
    使用数值稳定技巧：减去最大值后再指数化，防止overflow/underflow
    
    Args:
        logits (Tensor): 未归一化的分数，shape: (..., num_classes)
                        可以是 (batch_size, num_classes) 或更高维
    
    Returns:
        Tensor: 归一化后的概率，shape: (..., num_classes)，每行求和为1
    
    Example:
        >>> logits = torch.tensor([[1.0, 2.0, 3.0],
        ...                        [4.0, 5.0, 6.0]])  # shape: (2, 3)
        >>> output = softmax_stable(logits)
        >>> output.shape
        torch.Size([2, 3])
        >>> output.sum(dim=-1)  # 每行概率和为1
        tensor([1., 1.])
    """
    # 第1步：找出每行的最大值，保持维度便于广播
    # logits: (..., C)  ->  max_logits: (..., 1)
    max_logits, _ = torch.max(logits, dim=-1, keepdim=True)
    
    # 第2步：减去最大值（数值稳定）
    # logits: (..., C), max_logits: (..., 1) -> exp_logits: (..., C)
    # 防止 exp(large_number) overflow
    exp_logits = torch.exp(logits - max_logits)
    
    # 第3步：计算每行的指数和
    # exp_logits: (..., C) -> sum_exp: (..., 1)
    sum_exp = torch.sum(exp_logits, dim=-1, keepdim=True)
    
    # 第4步：归一化
    # exp_logits: (..., C), sum_exp: (..., 1) -> output: (..., C)
    # 广播除法，每行都除以该行的和
    return exp_logits / sum_exp


def sigmoid_stable(logits):
    """
    Compute sigmoid in a numerically stable way.
    
    使用数值稳定技巧，防止 overflow/underflow
    
    Args:
        logits (Tensor): 未归一化的分数，任意形状
        
    Returns:
        Tensor: 归一化后的概率，shape 与输入相同，每个元素在 (0, 1) 之间
    
    Example:
        >>> logits = torch.tensor([-1000.0, 0.0, 1000.0])
        >>> output = sigmoid_stable(logits)
        >>> output
        tensor([0.0000, 0.5000, 1.0000])
    """
    # 对于正数部分，直接计算 sigmoid
    positive_mask = (logits >= 0)
    negative_mask = ~positive_mask
    
    output = torch.zeros_like(logits)
    
    # 正数部分
    output[positive_mask] = 1 / (1 + torch.exp(-logits[positive_mask]))
    
    # 负数部分，使用等价形式避免 overflow
    exp_logits = torch.exp(logits[negative_mask])
    output[negative_mask] = exp_logits / (1 + exp_logits)
    
    return output

def softmax_cross_entropy_loss_and_grad(logits: Tensor, targets: Tensor) -> (Tensor, Tensor):
    """
    计算 softmax 交叉熵损失及其梯度（数值稳定）
    
    Args:
        logits (Tensor): 未归一化的分数，shape: (batch_size, num_classes)
        targets (Tensor): 真实标签，shape: (batch_size,) 或 (batch_size, num_classes)
                          如果是前者，则为类别索引；如果是后者，则为 one-hot 编码
    
    Returns:
        loss (Tensor): 标量损失值
        grad (Tensor): 损失对 logits 的梯度，shape: (batch_size, num_classes)
    """
    batch_size, num_classes = logits.shape
    
    # 计算 softmax 概率
    probs = softmax_stable(logits)  # shape: (batch_size, num_classes)
    
    # 如果 targets 是类别索引，转换为 one-hot 编码
    if targets.dim() == 1:
        one_hot_targets = torch.zeros_like(probs)
        one_hot_targets.scatter_(1, targets.view(-1, 1), 1)
    else:
        one_hot_targets = targets
    
    # 计算交叉熵损失
    epsilon = 1e-8  # 防止 log(0)
    loss = -torch.sum(one_hot_targets * torch.log(probs + epsilon)) / batch_size
    
    # 计算梯度
    grad = (probs - one_hot_targets) / batch_size  # shape: (batch_size, num_classes)
    
    return loss, grad


# Adam optimizer：实现 adam_step(params, grads, state)
def adam_step(params: List[Tensor], grads: List[Tensor], state: Dict, learning_rate: float = 0.001,
              beta1: float = 0.9, beta2: float = 0.999, epsilon: float = 1e-8) -> None:
    """
    执行 Adam 优化器的一步更新
    Args:
        params (List[Tensor]): 待更新的参数列表
        grads (List[Tensor]): 对应参数的梯度列表
        state (Dict): 优化器状态字典，包含 'm', 'v', 't' 三个键
        learning_rate (float): 学习率
        beta1 (float): 一阶矩估计的衰减率
        beta2 (float): 二阶矩估计的衰减率
        epsilon (float): 防止除零的小常数
    """
    if not state:
        # 初始化状态
        state['m'] = [torch.zeros_like(p) for p in params]  # 一阶矩
        state['v'] = [torch.zeros_like(p) for p in params]  # 二阶矩
        state['t'] = 0  # 时间步长
    else:
        m = state['m']
        v = state['v']  
        t = state['t']
    
    t += 1
    state['t'] = t

    for i, (p, g) in enumerate(zip(params, grads)):
        # 更新一阶矩和二阶矩
        m[i] = beta1 * m[i] + (1 - beta1) * g
        v[i] = beta2 * v[i] + (1 - beta2) * (g * g)

        # 计算偏差修正后的矩估计
        m_hat = m[i] / (1 - beta1 ** t)
        v_hat = v[i] / (1 - beta2 ** t)

        # 更新参数
        p -= learning_rate * m_hat / (torch.sqrt(v_hat) + epsilon)




# 手写nn.linear
def linear(input: Tensor, weight: Tensor, bias: Optional[Tensor] = None) -> Tensor:
    """
    实现线性变换 y = xW^T + b
    
    Args:
        input (Tensor): 输入张量，shape: (batch_size, in_features)
        weight (Tensor): 权重矩阵，shape: (out_features, in_features)
        bias (Optional[Tensor]): 偏置向量，shape: (out_features,)
        
    Returns:
        Tensor: 输出张量，shape: (batch_size, out_features)
    """
    # 计算线性变换
    output = input.matmul(weight.t())  # shape: (batch_size, out_features)
    
    if bias is not None:
        output += bias  # 广播加法
    
    return output


class Linear(nn.Module):
    """
    实现线性层 Module，等价于 nn.Linear
    
    Attributes:
        weight (Parameter): 权重矩阵，shape: (out_features, in_features)
        bias (Optional[Parameter]): 偏置向量，shape: (out_features,)
    """
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        """
        Args:
            in_features (int): 输入特征维度
            out_features (int): 输出特征维度
            bias (bool): 是否使用偏置，默认为 True
        """
        super().__init__()
        # 初始化权重：使用 Kaiming 均匀分布初始化
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * math.sqrt(2.0 / in_features))
        
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('bias', None)
    
    def forward(self, input: Tensor) -> Tensor:
        """
        前向传播
        
        Args:
            input (Tensor): 输入张量，shape: (batch_size, in_features)
            
        Returns:
            Tensor: 输出张量，shape: (batch_size, out_features)
        """
        return linear(input, self.weight, self.bias)
    








# 稀疏向量点积
sparse_x = {0: 1.5, 100: 2.3, 1000: 3.1}  # 索引:值
sparse_y = {50: 0.5, 100: 1.2, 1000: 4.0}
# 只计算公共索引的点积

# 稀疏矩阵乘法
# 实现 COO/CSR 格式的矩阵乘法



# 批量计算用户向量相似度
# - Cosine similarity
# - Jaccard similarity（集合交并比）
# - MinHash（近似相似度）

# 给定query向量，在百万级候选中找最相似的K个
# → 使用LSH、FAISS等近似最近邻