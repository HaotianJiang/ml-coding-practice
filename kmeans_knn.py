import math
import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, List


# Kmeans Clustering
def kmeans_clustering(data: Tensor, num_clusters: int, num_iters: int = 100) -> (Tensor, Tensor):
    """
    使用 K-means 算法对数据进行聚类
    
    Args:
        data (Tensor): 输入数据，shape: (num_samples, num_features)
        num_clusters (int): 聚类的数量
        num_iters (int): 最大迭代次数
    
    Returns:
        centroids (Tensor): 聚类中心，shape: (num_clusters, num_features)
        labels (Tensor): 每个样本的聚类标签，shape: (num_samples,)
    """
    num_samples, num_features = data.shape
    
    # 随机初始化聚类中心
    random_indices = torch.randperm(num_samples)[:num_clusters]
    centroids = data[random_indices]
    
    for _ in range(num_iters):
        # 计算每个样本到每个聚类中心的距离
        data_squared = (data ** 2).sum(dim=1, keepdim=True)  # shape: (num_samples, 1)
        centroids_squared = (centroids ** 2).sum(dim=1, keepdim=True).T  # shape: (1, num_clusters)
        distances = data_squared + centroids_squared - 2 * data @ centroids.T  # shape: (num_samples, num_clusters)
        
        # 分配标签
        labels = torch.argmin(distances, dim=1)  # shape: (num_samples,)
        
        # 更新聚类中心
        new_centroids = torch.zeros_like(centroids)
        for k in range(num_clusters):
            assigned_data = data[labels == k]
            if assigned_data.shape[0] > 0:
                new_centroids[k] = assigned_data.mean(dim=0)
            else:
                new_centroids[k] = centroids[k]  # 如果没有样本分配给该簇，保持不变
        
        # 检查收敛
        if torch.norm(centroids - new_centroids) < 1e-6:
            break
        
        centroids = new_centroids
    
    return centroids, labels


# KNN Classifier
class KNNClassifier:
    def __init__(self, k: int):
        """
        KNN 分类器初始化
        
        Args:
            k (int): 最近邻的数量
        """
        self.k = k
        self.train_data = None
        self.train_labels = None
    
    def fit(self, data: Tensor, labels: Tensor) -> None:
        """
        训练 KNN 分类器
        
        Args:
            data (Tensor): 训练数据，shape: (num_samples, num_features)
            labels (Tensor): 训练标签，shape: (num_samples,)
        """
        self.train_data = data
        self.train_labels = labels
    
    def predict(self, data: Tensor) -> Tensor:
        """
        使用 KNN 分类器进行预测
        
        Args:
            data (Tensor): 测试数据，shape: (num_test_samples, num_features)
        
        Returns:
            Tensor: 预测标签，shape: (num_test_samples,)
        """
        num_test_samples = data.shape[0]
        predictions = torch.zeros(num_test_samples, dtype=self.train_labels.dtype)
        
        for i in range(num_test_samples):
            # 计算测试样本到所有训练样本的距离
            distances = torch.norm(self.train_data - data[i], dim=1)  # shape: (num_train_samples,)
            
            # 找到最近的 k 个邻居
            knn_indices = torch.topk(distances, self.k, largest=False).indices
            knn_labels = self.train_labels[knn_indices] # shape: (k,)
            # 多数投票
            predictions[i] = torch.mode(knn_labels).values

        return predictions