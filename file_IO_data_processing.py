from typing import Dict, List, Optional, Tuple, Iterator
import torch 
from torch import Tensor
from collections import defaultdict, Counter
import heapq



# Read dataframe from Json file and convert it to tensor in pytorch
def read_json_to_tensor(file_path: str) -> Tensor:
    import json
    import torch

    with open(file_path, "r") as f:
        data = json.load(f)
    
    # Assuming data is a list of lists (2D array)
    tensor_data = torch.tensor(data, dtype=torch.float32)
    return tensor_data

# dataframe 有header，然后每一列是一个feature，最后一列是label，每一行是一个sample
# 我们要先load这个dataframe，然后把它转换成tensor，最后训练一个简单的逻辑回归模型来预测label
# dataframe format (csv/json): feature_1, feature_2, ..., feature_n, label
# Example csv:
# feature_1, feature_2, feature_3, label
# 0.5, 1.2, 3.4, 0
# 1.5, 2.3, 4.5, 1
# 2.5, 3.1, 5.6, 0
# Example json:
# [
#   [0.5, 1.2, 3.4, 0],
#   [1.5, 2.3, 4.5, 1],
#   [2.5, 3.1, 5.6, 0]
# ] 
def load_dataframe_to_tensor(file_path: str, file_type: str = "csv") -> Tensor:
    import pandas as pd
    import torch

    if file_type == "csv":
        df = pd.read_csv(file_path)
    elif file_type == "json":
        df = pd.read_json(file_path)
    else:
        raise ValueError("Unsupported file type. Use 'csv' or 'json'.")
    tensor_data = torch.tensor(df.values, dtype=torch.float32)
    return tensor_data


def save_tensor_to_csv(tensor: Tensor, file_path: str) -> None:
    import pandas as pd

    if not isinstance(tensor, torch.Tensor):
        raise ValueError("Input must be a torch Tensor.")
    
    df = pd.DataFrame(tensor.numpy())
    df.to_csv(file_path, index=False)


def train_test_split(data: Tensor, test_ratio: float = 0.2, shuffle: bool = True) -> (Tensor, Tensor):
    """
    Split data into training and testing sets. Last column is label.
    Args:
        data (Tensor): 输入数据张量，shape: (num_samples, num_features)
        test_ratio (float): 测试集比例
        shuffle (bool): 是否打乱数据
    Returns:
        Tensor: 训练集张量
        Tensor: 测试集张量
    """
    if shuffle:
        perm = torch.randperm(data.shape[0])
        data = data[perm]
    num_test = int(data.shape[0] * test_ratio)
    test_data = data[:num_test]
    train_data = data[num_test:]

    # Split features and labels
    X_train = train_data[:, :-1]  # 所有列除了最后一列
    y_train = train_data[:, -1]    # 最后一列
    
    X_test = test_data[:, :-1]
    y_test = test_data[:, -1]
    return (X_train, y_train), (X_test, y_test)


def item_ctr_from_csv(path: str) -> Dict[str, float]:
    import pandas as pd
    df = pd.read_csv(path, names=["user_id", "item_id", "is_click"])

    # grouped 是 pandas.core.groupby.DataFrameGroupBy 对象
    # 它是一个迭代器,包含了按 item_id 分组后的多个子 DataFrame
    grouped = df.groupby("item_id")

    item_ctr = {}
    for item_id, group in grouped:
        impressions = len(group)
        clicks = group["is_click"].sum()
        ctr = clicks / impressions if impressions > 0 else 0.0
        item_ctr[item_id] = ctr
    return item_ctr

def top_k_items_by_ctr(item_ctr: Dict[str, float], k: int) -> List[str]:
    if k <= 0:
        return []

    sorted_items = sorted(item_ctr.items(), key=lambda x:x[1], reverse=True)
    top_k_items = [item_id for item_id, _ in sorted_items[:k]]
    return top_k_items


def user_item_ctr_from_csv(path: str) -> Dict[Tuple, float]:
    import pandas as pd
    df = pd.read_csv(path, names=["user_id", "item_id", "is_click"])
    grouped = df.groupby(["user_id", "item_id"])
    user_item_ctr = {}
    for (user_id, item_id), group in grouped:
        impressions = len(group)
        clicks = group["is_click"].sum()
        ctr = clicks / impressions if impressions > 0 else 0.0
        user_item_ctr[(user_id, item_id)] = ctr
    return user_item_ctr

# `items.csv`: `item_id,category`
# `clicks.csv`: `user_id,item_id,clicked`
#  按 category 聚合 CTR。
def category_ctr_from_csv(items_path: str, clicks_path: str) -> Dict[str, float]:
    import pandas as pd
    items_df = pd.read_csv(items_path, names=["item_id", "category"])
    clicks_df = pd.read_csv(clicks_path, names=["user_id", "item_id", "is_click"])
    merged_df = pd.merge(clicks_df, items_df, on="item_id", how="left")
    grouped = merged_df.groupby("category")
    category_ctr = {}
    for category, group in grouped:
        impressions = len(group)
        clicks = group["is_click"].sum()
        ctr = clicks / impressions if impressions > 0 else 0.0
        category_ctr[category] = ctr
    return category_ctr

def category_ctr_from_csv_optimized(items_path: str, clicks_path: str) -> Dict[str, float]:
    import pandas as pd
    
    # Load data
    items_df = pd.read_csv(items_path, names=["item_id", "category"])
    clicks_df = pd.read_csv(clicks_path, names=["user_id", "item_id", "is_click"])
    
    # Merge to add category to clicks
    merged_df = clicks_df.merge(items_df, on="item_id", how="left")
    
    # Group by category and calculate CTR
    grouped = merged_df.groupby("category")["is_click"].agg(['count', 'sum'])
    category_ctr = (grouped['sum'] / grouped['count']).to_dict()
    
    return category_ctr


# 缺失值处理
def handle_missing_values(X: Tensor, strategy: str = "mean") -> Tensor:
    """
    填充或删除缺失值
    
    Args:
        X: 输入特征张量, shape: (num_samples, num_features)
           缺失值用 NaN 表示
        strategy: 填充策略
            - "mean": 用列均值填充
            - "median": 用列中位数填充
            - "zero": 用0填充
            - "drop": 删除含有缺失值的行
    
    Returns:
        处理后的张量
    """
    if strategy == "drop":
        # 删除含有 NaN 的行
        mask = ~torch.isnan(X).any(dim=1)  # shape: (num_samples,)
        return X[mask]
    elif strategy == "mean":
        # 用每列的均值填充
        # nanmean 会忽略 NaN 计算均值
        col_mean = torch.nanmean(X, dim=0, keepdim=True)  # shape: (num_features, 1)

        # 找到 NaN 的位置
        nan_mask = torch.isnan(X)

        # 用均值填充 NaN
        X_filled = torch.where(nan_mask, col_mean, X)
        return X_filled
    elif strategy == "median":
        col_median = torch.nanmedian(X, dim=0, keepdim=True).values  # shape: (num_features, 1)
        nan_mask = torch.isnan(X)
        X_filled = torch.where(nan_mask, col_median, X)
        return X_filled
    elif strategy == "zero":
        nan_mask = torch.isnan(X)
        X_filled = torch.where(nan_mask, 0.0, X)
        return X_filled
    else:
        raise ValueError("Unsupported strategy. Use 'mean', 'median', 'zero', or 'drop'.")

    

# 特征标准化/归一化
def normalize_features(X: Tensor, method: str = "zscore") -> Tensor:
    """Z-score或Min-Max标准化"""
    if method == "zscore":
        mean = X.mean(dim=0, keepdim=True)
        std = X.std(dim=0, keepdim=True)
        X_norm = (X - mean) / (std + 1e-8)
        return X_norm
    elif method == "minmax":
        min_val = X.min(dim=0, keepdim=True).values
        max_val = X.max(dim=0, keepdim=True).values
        X_norm = (X - min_val) / (max_val - min_val + 1e-8)
        return X_norm
    else:
        raise ValueError("Unsupported normalization method. Use 'zscore' or 'minmax'.")
    

# 类别特征编码
def one_hot_encode(categories: List[str]) -> Tensor:
    """One-hot编码"""
    unique_categories = list(set(categories))
    category_to_idx = {cat: i for i, cat in enumerate(unique_categories)}
    one_hot = torch.zeros((len(categories), len(unique_categories)), dtype=torch.float32)
    for i, cat in enumerate(categories):
        idx = category_to_idx[cat]
        one_hot[i, idx] = 1.0
    return one_hot


# ==================== 矩阵序列化/反序列化（Meta ML系统面试核心题）====================

def serialize_matrix_text(matrix: List[List[float]], file_path: str) -> None:
    """
    基础版：文本格式序列化（面试起点，15分钟）
    
    格式：每行一个行向量，空格分隔
    3 4          # 第一行：行数 列数
    1.0 2.0 3.0 4.0
    5.0 6.0 7.0 8.0
    9.0 10.0 11.0 12.0
    
    优点：
    - 实现简单
    - 人类可读（调试友好）
    - 跨平台兼容
    
    缺点：
    - 存储空间大（浮点数转字符串开销）
    - 读写慢（需要字符串解析）
    - 精度可能损失（浮点数打印精度）
    
    适用场景：
    - 小矩阵（< 1000×1000）
    - 调试阶段
    - 需要人工检查数据
    
    时间复杂度: O(m*n) 其中m是行数，n是列数
    空间复杂度: O(m*n)
    """
    if not matrix:
        raise ValueError("Matrix is empty")
    
    rows = len(matrix)
    cols = len(matrix[0]) if rows > 0 else 0
    
    # 验证矩阵格式
    for row in matrix:
        if len(row) != cols:
            raise ValueError("Matrix rows have inconsistent lengths")
    
    with open(file_path, 'w') as f:
        # 写入元数据：行数和列数
        f.write(f"{rows} {cols}\n")
 
        # 写入矩阵数据
        for row in matrix:
            row_str = ' '.join(str(val) for val in row)
            f.write(row_str + '\n')


def deserialize_matrix_text(file_path: str) -> List[List[float]]:
    """
    文本格式反序列化
    
    Returns:
        List[List[float]]: 矩阵
        
    时间复杂度: O(m*n)
    """
    with open(file_path, 'r') as f:
        # 读取元数据
        first_line = f.readline().strip()
        rows, cols = map(int, first_line.split())
        
        # 读取矩阵数据
        matrix = []
        for _ in range(rows):
            line = f.readline().strip()
            row = list(map(float, line.split()))
            
            if len(row) != cols:
                raise ValueError(f"Expected {cols} columns, got {len(row)}")
            
            matrix.append(row)
    
    return matrix


def serialize_matrix_binary(matrix: List[List[float]], file_path: str) -> None:
    """
    优化版：二进制格式序列化（20分钟）
    
    格式（小端序）：
    [4 bytes: rows] [4 bytes: cols] [8*m*n bytes: data in row-major order]
    
    优点：
    - 存储空间小（约为文本格式的1/3）
    - 读写快（无需字符串解析）
    - 无精度损失
    
    缺点：
    - 不可读（无法直接查看）
    - 字节序问题（需要统一big-endian/little-endian）
    
    适用场景：
    - 中等矩阵（1000×1000 到 10000×10000）
    - 生产环境
    - 需要频繁读写
    
    时间复杂度: O(m*n)
    空间复杂度: O(m*n)
    """
    import struct
    
    if not matrix:
        raise ValueError("Matrix is empty")
    
    rows = len(matrix)
    cols = len(matrix[0]) if rows > 0 else 0
    
    with open(file_path, 'wb') as f:
        # 写入元数据（使用4字节整数）
        f.write(struct.pack('i', rows))  # 'i': 4-byte signed int
        f.write(struct.pack('i', cols))
        
        # 写入数据（使用8字节双精度浮点数）
        for row in matrix:
            for val in row:
                f.write(struct.pack('d', val))  # 'd': 8-byte double


def deserialize_matrix_binary(file_path: str) -> List[List[float]]:
    """
    二进制格式反序列化
    
    Returns:
        List[List[float]]: 矩阵
    """
    import struct
    
    with open(file_path, 'rb') as f:
        # 读取元数据
        rows_bytes = f.read(4)
        cols_bytes = f.read(4)
        rows = struct.unpack('i', rows_bytes)[0]
        cols = struct.unpack('i', cols_bytes)[0]

        # 读取数据
        matrix = []
        for _ in range(rows):
            row = []
            for _ in range(cols):
                val_bytes = f.read(8)
                val = struct.unpack('d', val_bytes)[0]
                row.append(val)
            matrix.append(row)
    
    return matrix


def serialize_sparse_matrix_coo(row_indices: List[int], 
                                col_indices: List[int], 
                                values: List[float],
                                shape: Tuple[int, int],
                                file_path: str) -> None:
    """
    稀疏矩阵序列化：COO格式（Coordinate List）
    
    COO格式：存储三元组 (row, col, value)
    
    文件格式：
    [4B: rows] [4B: cols] [4B: nnz] [(row, col, value) × nnz]
    其中nnz是非零元素个数
    
    应用场景（Meta面试重点讨论！）：
    1. **推荐系统**：
       - 用户-物品交互矩阵（10^6 用户 × 10^7 物品）
       - 稀疏度 > 99.9%（用户只点击极少数物品）
       - 存储：稠密格式需 10^13 bytes ≈ 10TB
                稀疏格式只需 nnz × 20 bytes（如10^9次交互 ≈ 20GB）
    
    2. **图神经网络**：
       - 邻接矩阵（10^6 节点 × 10^6 节点）
       - 平均度数 << 节点数
    
    3. **NLP**：
       - 词-文档矩阵（10^5 词汇 × 10^6 文档）
       - 每个文档只包含少量词汇
    
    优势：
    - 存储空间：O(nnz) vs O(m*n)
    - 稀疏度越高优势越明显
    
    劣势：
    - 随机访问慢（需要搜索）
    - 不适合稠密矩阵
    
    Args:
        row_indices: 行索引列表
        col_indices: 列索引列表
        values: 非零值列表
        shape: 矩阵形状 (rows, cols)
        file_path: 保存路径
        
    时间复杂度: O(nnz)
    空间复杂度: O(nnz)
    """
    import struct
    
    if len(row_indices) != len(col_indices) or len(row_indices) != len(values):
        raise ValueError("row_indices, col_indices, and values must have same length")
    
    rows, cols = shape
    nnz = len(values)  # number of non-zero elements
    
    with open(file_path, 'wb') as f:
        # 元数据
        f.write(struct.pack('i', rows))
        f.write(struct.pack('i', cols))
        f.write(struct.pack('i', nnz))
        
        # COO数据：(row, col, value) 三元组
        for r, c, v in zip(row_indices, col_indices, values):
            f.write(struct.pack('i', r))  # 行索引
            f.write(struct.pack('i', c))  # 列索引
            f.write(struct.pack('d', v))  # 值


def deserialize_sparse_matrix_coo(file_path: str) -> Tuple[List[int], List[int], List[float], Tuple[int, int]]:
    """
    稀疏矩阵反序列化：COO格式
    
    Returns:
        (row_indices, col_indices, values, shape)
    """
    import struct
    
    with open(file_path, 'rb') as f:
        # 读取元数据
        rows = struct.unpack('i', f.read(4))[0]
        cols = struct.unpack('i', f.read(4))[0]
        nnz = struct.unpack('i', f.read(4))[0]
        
        # 读取COO数据
        row_indices = []
        col_indices = []
        values = []
        
        for _ in range(nnz):
            r = struct.unpack('i', f.read(4))[0]
            c = struct.unpack('i', f.read(4))[0]
            v = struct.unpack('d', f.read(8))[0]
            
            row_indices.append(r)
            col_indices.append(c)
            values.append(v)

    
    return row_indices, col_indices, values, (rows, cols)


def serialize_matrix_chunked(matrix: List[List[float]], 
                             file_path: str, 
                             chunk_size: int = 1000) -> None:
    """
    大矩阵分块序列化（处理超大矩阵，25分钟）
    
    问题场景（Meta面试讨论重点）：
    - 矩阵太大无法一次性加载到内存
    - 例如：100万 × 10万 的embedding矩阵 ≈ 80GB
    
    解决方案：分块处理
    1. 将矩阵按行分块（如每1000行一块）
    2. 每次只处理一块，写入后释放内存
    3. 反序列化时也可以按块读取
    
    文件格式：
    [4B: rows] [4B: cols] [4B: chunk_size]
    [chunk_0 data] [chunk_1 data] ... [chunk_k data]
    
    优势：
    - 内存占用：O(chunk_size * cols) vs O(rows * cols)
    - 支持流式处理
    - 可以并行化（多个chunk并行写入不同文件）
    
    应用场景：
    - 大规模embedding矩阵
    - 特征矩阵预处理
    - 分布式训练的数据分片
    
    时间复杂度: O(m*n)
    空间复杂度: O(chunk_size * n) - 显著降低！
    """
    import struct
    
    if not matrix:
        raise ValueError("Matrix is empty")
    
    rows = len(matrix)
    cols = len(matrix[0]) if rows > 0 else 0
    
    with open(file_path, 'wb') as f:
        # 写入元数据
        f.write(struct.pack('i', rows))
        f.write(struct.pack('i', cols))
        f.write(struct.pack('i', chunk_size))
        
        # 分块写入
        for start_row in range(0, rows, chunk_size):
            end_row = min(start_row + chunk_size, rows)
            chunk = matrix[start_row:end_row]
            
            # 写入当前块
            for row in chunk:
                for val in row:
                    f.write(struct.pack('d', val))


def deserialize_matrix_chunked_generator(file_path: str) -> Iterator[List[List[float]]]:
    """
    大矩阵分块反序列化（生成器版本，支持流式读取）
    
    优势：
    - 不需要一次性加载整个矩阵
    - 适合后续流式处理（如逐块计算、转换）
    
    用法：
        >>> for chunk in deserialize_matrix_chunked_generator('matrix.bin'):
        ...     process(chunk)  # 处理当前块
        ...     # chunk处理完后自动释放内存
    
    Yields:
        每次返回一个chunk（List[List[float]]）
    """
    import struct
    
    with open(file_path, 'rb') as f:
        # 读取元数据
        rows = struct.unpack('i', f.read(4))[0]
        cols = struct.unpack('i', f.read(4))[0]
        chunk_size = struct.unpack('i', f.read(4))[0]
        
        # 逐块读取
        rows_read = 0
        while rows_read < rows:
            current_chunk_size = min(chunk_size, rows - rows_read)
            chunk = []
            
            for _ in range(current_chunk_size):
                row = []
                for _ in range(cols):
                    val = struct.unpack('d', f.read(8))[0]
                    row.append(val)
                chunk.append(row)
            
            rows_read += current_chunk_size
            yield chunk


def serialize_matrix_numpy(matrix, file_path: str, compressed: bool = True) -> None:
    """
    生产级版本：使用NumPy（Meta实际使用，5分钟实现）
    
    优势：
    - 成熟的库，久经考验
    - 支持多种格式：.npy（二进制）、.npz（压缩）
    - 自动处理字节序、数据类型
    - 支持mmap（内存映射，超大文件）
    
    .npy vs .npz:
    - .npy: 单个数组，未压缩，快速
    - .npz: 多个数组，gzip压缩，节省空间
    
    Args:
        matrix: numpy array or list
        file_path: 保存路径
        compressed: 是否压缩
    """
    import numpy as np
    
    # 转换为numpy数组
    if not isinstance(matrix, np.ndarray):
        matrix = np.array(matrix)
    
    if compressed:
        # 压缩格式（适合存储，节省50-90%空间）
        np.savez_compressed(file_path, matrix=matrix)
    else:
        # 未压缩格式（适合快速读写）
        np.save(file_path, matrix)


def deserialize_matrix_numpy(file_path: str, compressed: bool = True):
    """
    NumPy格式反序列化
    
    Returns:
        numpy.ndarray
    """
    import numpy as np
    
    if compressed:
        data = np.load(file_path)
        return data['matrix']  # .npz是字典格式
    else:
        return np.load(file_path)


def serialize_matrix_hdf5(matrix, file_path: str, dataset_name: str = 'matrix') -> None:
    """
    工业级版本：HDF5格式（Meta/Google/Facebook常用）
    
    HDF5 (Hierarchical Data Format 5):
    - 设计用于科学计算和大数据
    - 支持超大文件（TB级）
    - 层次化结构（类似文件系统）
    - 部分读取（只读需要的部分）
    - 压缩、chunking内置
    
    优势：
    1. **大数据支持**：
       - 文件大小几乎无限制
       - 增量写入（不需要一次性准备好所有数据）
       - 随机访问高效
    
    2. **灵活性**：
       - 一个文件存多个矩阵/数组
       - 存储元数据（如矩阵含义、创建时间）
       - 支持不同数据类型
    
    3. **性能**：
       - 内置压缩（gzip/lzf）
       - Chunking优化（按块存储）
       - 并行I/O
    
    应用场景：
    - 大规模机器学习数据集
    - 深度学习模型权重（整个模型存一个HDF5）
    - 科学计算结果
    
    依赖：pip install h5py
    """
    import numpy as np
    import h5py
    
    if not isinstance(matrix, np.ndarray):
        matrix = np.array(matrix)
    
    with h5py.File(file_path, 'w') as f:
        # 创建dataset，自动分块和压缩
        f.create_dataset(
            dataset_name, 
            data=matrix,
            compression='gzip',  # 压缩算法
            compression_opts=4,   # 压缩级别 1-9
            chunks=True           # 自动分块
        )


def deserialize_matrix_hdf5(file_path: str, dataset_name: str = 'matrix'):
    """
    HDF5格式反序列化
    
    支持部分读取：
        >>> with h5py.File(file_path, 'r') as f:
        ...     subset = f[dataset_name][0:1000, :]  # 只读前1000行
    
    Returns:
        numpy.ndarray
    """
    import h5py
    
    with h5py.File(file_path, 'r') as f:
        matrix = f[dataset_name][:]  # [:] 读取全部
    
    return matrix


# ==================== 面试讨论要点（Meta特别看重）====================
"""
【1. 实际ML场景讨论】

Q1: 推荐系统中10^6用户×10^7物品的交互矩阵怎么存？
A1: 稀疏矩阵 + 分布式
    - 稀疏度 > 99.9%，COO/CSR格式
    - 按用户分片，每个分片一个文件
    - 使用HDF5，支持并行读取
    - 实际存储：用户→物品列表（倒排索引）
    
    代码示例：
    ```python
    # 用户分片存储
    num_shards = 100
    for shard_id in range(num_shards):
        users_in_shard = users[shard_id::num_shards]
        interactions = get_user_interactions(users_in_shard)
        serialize_sparse_matrix_coo(
            interactions, 
            f'user_item_shard_{shard_id}.bin'
        )
    ```

Q2: Embedding矩阵（100万词×1024维）如何高效存储和加载？
A2: 分块 + mmap
    - 总大小：10^6 × 1024 × 4 bytes ≈ 4GB
    - 训练时不需要全部加载：
      * 使用mmap（内存映射）
      * OS按需加载页面
      * 只有访问的部分才加载到内存
    
    代码示例：
    ```python
    import numpy as np
    # 创建mmap
    embeddings = np.load('embeddings.npy', mmap_mode='r')
    # 只有访问时才加载
    word_vec = embeddings[word_id]  # 只加载这一行
    ```

Q3: 如何处理版本兼容性？
A3: 元数据版本化
    ```python
    # 文件头添加版本信息
    VERSION = 1
    f.write(struct.pack('i', VERSION))
    f.write(struct.pack('i', rows))
    ...
    
    # 反序列化时检查版本
    version = struct.unpack('i', f.read(4))[0]
    if version == 1:
        # 旧格式处理
    elif version == 2:
        # 新格式处理
    ```

Q4: 分布式训练中如何共享矩阵？
A4: 多种方案
    1. **NFS共享文件**：所有worker读同一文件
    2. **分片存储**：每个worker读自己的分片
    3. **Parameter Server**：中心化参数服务器
    4. **AllReduce**：去中心化同步

【2. Trade-offs讨论】

| 方法 | 存储大小 | 读取速度 | 可读性 | 适用场景 |
|------|---------|---------|--------|---------|
| 文本 | 大（3x） | 慢 | 高 | 调试、小数据 |
| 二进制 | 中 | 快 | 无 | 中等数据 |
| NumPy | 中 | 快 | 无 | 通用 |
| HDF5 | 小（压缩） | 很快 | 无 | 大数据、生产 |
| 稀疏 | 很小 | 中等 | 无 | 稀疏数据 |

【3. 性能优化】

1. **I/O优化**：
   - 使用大缓冲区（buffering）
   - 批量写入而非逐个写入
   - 异步I/O（aiofiles）

2. **压缩**：
   - gzip：高压缩比，慢
   - lz4：低压缩比，快
   - snappy：平衡

3. **并行化**：
   ```python
   from multiprocessing import Pool
   
   def save_shard(args):
       shard_id, data = args
       serialize_matrix_binary(data, f'shard_{shard_id}.bin')
   
   with Pool(8) as p:
       p.map(save_shard, enumerate(data_shards))
   ```

【4. 错误处理】

1. **数据校验**：
   - CRC32/MD5校验和
   - 写入后读取验证
   
2. **原子性**：
   - 先写临时文件
   - 完成后重命名（原子操作）
   
   ```python
   tmp_file = file_path + '.tmp'
   serialize_matrix_binary(matrix, tmp_file)
   os.rename(tmp_file, file_path)  # 原子操作
   ```

3. **异常恢复**：
   - 检查点（checkpoint）
   - 断点续传

【5. 面试答题框架】

Step 1: 澄清需求（2分钟）
- 矩阵大小？
- 稠密还是稀疏？
- 读写频率？
- 内存限制？

Step 2: 基础实现（10分钟）
- 先写文本版/二进制版

Step 3: 讨论优化（5分钟）
- 稀疏矩阵
- 分块处理
- 压缩

Step 4: 生产方案（5分钟）
- NumPy/HDF5
- 错误处理
- 分布式

Step 5: Trade-offs（3分钟）
- 不同方案对比
- 根据场景选择

【6. 代码风格（Meta看重）】

✓ 类型注解
✓ 文档字符串（含Example）
✓ 错误处理
✓ 时间/空间复杂度分析
✓ 边界情况处理
"""
