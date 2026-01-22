from typing import Dict, List, Tuple, Optional
from collections import defaultdict, Counter
import math


# ==================== CTR计算（推荐系统核心指标）====================

def compute_item_ctr(logs: List[Tuple[str, str, int]]) -> Dict[str, float]:
    """
    基础版：计算每个物品的点击率（CTR）
    
    CTR = 点击数 / 曝光数
    
    Args:
        logs: 日志列表 [(user_id, item_id, is_click), ...]
              is_click: 1表示点击，0表示曝光未点击
              
    Returns:
        物品CTR字典 {item_id: ctr_value}
        
    Example:
        >>> logs = [
        ...     ('u1', 'i1', 1),  # u1点击了i1
        ...     ('u2', 'i1', 0),  # u2看到i1但未点击
        ...     ('u3', 'i1', 1),  # u3点击了i1
        ...     ('u1', 'i2', 0),
        ... ]
        >>> compute_item_ctr(logs)
        {'i1': 0.667, 'i2': 0.0}  # i1: 2/3, i2: 0/1
        
    时间复杂度: O(n) 其中n是日志条数
    空间复杂度: O(m) 其中m是唯一物品数
    """
    if not logs:
        return {}
    
    # 统计每个物品的点击数和曝光数
    item_stats = defaultdict(lambda: {'clicks': 0, 'impressions': 0})
    
    for user_id, item_id, is_click in logs:
        item_stats[item_id]['impressions'] += 1
        if is_click:
            item_stats[item_id]['clicks'] += 1
    
    # 计算CTR
    item_ctr = {}
    for item_id, stats in item_stats.items():
        impressions = stats['impressions']
        clicks = stats['clicks']
        ctr = clicks / impressions if impressions > 0 else 0.0
        item_ctr[item_id] = ctr
    
    return item_ctr


def compute_item_ctr_with_coldstart(
    logs: List[Tuple[str, str, int]], 
    global_ctr: Optional[float] = None,
    min_impressions: int = 10) -> Dict[str, float]:
    """
    冷启动处理版：新物品使用全局CTR或默认值
    
    冷启动问题：新物品曝光次数少，CTR不稳定
    解决方案：
    1. 曝光数少于阈值时，使用全局平均CTR
    2. 或使用加权平均：新物品权重低，全局CTR权重高
    
    Args:
        logs: 日志列表
        global_ctr: 全局平均CTR（如果为None则自动计算）
        min_impressions: 最小曝光数阈值
        
    Returns:
        物品CTR字典
        
    Example:
        >>> logs = [
        ...     ('u1', 'i1', 1), ('u2', 'i1', 1), ('u3', 'i1', 0),  # i1: 2/3
        ...     ('u1', 'i2', 1),  # i2只有1次曝光（冷启动）
        ... ]
        >>> compute_item_ctr_with_coldstart(logs, min_impressions=2)
        {'i1': 0.667, 'i2': 0.5}  # i2使用全局CTR 2/4=0.5
    """
    if not logs:
        return {}
    
    # 统计
    item_stats = defaultdict(lambda: {'clicks': 0, 'impressions': 0})
    total_clicks = 0
    total_impressions = 0
    
    for user_id, item_id, is_click in logs:
        item_stats[item_id]['impressions'] += 1
        total_impressions += 1
        if is_click:
            item_stats[item_id]['clicks'] += 1
            total_clicks += 1
    
    # 计算全局CTR
    if global_ctr is None:
        global_ctr = total_clicks / total_impressions if total_impressions > 0 else 0.0
    
    # 计算每个物品的CTR（冷启动处理）
    item_ctr = {}
    for item_id, stats in item_stats.items():
        impressions = stats['impressions']
        clicks = stats['clicks']
        
        if impressions < min_impressions:
            # 冷启动物品：使用全局CTR
            item_ctr[item_id] = global_ctr
        else:
            # 成熟物品：使用实际CTR
            item_ctr[item_id] = clicks / impressions
    
    return item_ctr


def compute_item_ctr_smoothed(
    logs: List[Tuple[str, str, int]], 
    prior_weight: float = 10.0) -> Dict[str, float]:
    """
    贝叶斯平滑版：使用Beta-Binomial共轭先验避免小样本偏差
    
    问题：曝光数少的物品，CTR极端值（0.0或1.0）不可靠
    
    解决：贝叶斯推断 - Beta-Binomial模型
    
    数学原理：
    - 先验分布：CTR ~ Beta(α, β)
    - 似然函数：点击数 ~ Binomial(n, CTR)
    - 后验分布：CTR|数据 ~ Beta(α + clicks, β + (impressions - clicks))
    - 后验均值（贝叶斯估计）：
      E[CTR|数据] = (α + clicks) / (α + β + impressions)
    
    参数设置（关键！）：
    - 先计算全局CTR: p = total_clicks / total_impressions
    - 先验强度: w = prior_weight（控制平滑程度）
    - α = p * w（伪点击数）
    - β = (1-p) * w（伪未点击数）
    - 这样保证：α/(α+β) = p（先验期望 = 全局CTR）
    
    Args:
        logs: 日志列表
        prior_weight: 先验强度（伪曝光数）
                     - 可理解为"给每个物品额外加w次虚拟曝光"
                     - w越大：平滑越强，小样本物品越接近全局CTR
                     - w越小：平滑越弱，更相信实际数据
                     - 典型值: 5-50
                     - 建议: w ≈ 全局平均曝光数的 10%-50%
              
    Returns:
        平滑后的物品CTR字典
        
    Example:
        >>> logs = [
        ...     ('u1', 'i1', 1), ('u2', 'i1', 1), ('u3', 'i1', 1),  # i1: 3/3=1.0
        ...     ('u1', 'i2', 1),  # i2: 1/1=1.0 (小样本)
        ...     ('u1', 'i3', 0), ('u2', 'i3', 0), ('u3', 'i3', 0),  # i3: 0/3=0.0
        ... ]
        >>> result = compute_item_ctr_smoothed(logs, prior_weight=4.0)
        >>> # 全局CTR = 4/7 = 0.571
        >>> # α = 0.571 * 4 = 2.286, β = 0.429 * 4 = 1.714
        >>> # i1: (2.286 + 3) / (4 + 3) = 0.755
        >>> # i2: (2.286 + 1) / (4 + 1) = 0.657 (向全局0.571收缩)
        >>> # i3: (2.286 + 0) / (4 + 3) = 0.327 (向全局0.571收缩)
        
    与Laplace平滑的区别：
    - Laplace: 基于频率，CTR = (clicks + k) / (impressions + 2k)
    - 贝叶斯: 基于概率，先验期望自适应为全局CTR
    
    优势：
    - 小样本物品的CTR向**全局CTR**收缩（而非0.5）
    - 自动处理冷启动（新物品≈全局CTR）
    - 有概率解释：后验分布的均值
    - 只需调一个参数prior_weight
    """
    if not logs:
        return {}
    
    # 第一遍扫描：计算全局CTR
    item_stats = defaultdict(lambda: {'clicks': 0, 'impressions': 0})
    total_clicks = 0
    total_impressions = 0
    
    for user_id, item_id, is_click in logs:
        item_stats[item_id]['impressions'] += 1
        total_impressions += 1
        if is_click:
            item_stats[item_id]['clicks'] += 1
            total_clicks += 1
    
    # 计算全局CTR作为先验期望
    global_ctr = total_clicks / total_impressions if total_impressions > 0 else 0.0
    
    # 根据全局CTR和先验强度计算α、β
    alpha = global_ctr * prior_weight
    beta = (1 - global_ctr) * prior_weight
    
    # 贝叶斯平滑：Beta-Binomial后验均值
    item_ctr = {}
    for item_id, stats in item_stats.items():
        clicks = stats['clicks']
        impressions = stats['impressions']
        
        # 后验均值 = (α + clicks) / (α + β + impressions)
        #          = (global_ctr*w + clicks) / (w + impressions)
        smoothed_ctr = (alpha + clicks) / (alpha + beta + impressions)
        item_ctr[item_id] = smoothed_ctr
    
    return item_ctr


def compute_item_ctr_time_weighted(
    logs: List[Tuple[str, str, int, float]], 
    decay_factor: float = 0.95) -> Dict[str, float]:
    """
    时间加权版：近期数据权重更高
    
    应用场景：
    - 推荐系统中用户兴趣会变化
    - 物品质量/流行度会随时间变化
    - 近期数据更能反映当前状态
    
    加权方法：指数衰减
    weight(t) = decay_factor ^ (current_time - t)
    
    Args:
        logs: 日志列表 [(user_id, item_id, is_click, timestamp), ...]
              timestamp: Unix时间戳（秒）或相对时间
        decay_factor: 衰减因子 (0, 1]
                     - 0.9: 10条前的数据权重降为0.9^10 ≈ 0.35
                     - 0.95: 衰减较慢
                     - 0.99: 衰减很慢
                     
    Returns:
        时间加权CTR字典
        
    Example:
        >>> logs = [
        ...     ('u1', 'i1', 1, 1.0),  # 最早
        ...     ('u2', 'i1', 0, 2.0),
        ...     ('u3', 'i1', 1, 3.0),  # 最新
        ... ]
        >>> compute_item_ctr_time_weighted(logs, decay_factor=0.5)
        # 权重: 0.5^2=0.25, 0.5^1=0.5, 0.5^0=1.0
        # CTR = (1*0.25 + 0*0.5 + 1*1.0) / (0.25 + 0.5 + 1.0) = 0.714
    """
    if not logs:
        return {}
    
    # 找到最新时间（作为参考点）
    max_time = max(log[3] for log in logs)
    
    # 时间加权统计
    item_stats = defaultdict(lambda: {'weighted_clicks': 0.0, 'weighted_impressions': 0.0})
    
    for user_id, item_id, is_click, timestamp in logs:
        # 计算权重：越新权重越高
        time_diff = max_time - timestamp
        weight = decay_factor ** time_diff
        
        item_stats[item_id]['weighted_impressions'] += weight
        if is_click:
            item_stats[item_id]['weighted_clicks'] += weight
    
    # 计算加权CTR
    item_ctr = {}
    for item_id, stats in item_stats.items():
        weighted_impressions = stats['weighted_impressions']
        weighted_clicks = stats['weighted_clicks']
        
        if weighted_impressions > 0:
            item_ctr[item_id] = weighted_clicks / weighted_impressions
        else:
            item_ctr[item_id] = 0.0
    
    return item_ctr




# ==================== 面试追问与答案 ====================
"""
Q1: 为什么需要平滑CTR？
A1: 小样本问题
    - 新物品只有1次曝光，点击了CTR=100%不可靠
    - 贝叶斯平滑引入全局先验，让CTR更稳定
    - 类似于"给每个物品加α次虚拟曝光，其中α*p次点击"

Q2: alpha参数如何选择？
A2: 
    - α太小（如1）：平滑不够，小样本仍不稳定
    - α太大（如1000）：过度平滑，所有物品CTR趋同
    - 典型值：5-100
    - 实践：通过A/B测试或交叉验证选择
    - 经验：α ≈ 全局平均曝光数的10%-50%

Q3: 时间衰减因子如何选择？
A3:
    - decay=0.9: 每10条数据权重降到35%，衰减快（快时尚场景）
    - decay=0.95: 衰减中等（一般推荐）
    - decay=0.99: 衰减慢（长期稳定场景）
    - 也可以用半衰期：weight = 0.5^(days/half_life)

Q4: 如果要按时间窗口而不是衰减？
A4: 滑动窗口法
    def compute_ctr_window(logs, window_days=7):
        current_time = max(log[3] for log in logs)
        cutoff_time = current_time - window_days * 86400
        recent_logs = [log for log in logs if log[3] >= cutoff_time]
        return compute_item_ctr(recent_logs)

Q5: 如何处理多目标（点击、加购、购买）？
A5: 
    1. 分别计算：CTR、加购率、转化率
    2. 加权组合：score = w1*CTR + w2*add_cart_rate + w3*purchase_rate
    3. 多任务学习：用神经网络同时预测多个目标

Q6: 生产环境如何存储CTR？
A6:
    1. 在线计算：Redis存储点击数/曝光数，实时计算
    2. 离线批处理：每天/每小时跑一次，更新到数据库
    3. 混合：离线计算基础CTR，在线增量更新
    4. 缓存：热门物品CTR缓存到Redis，冷门物品查数据库

Q7: 如何处理点击位置偏差？
A7: 位置越靠前越容易被点击，需要位置去偏
    - 方法1：按位置分组计算CTR
    - 方法2：用逻辑回归建模 P(click|item,position)
    - 方法3：Inverse Propensity Score (IPS) 加权

复杂度总结：
- 基础版: O(n) 时间，O(m) 空间
- 平滑版: O(n) 时间（需要两遍扫描计算全局CTR）
- 时间加权: O(n*log(n)) 如果需要排序，否则O(n)
- 所有版本空间复杂度都是 O(m)，m是唯一物品数
"""


# 分层采样
def stratified_split(X: Tensor, y: Tensor, test_ratio: float) -> Tuple:
    """保持类别分布的划分"""
    pass

# 交叉特征
def create_interaction_features(X: Tensor) -> Tensor:
    pass

# 时间窗口特征
def rolling_window_features(data: Tensor, window_size: int) -> Tensor:
    pass

# 分块读取大文件
def load_large_csv_batches(file_path: str, batch_size: int):
    """Generator yielding batches"""
    pass

# 多进程数据加载
from torch.utils.data import DataLoader, Dataset


# ==================== 滚动CTR（过去N天点击率）====================

def rolling_ctr_basic(logs: List[Tuple[float, int]], 
                      window_days: int) -> List[float]:
    """
    基础版：计算每个时间点过去N天的CTR
    
    应用场景：
    - 监控CTR随时间的变化趋势
    - 检测异常波动（突然下降/上升）
    - A/B测试中的时序分析
    
    Args:
        logs: 日志列表 [(timestamp, is_click), ...]
              timestamp: Unix时间戳（秒）
              is_click: 1表示点击，0表示曝光
        window_days: 时间窗口大小（天）
        
    Returns:
        每个日志对应的滚动CTR列表
        
    Example:
        >>> logs = [
        ...     (0.0, 1),      # 第0天，点击
        ...     (1.0, 0),      # 第1天，未点击
        ...     (2.0, 1),      # 第2天，点击
        ...     (3.0, 1),      # 第3天，点击
        ... ]
        >>> rolling_ctr_basic(logs, window_days=2)
        [1.0, 0.5, 0.5, 0.667]  # 每个位置看过去2天的CTR
        
    时间复杂度: O(n²) - 每个点都要往前扫描窗口
    空间复杂度: O(n)
    """
    if not logs:
        return []
    
    result = []
    window_seconds = window_days * 86400  # 转换为秒
    
    for i, (current_time, _) in enumerate(logs):
        # 找到窗口起始时间
        window_start = current_time - window_seconds
        
        # 统计窗口内的点击和曝光
        clicks = 0
        impressions = 0
        
        for j in range(i + 1):  # 包含当前点
            timestamp, is_click = logs[j]
            
            if timestamp >= window_start and timestamp <= current_time:
                impressions += 1
                if is_click:
                    clicks += 1
        
        # 计算CTR
        ctr = clicks / impressions if impressions > 0 else 0.0
        result.append(ctr)
    
    return result


def rolling_ctr_optimized(logs: List[Tuple[float, int]], 
                         window_days: int) -> List[float]:
    """
    优化版：使用滑动窗口 + 双指针
    
    核心优化：
    - 双指针维护窗口边界：left指针追踪窗口左边界
    - 增量更新：窗口右移时，只需移除过期数据、添加新数据
    - 避免重复计算
    
    Args:
        logs: 日志列表 [(timestamp, is_click), ...]
              **必须按时间戳升序排列**
        window_days: 时间窗口大小（天）
        
    Returns:
        每个日志对应的滚动CTR列表
        
    Example:
        >>> logs = [
        ...     (100.0, 1), (200.0, 0), (300.0, 1), (400.0, 1)
        ... ]
        >>> rolling_ctr_optimized(logs, window_days=1)
        # 假设1天=86400秒，每个点看过去1天的CTR
        
    时间复杂度: O(n) - 每个元素最多进出窗口一次
    空间复杂度: O(n)
    """
    if not logs:
        return []
    
    # 确保日志按时间排序（面试中需要询问或验证）
    # logs = sorted(logs, key=lambda x: x[0])  # 如果未排序
    
    result = []
    window_seconds = window_days * 86400
    
    left = 0  # 窗口左边界指针
    clicks = 0
    impressions = 0
    
    for right in range(len(logs)):
        current_time = logs[right][0]
        window_start = current_time - window_seconds
        
        # 移除窗口左边界之前的数据
        while left < right and logs[left][0] < window_start:
            if logs[left][1]:
                clicks -= 1
            impressions -= 1
            left += 1
        
        # 添加当前数据到窗口
        if logs[right][1]:
            clicks += 1
        impressions += 1
        
        # 计算当前窗口的CTR
        ctr = clicks / impressions if impressions > 0 else 0.0
        result.append(ctr)
    
    return result


def rolling_ctr_with_smoothing(logs: List[Tuple[float, int]], 
                               window_days: int,
                               prior_weight: float = 5.0) -> List[float]:
    """
    生产级版本：滑动窗口 + 贝叶斯平滑
    
    实际问题：
    1. 窗口初期数据少，CTR不稳定（第1天只有几个样本）
    2. 流量低的时段，窗口内样本也少
    
    解决方案：
    - 使用贝叶斯平滑（参考compute_item_ctr_smoothed）
    - 全局CTR作为先验
    
    Args:
        logs: 日志列表 [(timestamp, is_click), ...]
        window_days: 时间窗口大小（天）
        prior_weight: 先验强度（贝叶斯平滑参数）
        
    Returns:
        每个日志对应的平滑后滚动CTR列表
        
    时间复杂度: O(n)
    空间复杂度: O(n)
    """
    if not logs:
        return []
    
    # 计算全局CTR作为先验
    total_clicks = sum(is_click for _, is_click in logs)
    total_impressions = len(logs)
    global_ctr = total_clicks / total_impressions if total_impressions > 0 else 0.0
    
    # 贝叶斯参数
    alpha = global_ctr * prior_weight
    beta = (1 - global_ctr) * prior_weight
    
    result = []
    window_seconds = window_days * 86400
    
    left = 0
    clicks = 0
    impressions = 0
    
    for right in range(len(logs)):
        current_time = logs[right][0]
        window_start = current_time - window_seconds
        
        # 滑动窗口
        while left < right and logs[left][0] < window_start:
            if logs[left][1]:
                clicks -= 1
            impressions -= 1
            left += 1
        
        if logs[right][1]:
            clicks += 1
        impressions += 1
        
        # 贝叶斯平滑CTR
        smoothed_ctr = (alpha + clicks) / (alpha + beta + impressions)
        result.append(smoothed_ctr)
    
    return result


def rolling_ctr_multi_window(logs: List[Tuple[float, int]], 
                             windows: List[int]) -> Dict[int, List[float]]:
    """
    多窗口版本：同时计算多个时间窗口的CTR
    
    应用场景：
    - 对比短期趋势（7天）vs 长期趋势（30天）
    - 检测趋势变化：如果7天CTR远低于30天CTR，说明近期下降
    
    Args:
        logs: 日志列表 [(timestamp, is_click), ...]
        windows: 窗口大小列表（天），如 [1, 7, 14, 30]
        
    Returns:
        字典 {window_days: [ctr_values]}
        
    Example:
        >>> logs = [(i*86400, i%2) for i in range(100)]  # 100天数据
        >>> result = rolling_ctr_multi_window(logs, windows=[7, 30])
        >>> result[7]   # 7天滚动CTR
        >>> result[30]  # 30天滚动CTR
        
    时间复杂度: O(n * k) 其中k是窗口数量
    空间复杂度: O(n * k)
    
    优化建议：如果k很大，可以用线段树或Fenwick树优化到O(n*log(n))
    """
    if not logs or not windows:
        return {}
    
    result = {}
    
    for window_days in windows:
        result[window_days] = rolling_ctr_optimized(logs, window_days)
    
    return result


def rolling_ctr_streaming(window_days: int, prior_weight: float = 5.0):
    """
    流式处理版本：在线实时计算滚动CTR
    
    应用场景：
    - 实时监控系统
    - 每来一条新日志立即更新CTR
    - 不需要预先加载所有数据
    
    用法：
        >>> tracker = rolling_ctr_streaming(window_days=7)
        >>> ctr1 = tracker.add_log(timestamp1, is_click1)
        >>> ctr2 = tracker.add_log(timestamp2, is_click2)
        >>> # 实时获取最新的7天CTR
        
    返回：
        RollingCTRTracker对象
    """
    from collections import deque
    
    class RollingCTRTracker:
        def __init__(self, window_days: int, prior_weight: float):
            self.window_seconds = window_days * 86400
            self.prior_weight = prior_weight
            
            # 使用双端队列存储窗口内的日志
            self.window = deque()  # [(timestamp, is_click), ...]
            
            # 窗口统计
            self.clicks = 0
            self.impressions = 0
            
            # 全局统计（用于贝叶斯先验）
            self.total_clicks = 0
            self.total_impressions = 0
        
        def add_log(self, timestamp: float, is_click: int) -> float:
            """
            添加一条新日志，返回当前滚动CTR
            
            Args:
                timestamp: 时间戳
                is_click: 1表示点击，0表示曝光
                
            Returns:
                当前窗口的平滑CTR
            """
            # 更新全局统计
            self.total_impressions += 1
            if is_click:
                self.total_clicks += 1
            
            # 计算全局CTR（先验）
            global_ctr = self.total_clicks / self.total_impressions
            alpha = global_ctr * self.prior_weight
            beta = (1 - global_ctr) * self.prior_weight
            
            # 移除过期数据
            window_start = timestamp - self.window_seconds
            while self.window and self.window[0][0] < window_start:
                old_time, old_click = self.window.popleft()
                self.impressions -= 1
                if old_click:
                    self.clicks -= 1
            
            # 添加新数据
            self.window.append((timestamp, is_click))
            self.impressions += 1
            if is_click:
                self.clicks += 1
            
            # 计算平滑CTR
            smoothed_ctr = (alpha + self.clicks) / (alpha + beta + self.impressions)
            return smoothed_ctr
        
        def get_current_ctr(self) -> float:
            """获取当前窗口的CTR（不添加新数据）"""
            if self.total_impressions == 0:
                return 0.0
            
            global_ctr = self.total_clicks / self.total_impressions
            alpha = global_ctr * self.prior_weight
            beta = (1 - global_ctr) * self.prior_weight
            
            return (alpha + self.clicks) / (alpha + beta + self.impressions)
    
    return RollingCTRTracker(window_days, prior_weight)


# ==================== 面试追问与答案 ====================
"""
Q1: 如果日志没有按时间排序怎么办？
A1: 
    方法1: 预处理排序 - O(n*log(n))
    方法2: 使用有序数据结构（如sortedcontainers.SortedList）边插入边排序
    方法3: 流式场景可以容忍小范围乱序，使用乱序缓冲区

Q2: 如果数据量太大内存放不下？
A2: 分块处理
    1. 按时间分区（如按天分区）
    2. 每次只加载需要的分区到内存
    3. 对于每个查询点，只加载其窗口覆盖的分区
    4. 使用数据库或时序数据库（如InfluxDB）

Q3: 如何处理时区问题？
A3:
    1. 统一使用UTC时间戳
    2. 如果需要按"自然日"计算（如每天0点重置），需要考虑时区
    3. 可以传入timezone参数，先转换再计算

Q4: 双指针为什么能优化？
A4: 避免重复计算
    - 暴力法：每个点都重新扫描窗口 - O(n*w)
    - 双指针：每个元素最多进入窗口1次、离开窗口1次 - O(n)
    - 关键：窗口右移时，只有边界变化，中间数据复用

Q5: 如果需要按小时/分钟粒度聚合？
A5: 时间桶聚合
    def rolling_ctr_bucketed(logs, window_days, bucket_size='1h'):
        # 先按bucket_size聚合（如每小时）
        # 然后在聚合后的数据上计算滚动CTR
        # 减少数据点数量，提高效率

Q6: 如何检测CTR异常？
A6: 统计方法
    1. 置信区间：计算CTR的标准误差，超过3σ为异常
    2. 环比检测：当前窗口vs前一窗口，变化超过阈值
    3. 同比检测：本周vs上周同时段
    4. 移动平均：CTR偏离移动平均线超过阈值

Q7: 生产环境如何实现？
A7: 架构方案
    1. 实时流：Flink/Spark Streaming处理日志流
    2. 状态管理：用滑动窗口算子（tumbling/sliding window）
    3. 存储：时序数据库存储历史CTR曲线
    4. 监控：Grafana可视化 + 告警规则

时间复杂度总结：
- 基础版: O(n²) - 每个点扫描整个窗口
- 优化版: O(n) - 双指针，每个元素只进出一次
- 多窗口: O(n*k) - k个窗口各计算一次
- 流式版: 单次add_log为O(1)均摊，O(w)最坏（w是窗口大小）

空间复杂度：
- 批处理: O(n) 存储结果
- 流式处理: O(w) 只需存储窗口内数据
"""


# ==================== 负采样（Negative Sampling） ====================

def negative_sampling(pos_pairs: List[Tuple], num_negatives: int) -> List[Tuple]:
    """
    基础版负采样：为每个正样本生成负样本
    
    Args:
        pos_pairs: 正样本对列表 [(user, item), ...]
        num_negatives: 每个正样本生成的负样本数量
        
    Returns:
        负样本对列表
        
    时间复杂度: O(m * num_negatives * avg_rejection) 
                其中 m 是正样本数，avg_rejection 是平均拒绝采样次数
    问题: 当正样本密度高时，拒绝采样效率低
    """
    import random
    
    if not pos_pairs:
        return []
    
    users = list(set([u for u, _ in pos_pairs]))
    items = list(set([i for _, i in pos_pairs]))
    pos_set = set(pos_pairs)
    
    neg_pairs = []
    for u, _ in pos_pairs:
        for _ in range(num_negatives):
            # 拒绝采样：不断随机采样直到找到负样本
            while True:
                neg_item = random.choice(items)
                if (u, neg_item) not in pos_set:
                    neg_pairs.append((u, neg_item))
                    break
    
    return neg_pairs


def negative_sampling_optimized(pos_pairs: List[Tuple[str, str]], 
                                num_neg_per_pos: int,
                                sampling_strategy: str = "uniform") -> List[Tuple[str, str]]:
    """
    优化版负采样：避免重复采样、支持流行度采样
    
    优化点：
    1. 用集合快速判断是否为正样本 - O(1)查找
    2. 预先为每个用户构建候选负样本池 - 避免重复拒绝采样
    3. 支持按流行度采样 - 更真实的负样本分布
    
    Args:
        pos_pairs: 正样本对列表 [(user_id, item_id), ...]
        num_neg_per_pos: 每个正样本生成的负样本数量
        sampling_strategy: 采样策略
            - "uniform": 均匀采样（所有负样本概率相同）
            - "popularity": 按物品流行度采样（热门物品更可能被采样）
            - "popularity_corrected": 流行度修正（降低热门物品权重）
            
    Returns:
        负样本对列表 [(user_id, item_id), ...]
        
    Example:
        >>> pos = [('u1', 'i1'), ('u1', 'i2'), ('u2', 'i2'), ('u2', 'i3')]
        >>> neg = negative_sampling_optimized(pos, num_neg_per_pos=2)
        >>> len(neg) == 8  # 4个正样本 × 2 = 8个负样本
        True
        
    时间复杂度: O(m + u*k) 其中m是正样本数，u是用户数，k是候选池大小
    空间复杂度: O(m + u*k)
    """
    import random
    from collections import defaultdict, Counter
    
    if not pos_pairs or num_neg_per_pos <= 0:
        return []
    
    # 步骤1: 构建数据结构
    user_pos_items = defaultdict(set)  # {user: {正样本物品集合}}
    all_items = set()
    
    for user, item in pos_pairs:
        user_pos_items[user].add(item)
        all_items.add(item)
    
    all_items_list = list(all_items)
    
    # 步骤2: 根据策略准备采样权重
    if sampling_strategy == "uniform":
        # 均匀采样：所有物品权重相同
        sampling_weights = None
        
    elif sampling_strategy == "popularity":
        # 流行度采样：按物品出现频率
        item_freq = Counter([item for _, item in pos_pairs])
        sampling_weights = [item_freq.get(item, 1) for item in all_items_list]
        
    elif sampling_strategy == "popularity_corrected":
        # 流行度修正：降低热门物品权重（防止样本不平衡）
        # 使用平方根修正: weight = sqrt(freq)
        item_freq = Counter([item for _, item in pos_pairs])
        sampling_weights = [item_freq.get(item, 1) ** 0.75 for item in all_items_list]
        
    else:
        raise ValueError(f"Unknown sampling strategy: {sampling_strategy}")
    
    # 步骤3: 为每个正样本生成负样本
    neg_pairs = []
    
    for user, pos_item in pos_pairs:
        pos_items = user_pos_items[user]
        
        # 计算该用户的候选负样本数量
        num_candidates = len(all_items) - len(pos_items)
        
        if num_candidates <= 0:
            # 该用户已交互过所有物品，无法生成负样本
            continue
        
        # 实际生成的负样本数量（不超过候选数量）
        actual_num_neg = min(num_neg_per_pos, num_candidates)
        
        # 高效采样：预先构建候选池
        if num_candidates < num_neg_per_pos * 2:
            # 候选池较小：直接构建所有候选负样本，然后随机选择
            candidates = [item for item in all_items_list if item not in pos_items]
            sampled_items = random.sample(candidates, actual_num_neg)
        else:
            # 候选池较大：使用拒绝采样，但限制最大尝试次数
            sampled_items = []
            max_attempts = actual_num_neg * 10  # 最多尝试10倍
            attempts = 0
            
            while len(sampled_items) < actual_num_neg and attempts < max_attempts:
                # 根据权重采样
                if sampling_weights:
                    neg_item = random.choices(all_items_list, weights=sampling_weights, k=1)[0]
                else:
                    neg_item = random.choice(all_items_list)
                
                if neg_item not in pos_items and neg_item not in sampled_items:
                    sampled_items.append(neg_item)
                
                attempts += 1
        
        # 添加到结果
        for neg_item in sampled_items:
            neg_pairs.append((user, neg_item))
    
    return neg_pairs


def negative_sampling_batch(pos_pairs: List[Tuple[str, str]], 
                           num_neg_per_pos: int,
                           batch_size: int = 1000) -> List[Tuple[str, str]]:
    """
    批量负采样：适合大规模数据
    
    当数据量很大时，分批处理可以：
    1. 降低内存占用
    2. 提高缓存命中率
    3. 支持并行处理
    
    Args:
        pos_pairs: 正样本对列表
        num_neg_per_pos: 每个正样本的负样本数
        batch_size: 每批处理的正样本数量
        
    Returns:
        负样本对列表
    """
    import random
    from collections import defaultdict
    
    if not pos_pairs or num_neg_per_pos <= 0:
        return []
    
    # 全局统计（只计算一次）
    user_pos_items = defaultdict(set)
    all_items = set()
    
    for user, item in pos_pairs:
        user_pos_items[user].add(item)
        all_items.add(item)
    
    all_items_list = list(all_items)
    
    # 分批处理
    neg_pairs = []
    for i in range(0, len(pos_pairs), batch_size):
        batch = pos_pairs[i:i + batch_size]
        
        for user, _ in batch:
            pos_items = user_pos_items[user]
            candidates = [item for item in all_items_list if item not in pos_items]
            
            if not candidates:
                continue
            
            actual_num_neg = min(num_neg_per_pos, len(candidates))
            sampled_items = random.sample(candidates, actual_num_neg)
            
            for neg_item in sampled_items:
                neg_pairs.append((user, neg_item))
    
    return neg_pairs


# ==================== 面试追问与答案 ====================
"""
Q1: 为什么需要负采样？
A1: 在推荐系统、协同过滤等任务中：
    - 只有正样本（用户点击/购买的物品）
    - 需要负样本来训练"不喜欢"的信号
    - 否则模型会预测所有物品都是正例
    - 负采样是隐式反馈场景的关键技术

Q2: 如何选择负采样比例？
A2: 典型值 1:1 到 1:10
    - 1:1 - 平衡，适合数据量小
    - 1:5 - 常用，效果和效率平衡
    - 1:10+ - 数据量大时，需要更多负例提高泛化
    - 过多负样本会导致训练时间长、类别不平衡

Q3: 均匀采样 vs 流行度采样，选哪个？
A3: 
    - 均匀采样：简单，但不真实（冷门物品被过度采样）
    - 流行度采样：更真实，热门物品更可能被看到但未点击
    - 推荐：流行度修正（popularity_corrected）平衡两者
    - 实际中要A/B测试验证

Q4: 大规模场景（亿级用户×物品）如何优化？
A4: 
    1. 分布式采样：每台机器处理部分用户
    2. 预计算候选池：为每个用户维护负样本候选（定期更新）
    3. 在线采样：训练时动态采样，避免存储所有负样本
    4. 近似算法：不完全随机，使用哈希等快速方法

Q5: 如何避免假负样本（用户其实喜欢但未交互）？
A5:
    1. Hard negative mining：选择模型预测分数高但未交互的物品
    2. 时间窗口：只在近期未交互的物品中采样
    3. 多样性采样：确保负样本覆盖不同类别
    4. 后验修正：用用户后续行为验证并更新

Q6: 代码中的 max_attempts 为什么设为 10 倍？
A6:
    - 防止无限循环（当候选很少时）
    - 10倍是经验值：拒绝率 < 90% 时效率可接受
    - 超过限制说明正样本密度太高，应切换策略

时间复杂度对比：
- 基础版本: O(m * k * r) r是平均拒绝次数，可能很大
- 优化版本: O(m + n) 预计算候选池
- 批量版本: O(m + n) + 分批I/O优势
"""


def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    """
    计算两个向量的余弦相似度
    
    公式: cos(θ) = (A·B) / (||A|| * ||B||)
    
    Args:
        vec1: 向量1
        vec2: 向量2
        
    Returns:
        余弦相似度，范围 [-1, 1]，1表示完全相同，-1表示完全相反
        
    时间复杂度: O(d) 其中d是向量维度
    """
    if len(vec1) != len(vec2):
        raise ValueError("Vectors must have the same dimension")
    
    # 计算点积
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    
    # 计算范数（向量长度）
    norm1 = sum(a * a for a in vec1) ** 0.5
    norm2 = sum(b * b for b in vec2) ** 0.5
    
    # 避免除零
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return dot_product / (norm1 * norm2)


def find_similar_users(user_vectors: Dict[str, List[float]], 
                       target_user: str, 
                       k: int) -> List[str]:
    """
    找到与目标用户最相似的K个用户（基于余弦相似度）
    
    Args:
        user_vectors: 用户ID到向量的映射 {user_id: [特征1, 特征2, ...]}
        target_user: 目标用户ID
        k: 返回最相似的用户数量
        
    Returns:
        最相似的K个用户ID列表，按相似度从高到低排序
        
    Example:
        >>> users = {
        ...     'u1': [1.0, 2.0, 3.0],
        ...     'u2': [1.1, 2.1, 3.0],  # 与u1很相似
        ...     'u3': [10.0, 0.0, 0.0]  # 与u1不同
        ... }
        >>> find_similar_users(users, 'u1', k=2)
        ['u2', 'u3']
    
    时间复杂度: O(n*d + n*log(n)) 
                其中n是用户数，d是向量维度
    空间复杂度: O(n)
    """
    if target_user not in user_vectors:
        raise ValueError(f"Target user {target_user} not found")
    
    if k <= 0:
        return []
    
    target_vec = user_vectors[target_user]
    similarities = []
    
    # 计算目标用户与所有其他用户的相似度
    for user_id, vec in user_vectors.items():
        # 跳过目标用户自己
        if user_id == target_user:
            continue
        
        sim = cosine_similarity(target_vec, vec)
        similarities.append((sim, user_id))
    
    # 按相似度降序排序，取前K个
    similarities.sort(reverse=True, key=lambda x: x[0])
    
    # 返回用户ID列表
    return [user_id for _, user_id in similarities[:k]]


def find_similar_users_heap(user_vectors: Dict[str, List[float]], 
                            target_user: str, 
                            k: int) -> List[str]:
    """
    使用堆优化的K最相似用户查找（适合K远小于用户总数的情况）
    
    优势: 当K << n时，空间复杂度从O(n)降到O(k)
    
    Args:
        user_vectors: 用户ID到向量的映射
        target_user: 目标用户ID
        k: 返回最相似的用户数量
        
    Returns:
        最相似的K个用户ID列表，按相似度从高到低排序
    
    时间复杂度: O(n*d + n*log(k)) - 维护大小为k的最小堆
    空间复杂度: O(k)
    """
    if target_user not in user_vectors:
        raise ValueError(f"Target user {target_user} not found")
    
    if k <= 0:
        return []
    
    target_vec = user_vectors[target_user]
    
    # 最小堆：存储 (相似度, 用户ID)
    # Python的heapq是最小堆，所以我们直接用相似度作为key
    min_heap = []
    
    for user_id, vec in user_vectors.items():
        if user_id == target_user:
            continue
        
        sim = cosine_similarity(target_vec, vec)
        
        if len(min_heap) < k:
            # 堆未满，直接加入
            heapq.heappush(min_heap, (sim, user_id))
        elif sim > min_heap[0][0]:
            # 当前相似度大于堆顶（最小值），替换
            heapq.heapreplace(min_heap, (sim, user_id))
    
    # 从堆中取出所有元素并按相似度降序排序
    results = sorted(min_heap, reverse=True, key=lambda x: x[0])
    return [user_id for _, user_id in results]


def cosine_similarity_sparse(vec1: Dict[int, float], 
                             vec2: Dict[int, float]) -> float:
    """
    计算稀疏向量的余弦相似度
    
    稀疏向量表示: {索引: 值} 字典，只存储非零元素
    例如: {0: 1.5, 100: 2.3, 1000: 3.1} 表示大部分位置为0的高维向量
    
    Args:
        vec1: 稀疏向量1 (字典形式)
        vec2: 稀疏向量2 (字典形式)
        
    Returns:
        余弦相似度
        
    时间复杂度: O(min(|vec1|, |vec2|)) - 只计算共同的非零项
    """
    # 只计算两个向量都非零的维度
    common_dims = set(vec1.keys()) & set(vec2.keys())
    
    if not common_dims:
        return 0.0
    
    # 点积：只计算公共维度
    dot_product = sum(vec1[dim] * vec2[dim] for dim in common_dims)
    
    # 范数：需要计算所有非零维度
    norm1 = sum(val * val for val in vec1.values()) ** 0.5
    norm2 = sum(val * val for val in vec2.values()) ** 0.5
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return dot_product / (norm1 * norm2)


def find_similar_users_sparse(user_vectors: Dict[str, Dict[int, float]], 
                              target_user: str, 
                              k: int) -> List[str]:
    """
    稀疏向量版本的K最相似用户查找
    
    适用场景:
    - 高维向量（如100万维的用户特征）
    - 稀疏数据（如每个用户只有几百个非零特征）
    - 推荐系统中的物品embedding、用户行为向量等
    
    Args:
        user_vectors: 用户ID到稀疏向量的映射 {user_id: {维度: 值}}
        target_user: 目标用户ID
        k: 返回最相似的用户数量
        
    Returns:
        最相似的K个用户ID列表
        
    Example:
        >>> users = {
        ...     'u1': {0: 1.0, 5: 2.0, 100: 3.0},     # 只有3个非零特征
        ...     'u2': {0: 1.1, 5: 2.1, 100: 3.0},     # 与u1重叠度高
        ...     'u3': {200: 10.0, 300: 5.0}           # 与u1无交集
        ... }
        >>> find_similar_users_sparse(users, 'u1', k=2)
        ['u2', 'u3']
    
    时间复杂度: O(n*s + n*log(k)) 
                其中s是平均非零元素个数
    """
    if target_user not in user_vectors:
        raise ValueError(f"Target user {target_user} not found")
    
    if k <= 0:
        return []
    
    target_vec = user_vectors[target_user]
    min_heap = []
    
    for user_id, vec in user_vectors.items():
        if user_id == target_user:
            continue
        
        sim = cosine_similarity_sparse(target_vec, vec)
        
        if len(min_heap) < k:
            heapq.heappush(min_heap, (sim, user_id))
        elif sim > min_heap[0][0]:
            heapq.heapreplace(min_heap, (sim, user_id))
    
    results = sorted(min_heap, reverse=True, key=lambda x: x[0])
    return [user_id for _, user_id in results]


# ==================== 优化讨论 ====================
"""
面试追问与答案：

Q1: 如果有100万个用户，如何优化？
A1: 近似最近邻算法
    1. LSH (Locality Sensitive Hashing)
       - 将相似向量映射到相同的哈希桶
       - 只在候选桶内搜索，减少计算量
       
    2. FAISS (Facebook AI Similarity Search)
       - 使用量化、索引等技术
       - GPU加速
       
    3. 分治策略
       - 聚类：先用KMeans将用户分成簇
       - 查询时只在同簇内搜索
    
    4. 向量降维
       - PCA/SVD降低维度
       - 减少计算开销

Q2: 如果数据是流式的，实时更新怎么办？
A2: 增量更新策略
    1. 维护在线索引（如LSH索引）
    2. 批量更新：攒够一批新数据再重建索引
    3. 使用可更新的数据结构（如KD树的变种）

Q3: 如何处理冷启动（新用户）？
A3: 
    1. 基于内容的相似度（用户profile特征）
    2. 使用默认的流行用户作为推荐
    3. 快速学习：前几次交互后立即更新向量

Q4: 相似度计算有哪些其他选择？
A4:
    1. 欧氏距离：适合稠密、标准化的向量
    2. Jaccard相似度：适合集合类数据（用户看过的物品）
    3. 皮尔逊相关系数：适合评分数据
    4. 点积：已归一化的向量可直接用点积
"""





def run_length_encode(x):
    """
    对向量进行游程编码（Run-Length Encoding）
    
    将连续相同的值压缩为 (起始索引, 结束索引, 值) 的三元组
    
    Args:
        x (list): 输入向量
        
    Returns:
        list: 游程编码列表，每个元素为 (start, end, value)
              其中 start 是起始索引（包含），end 是结束索引（不包含）
    
    Example:
        >>> x = [1, 1, 1, 6, 6, 3, 3, 3]
        >>> run_length_encode(x)
        [(0, 3, 1), (3, 5, 6), (5, 8, 3)]
        
    时间复杂度：O(n)
    """
    if not x:
        return []
    
    runs = []
    start_idx = 0
    current_val = x[0]
    
    for i in range(1, len(x)):
        # 如果当前值与前一个值不同，结束当前游程
        if x[i] != current_val:
            runs.append((start_idx, i, current_val))
            start_idx = i
            current_val = x[i]
    
    # 添加最后一个游程
    runs.append((start_idx, len(x), current_val))
    
    return runs


def dot_product_rle(x, y):
    """
    使用游程编码（RLE）+ 区间对齐计算点积
    
    适用于有大量**连续重复值**的向量。
    核心思想：先压缩向量为游程表示，然后通过双指针找区间重叠并计算点积。
    
    Args:
        x (list): 第一个向量
        y (list): 第二个向量，长度必须与 x 相同
        
    Returns:
        int/float: 点积结果
    
    Example:
        >>> x = [1, 1, 1, 1, 6, 6, 6, 6, 3, 3, 3, 2, 2, 1, 1]
        >>> y = [2, 2, 3, 3, 3, 3, 3, 3, 2, 2, 1, 1, 3, 3, 3]
        >>> dot_product_rle(x, y)
        111
        
    时间复杂度：O(n + u_x + u_y) 
                其中 n 是向量长度，u_x 和 u_y 是游程段数
    适用场景：连续重复段多的数据（图像行程、时序数据等）
    """
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")
    
    # 步骤1：游程编码
    x_runs = run_length_encode(x)
    y_runs = run_length_encode(y)
    
    # 步骤2：双指针扫描，计算重叠区间的点积
    dot = 0
    i, j = 0, 0  # x_runs 和 y_runs 的指针
    
    while i < len(x_runs) and j < len(y_runs):
        x_start, x_end, x_val = x_runs[i]
        y_start, y_end, y_val = y_runs[j]
        
        # 找到两个区间的重叠部分
        overlap_start = max(x_start, y_start)
        overlap_end = min(x_end, y_end)
        
        if overlap_start < overlap_end:
            # 有重叠：计算重叠长度并累加点积
            overlap_len = overlap_end - overlap_start
            dot += overlap_len * x_val * y_val
        
        # 移动指针：哪个区间先结束就移动哪个
        if x_end <= y_end:
            i += 1
        else:
            j += 1
    
    return dot