"""
动态权重更新器（NumPy 版本）
基于 KL 散度的模型权重自适应调整
"""
import numpy as np
from typing import Tuple


def kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    计算逐元素 KL(p || q)，在最后一个维度上 sum。
    支持 p, q 形状为 (..., V)，返回形状为 (...,)

    Args:
        p, q: 概率分布，最后一维为 vocab 维
        eps:  防止 log(0)

    Returns:
        KL(p || q)，形状为 p[..., 0] 的 shape
    """
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    return np.sum(p * (np.log(p) - np.log(q)), axis=-1)


def project_to_simplex(z: np.ndarray) -> np.ndarray:
    """
    将向量 z 投影到概率单纯形:
        Δ = { α | α_i >= 0, sum_i α_i = 1 }

    实现：
      1. 降序排序
      2. 求阈值 tau
      3. α_i = max(z_i - tau, 0)

    Args:
        z: 一维向量，形状 (N,)

    Returns:
        α: 形状 (N,)
    """
    z = z.astype(float)
    N = z.shape[0]
    # 1. 排序（降序）
    z_sorted = np.sort(z)[::-1]
    # 2. 前缀和
    z_cumsum = np.cumsum(z_sorted)
    # 3. 找 rho
    k = np.arange(1, N + 1)
    t = (z_cumsum - 1.0) / k
    cond = z_sorted - t > 0
    if not np.any(cond):
        # 理论上几乎不会发生，但做个兜底
        tau = t[-1]
    else:
        rho = np.where(cond)[0][-1]
        tau = t[rho]
    # 4. 投影
    alpha = np.maximum(z - tau, 0.0)
    # 数值误差修正一下
    s = alpha.sum()
    if s <= 0:
        # 退化情况：全部为 0，则退回均匀分布
        alpha = np.ones_like(alpha) / len(alpha)
    else:
        alpha /= s
    return alpha


class EntropicKLWeightUpdaterNP:
    """带 entropy 正则 + EMA 的 KL-based 权重更新器"""
    
    def __init__(self, tau: float = 0.5, rho: float = 0.1, num_models: int = 2):
        """
        Args:
            tau: 温度 τ，越小越偏向"只选"一两个模型
            rho: EMA 步长，越大越相信当前 batch 的估计
            num_models: 模型数量
        """
        self.tau = float(tau)
        self.rho = float(rho)
        self.num_models = num_models
        # 初始权重设为均匀分布
        self.alpha = np.ones(num_models) / num_models

    def compute_batch_kl(self, alpha: np.ndarray, p: np.ndarray) -> np.ndarray:
        """
        计算每个模型在当前 batch 上 KL(p_i || P_alpha) 的平均值。

        Args:
            alpha: 权重向量，形状 (N,)
            p:     概率分布，形状 (N, B, V)

        Returns:
            kls_mean: 每个模型的 KL 平均值，形状 (N,)
        """
        N, B, V = p.shape

        # P_alpha(b, v) = sum_i α_i p_i(b, v)
        # 先扩展 alpha: (N,) -> (N, 1, 1)
        alpha_expanded = alpha.reshape(N, 1, 1)
        P_alpha = np.sum(alpha_expanded * p, axis=0)  # (B, V)

        # 广播成 (N, B, V)
        P_alpha_broadcast = np.broadcast_to(P_alpha, (N, B, V))
        kls = kl_divergence(p, P_alpha_broadcast)  # (N, B)

        kls_mean = np.mean(kls, axis=1)  # (N,)
        return kls_mean

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        x_max = np.max(x)
        e = np.exp(x - x_max)
        return e / np.sum(e)

    def update(self, p: np.ndarray) -> np.ndarray:
        """
        带 entropy 正则的 KL-based + EMA 权重更新。

        Args:
            p: 当前 batch 的分布，形状 (N, B, V)

        Returns:
            new_alpha: 更新后的权重，形状 (N,)
        """
        N, B, V = p.shape
        assert N == self.num_models, f"p.shape[0]={N} must equal num_models={self.num_models}"
        
        alpha = self.alpha.astype(float)
        # 1. 计算 KL(p_i || P_alpha) 平均值
        kls = self.compute_batch_kl(alpha, p)  # (N,)

        # 2. softmax(-KL / τ) 得到瞬时权重
        logits = -kls / self.tau
        alpha_instant = self._softmax(logits)

        # 3. EMA 更新
        new_alpha = (1.0 - self.rho) * alpha + self.rho * alpha_instant

        # 4. 修正数值误差：截断+归一化
        new_alpha = np.maximum(new_alpha, 0.0)
        s = new_alpha.sum()
        if s <= 0:
            new_alpha = np.ones_like(new_alpha) / len(new_alpha)
        else:
            new_alpha /= s

        self.alpha = new_alpha
        return new_alpha

    def get_alpha(self) -> np.ndarray:
        """获取当前权重"""
        return self.alpha.copy()


class PlainKLWeightUpdaterNP:
    """无正则 + simplex 投影的稀疏版本权重更新器"""
    
    def __init__(self, lr: float = 0.1, num_models: int = 2):
        """
        Args:
            lr: 学习率 η
            num_models: 模型数量
        """
        self.lr = float(lr)
        self.num_models = num_models
        # 初始权重设为均匀分布
        self.alpha = np.ones(num_models) / num_models

    def compute_batch_kl(self, alpha: np.ndarray, p: np.ndarray) -> np.ndarray:
        """
        计算每个模型 KL(p_i || P_alpha) 在 batch 上的平均值。

        Args:
            alpha: 权重向量，形状 (N,)
            p:     概率分布，形状 (N, B, V)

        Returns:
            kls_mean: 每个模型 KL 平均值，形状 (N,)
        """
        N, B, V = p.shape
        alpha_expanded = alpha.reshape(N, 1, 1)
        P_alpha = np.sum(alpha_expanded * p, axis=0)  # (B, V)
        P_alpha_broadcast = np.broadcast_to(P_alpha, (N, B, V))
        kls = kl_divergence(p, P_alpha_broadcast)  # (N, B)
        kls_mean = np.mean(kls, axis=1)
        return kls_mean

    def update(self, p: np.ndarray) -> np.ndarray:
        """
        无 entropy 正则的投影梯度更新。

        Args:
            p: 当前 batch 分布，形状 (N, B, V)

        Returns:
            new_alpha: 更新后的权重，形状 (N,)
        """
        N, B, V = p.shape
        assert N == self.num_models, f"p.shape[0]={N} must equal num_models={self.num_models}"
        
        alpha = self.alpha.astype(float)

        # 1. KL 均值
        kls = self.compute_batch_kl(alpha, p)  # (N,)

        # 2. 梯度 g_i = KL_i - 1
        g = kls - 1.0

        # 3. 无约束梯度步
        z = alpha - self.lr * g

        # 4. 投影到 simplex
        new_alpha = project_to_simplex(z)

        self.alpha = new_alpha
        return new_alpha

    def get_alpha(self) -> np.ndarray:
        """获取当前权重"""
        return self.alpha.copy()


def dict_to_numpy_array(v_list: list, vocab_union: list = None) -> Tuple[np.ndarray, list]:
    """
    将字典格式的概率分布转换为 NumPy 数组格式 (N, B, V)
    
    Args:
        v_list: List[List[Dict[str, List[float, list]]]]，N 个模型的概率分布列表
               外层是模型维度（N），每个模型是一个 List[Dict]，长度为 B（batch size）
               每个 Dict 是 {token: [prob, token_id_list]}，表示一个样本的概率分布
        vocab_union: 所有 token 的并集，如果为 None 则自动从 v_list 中提取
    
    Returns:
        p: 形状 (N, B, V) 的概率分布数组
        vocab_union: 词汇表 token 列表
    """
    N = len(v_list)  # 模型数量
    assert N > 0, "v_list 不能为空"
    
    # 检查所有模型的 batch 大小是否一致
    B0 = len(v_list[0])
    for idx, v_model in enumerate(v_list):
        assert len(v_model) == B0, f"第 {idx} 个模型的 batch 长度 ({len(v_model)}) != 第 0 个 ({B0})"
    
    # 如果没有提供 vocab_union，从所有模型中提取
    if vocab_union is None:
        vocab_set = set()
        for v_model in v_list:
            for element in v_model:
                vocab_set.update(element.keys())
        vocab_union = sorted(list(vocab_set))
    
    V = len(vocab_union)  # 词汇表大小
    B = len(v_list[0]) if N > 0 else 0  # batch 大小
    
    # 创建 token 到索引的映射
    token_to_idx = {token: idx for idx, token in enumerate(vocab_union)}
    
    # 初始化数组
    p = np.zeros((N, B, V), dtype=np.float32)
    
    for model_idx, v_model in enumerate(v_list):  # 遍历每个模型
        for batch_idx, element in enumerate(v_model):  # 遍历每个样本
            for token, value in element.items():
                if isinstance(value, (list, tuple)) and len(value) >= 1:
                    prob = float(value[0])
                else:
                    prob = float(value)
                    
                if token in token_to_idx:
                    vocab_idx = token_to_idx[token]
                    p[model_idx, batch_idx, vocab_idx] = prob
    
    # 归一化（防止数值误差）
    for model_idx in range(N):
        for batch_idx in range(B):
            row_sum = p[model_idx, batch_idx, :].sum()
            if row_sum > 0:
                p[model_idx, batch_idx, :] /= row_sum
            else:
                # 如果全为0，设为均匀分布
                p[model_idx, batch_idx, :] = 1.0 / V
    
    return p, vocab_union


def numpy_array_to_dict_merged(p_merged: np.ndarray, vocab_union: list, v_original: list) -> list:
    """
    将融合后的 NumPy 数组格式转换回字典格式，保留原始 token_id 信息
    
    注意：此函数期望输入是已经融合好的分布，形状为 (B, V)，而不是 (N, B, V)
    如果需要从 (N, B, V) 融合，请先使用 alpha 加权求和得到 (B, V) 再调用此函数
    
    Args:
        p_merged: 形状 (B, V) 的融合后概率分布数组
        vocab_union: 词汇表 token 列表
        v_original: 原始字典格式，用于获取 token_id
    
    Returns:
        v_merged: List[Dict[str, List[float, List[int]]]]，融合后的概率分布
    """
    B, V = p_merged.shape
    assert len(vocab_union) == V, f"vocab_union 长度 ({len(vocab_union)}) != V ({V})"
    
    v_merged = []
    
    for batch_idx in range(B):
        merged_dict = {}
        
        for vocab_idx, token in enumerate(vocab_union):
            prob = p_merged[batch_idx, vocab_idx]
            
            # 从原始数据中获取 token_id（使用第一个找到的模型的 token_id）
            token_id = None
            for model_v in v_original:
                if batch_idx < len(model_v) and token in model_v[batch_idx]:
                    token_id = model_v[batch_idx][token][1]
                    break
            
            if token_id is not None:
                merged_dict[token] = [float(prob), token_id]
        
        v_merged.append(merged_dict)
    
    return v_merged


def numpy_array_to_dict(p: np.ndarray, vocab_union: list, v_original: list, alpha: np.ndarray = None) -> list:
    """
    将 NumPy 数组格式转换回字典格式，支持融合多个模型的分布
    
    Args:
        p: 形状 (N, B, V) 的概率分布数组，或 (B, V) 的融合后分布
        vocab_union: 词汇表 token 列表
        v_original: 原始字典格式，用于获取 token_id
        alpha: 权重向量，形状 (N,)。如果提供，会对 p 进行加权融合；如果 p 是 (B, V)，则忽略
    
    Returns:
        v_merged: List[Dict[str, List[float, List[int]]]]，融合后的概率分布
    """
    if p.ndim == 2:
        # 已经是融合后的分布 (B, V)
        return numpy_array_to_dict_merged(p, vocab_union, v_original)
    elif p.ndim == 3:
        # 多个模型的分布 (N, B, V)
        N, B, V = p.shape
        
        if alpha is not None:
            # 使用权重融合
            assert len(alpha) == N, f"alpha 长度 ({len(alpha)}) != N ({N})"
            # 加权求和: (N, B, V) * (N, 1, 1) -> (B, V)
            alpha_expanded = alpha.reshape(N, 1, 1)
            p_merged = np.sum(alpha_expanded * p, axis=0)  # (B, V)
        else:
            # 如果没有提供 alpha，只使用第一个模型（向后兼容）
            print("警告: numpy_array_to_dict 收到 (N, B, V) 但未提供 alpha，将只使用第一个模型")
            p_merged = p[0, :, :]  # (B, V)
        
        return numpy_array_to_dict_merged(p_merged, vocab_union, v_original)
    else:
        raise ValueError(f"p 的形状必须是 (B, V) 或 (N, B, V)，但得到 {p.shape}")

