# fusion.py
# Expert distribution fusion methods: Product-of-Experts (PoE) and Mixture-of-Experts

import math
import numpy as np
from typing import Dict, List, Optional, Literal

from .utils import normalize_logprobs


def fuse_expert_distributions(
    expert_dists: List[Dict[int, float]],
    method: str = "mixture",
    missing_token_penalty: float = 1e-10,
    mixture_weights: Optional[List[float]] = None,
) -> Dict[int, float]:
    # 统一支持集
    support = set()
    for d in expert_dists:
        support.update(d.keys())
    if not support:
        return {}

    # 默认均匀权重
    M = len(expert_dists)
    if mixture_weights is None:
        mixture_weights = [1.0 / M] * M
    else:
        s = sum(mixture_weights)
        mixture_weights = [w / s for w in mixture_weights]

    if method == "mixture":
        # 真实的加权平均: p_mix(y) = Σ α_j p_j(y)
        dist: Dict[int, float] = {}
        for y in support:
            s = 0.0
            for w, d in zip(mixture_weights, expert_dists):
                p = d.get(y, missing_token_penalty)
                s += w * p
            dist[y] = s
        # 归一化
        Z = sum(dist.values())
        if Z <= 0:
            return {y: 1.0 / len(dist) for y in dist}
        for y in dist:
            dist[y] /= Z
        return dist

    elif method == "poe":
        # 真正的 Product-of-Experts: log p_PoE(y) = Σ_j log p_j(y) (不加权)
        # 注意：PoE 不使用 mixture_weights，所有 expert 权重相等
        logp: Dict[int, float] = {}
        for y in support:
            s = 0.0
            for d in expert_dists:
                p = d.get(y, missing_token_penalty)
                s += math.log(p)
            logp[y] = s
        return normalize_logprobs(logp)

    else:
        raise ValueError(f"Unknown fusion method: {method}")


