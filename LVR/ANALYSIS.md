# LVR融合方法分析：PoE (Product of Experts) 和统一词表分布计算

## 整体架构

```
多个模型 (M1, M2, ...) 
  ↓ (每个模型有自己的词表 V1, V2, ...)
LVRReducer (将 Vi 映射到 V_cap)
  ↓ (每个reducer输出 p_{Vi->Vcap})
LVRPoEEnsembler (融合多个分布)
  ↓ (PoE融合)
统一的 next-token distribution (在 V_cap 上)
```

## 一、如何得到统一词表的 next-token distribution

### 1.1 LVRReducer: 从原生词表 V 映射到子词表 V_sub

**核心步骤** (见 `reducer.py` 的 `step_distribution` 方法):

#### Step 1: 词表映射转换
```python
# 输入: y_prefix_sub (在 V_sub 中的前缀)
# 转换: V_sub → 文本 → V (原生词表)
x_prefix = text_to_ids(self.tokenizer_V, 
                      ids_to_text(self.tokenizer_Vsub, y_prefix_sub))
```

**原理**: 
- 模型在原生词表 V 上工作
- 但我们需要在子词表 V_sub 上的分布
- 通过"文本"作为中间表示进行映射

#### Step 2: 批量模型前向推理
```python
# 批量获取所有样本在原生词表 V 上的 logprobs
logprobs_batch = self._forward_next_logprobs_batch(x_prefixs)  
# 形状: (batch_size, |V|)
```

**得到**: `log p_V(x_{t+1} | x_{1:t})` - 在原生词表 V 上的条件概率

#### Step 3: LVR算法映射到 V_sub

算法分为两部分：

**A. 从缓存覆盖集 (Cover Set) 累积概率**

```python
# Lines 7-11: 遍历覆盖集 CV(y_{1:k}) 中的每个 x'
for x_prime in caches.C[y_prefix_t]:
    # 将 x' 映射回 V_sub
    y_prime = self._retok_V_to_Vsub(x_prime)
    # 提取第 k+1 个 token
    y_next = y_prime[len(y_prefix_sub)]
    # 累积概率: log p(x'*) → y_next
    S_log[y_next] = logsumexp_pair(S_log[y_next], log_p_xprime_star)
```

**原理**: 
- `CV(y_{1:k})` 是所有能映射到当前前缀 `y_{1:k}` 的原生词表前缀集合
- 这些前缀的联合概率会被映射到对应的 V_sub token

**B. Top-K 新 token 的映射**

```python
# Lines 12-16: 选择 top-K 个原生词表 token
topk = torch.topk(logprobs_next, k=self.top_k)
for xt1, logp_cond in zip(cand_ids, cand_logp):
    # 将原生 token 映射到 V_sub 的第一个子token
    y_first = self._retok_single_V_to_Vsub_first(xt1)
    # 计算联合概率: log p(x_{1:t}) + log p(x_{t+1}|x_{1:t})
    log_p_xnew_star = log_p_x_prefix_star + logp_cond
    # 累积到 S_log
    S_log[y_first] = logsumexp_pair(S_log[y_first], log_p_xnew_star)
```

**原理**:
- 对于每个高概率的原生 token `x_{t+1}`
- 计算它在 V_sub 中的第一个子token
- 将概率累积到该子token

#### Step 4: 归一化得到分布

```python
# 归一化 log-probabilities 得到概率分布
dist_log = {y_id: S_log[y_id] for y_id in S_log.keys()}
dist = normalize_logprobs(dist_log)  # 返回 Dict[int, float]
```

**结果**: `p_{V->V_sub}(y_{k+1} | y_{1:k})` - 在子词表 V_sub 上的条件概率分布

### 1.2 统一词表 V_cap 的构建

**关键**: 在 `tokenizer_builder.py` 中

```python
# 计算所有 tokenizer 词表的交集
vcap_set = vocab_sets[0]
for vocab_set in vocab_sets[1:]:
    vcap_set = vcap_set.intersection(vocab_set)
```

**结果**: `V_cap = V1 ∩ V2 ∩ ... ∩ Vn` - 所有模型的公共词表

## 二、融合方法：PoE (Product of Experts)

### 2.1 PoE 原理

**公式** (参考论文 Eq. 26):
```
p_PoE(y_{k+1} | y_{1:k}) ∝ ∏_i p_i(y_{k+1} | y_{1:k})
```

在 log 空间:
```
log p_PoE(y_{k+1} | y_{1:k}) = Σ_i log p_i(y_{k+1} | y_{1:k}) + C
```

### 2.2 代码实现 (见 `ensembler.py`)

#### Step 1: 收集所有 expert 的分布

```python
# 每个 reducer (expert) 输出在 V_cap 上的分布
all_expert_dists = []
for reducer_idx, reducer in enumerate(self.reducers):
    expert_dists_batch = reducer.step_distribution(active_y_prefixs, active_caches)
    all_expert_dists.append(expert_dists_batch)
```

**结果**: 
- `all_expert_dists[expert_idx][sample_idx]` 是 Dict[int, float]
- 表示第 `expert_idx` 个模型对第 `sample_idx` 个样本在 V_cap 上的分布

#### Step 2: 计算并集支持集 (Union Support)

```python
support: Set[int] = set()
for d in expert_dists:
    support.update(d.keys())  # 所有 expert 支持的所有 token
```

**原理**: 
- 不同 expert 可能对不同的 token 分配概率
- 并集确保所有可能的 token 都被考虑

#### Step 3: PoE 融合 - 对每个 token 求和 log-prob

```python
logp: Dict[int, float] = {}
for y in support:
    s = 0.0  # 初始化为 log(1) = 0
    for d in expert_dists:
        p = d.get(y, 1e-40)  # 如果某个 expert 没有该 token，使用极小值
        s += math.log(p)  # 累加 log-prob
    logp[y] = s
```

**数学**: 
- 对于 token `y`: `log p_PoE(y) = Σ_i log p_i(y)`
- `1e-40` 是为了避免某个 expert 为 0 时导致 `-inf`

#### Step 4: 归一化得到最终分布

```python
dist = normalize_logprobs(logp)
```

**归一化公式**:
```python
# normalize_logprobs 的实现
m = max(logp.values())  # 数值稳定性
z = sum(exp(v - m) for v in logp.values())
return {k: exp(v - m) / z for k, v in logp.items()}
```

**结果**: `p_PoE(y_{k+1} | y_{1:k})` - 融合后的统一分布

## 三、完整流程示例

假设有两个模型：Qwen2.5-3B 和 Falcon3-7B

### 输入
- Prompt: "Solve: 12 + 35 = "
- 统一词表 V_cap: Qwen 和 Falcon 词表的交集

### Step 1: 每个模型独立计算

**Qwen模型** (通过 LVRReducer1):
```
V_qwen → [LVR映射] → V_cap
输出: p_qwen(y | prefix) = {token_1: 0.3, token_2: 0.5, token_3: 0.2}
```

**Falcon模型** (通过 LVRReducer2):
```
V_falcon → [LVR映射] → V_cap  
输出: p_falcon(y | prefix) = {token_1: 0.4, token_2: 0.3, token_4: 0.3}
```

### Step 2: PoE 融合

```
support = {token_1, token_2, token_3, token_4}

logp[token_1] = log(0.3) + log(0.4) = -1.20 + (-0.92) = -2.12
logp[token_2] = log(0.5) + log(0.3) = -0.69 + (-1.20) = -1.89
logp[token_3] = log(0.2) + log(1e-40) = -1.61 + (-92.1) ≈ -92.1
logp[token_4] = log(1e-40) + log(0.3) = -92.1 + (-1.20) ≈ -92.1

归一化后:
p_PoE[token_1] ≈ 0.45
p_PoE[token_2] ≈ 0.55
p_PoE[token_3] ≈ 0.0
p_PoE[token_4] ≈ 0.0
```

### Step 3: 选择下一个 token

```python
y_next = max(dist.items(), key=lambda kv: kv[1])[0]  # token_2
```

## 四、关键数据结构

### 4.1 LVRCaches

```python
@dataclass
class LVRCaches:
    P: Dict[Tuple[int, ...], float]  # 前缀的联合概率 (log空间)
    C: Dict[Tuple[int, ...], List[Tuple[int, ...]]]  # 覆盖集映射
```

- **P**: 缓存原生词表前缀的联合概率，避免重复计算
- **C**: 记录哪些原生词表前缀能映射到某个 V_sub 前缀

### 4.2 覆盖集 (Cover Set) 的作用

覆盖集 `CV(y_{1:k})` 是算法的核心优化：

- **问题**: 多个原生词表前缀可能映射到同一个 V_sub 前缀
- **解决**: 维护覆盖集，将所有可能的原生前缀的概率累积

**示例**:
```
原生词表 V: ["hello", "world", "hell", "o", "world"]
子词表 V_sub: ["hello", "world", "hell", "o"]

前缀 "hell" 在 V_sub 中的覆盖集:
CV("hell") = {
    ("hell",): 来自原生 "hell"
    ("h", "e", "l", "l"): 来自原生 "hello" 的前缀
}
```

## 五、算法优势

1. **无损映射**: LVR 保证从原生词表到子词表的映射是数学上等价的
2. **批量优化**: 所有样本共享模型前向推理，充分利用 GPU
3. **缓存机制**: 避免重复计算，提高效率
4. **动态早停**: 不同样本可以独立停止，提高效率

## 六、总结

**统一词表分布的计算流程**:
1. 每个模型通过 LVR 将原生词表分布映射到 V_cap
2. 使用 PoE 融合多个分布：对每个 token 的 log-prob 求和
3. 归一化得到最终的统一分布

**关键点**:
- LVR 负责词表映射 (Vi → V_cap)
- PoE 负责分布融合 (多个分布 → 一个分布)
- 整个过程在 log 空间进行，保证数值稳定性

