# C_{V,V_sub}(y_{1:k+1}) 缓存机制详解

## 概念说明

`C_{V,V_sub}(y_{1:k+1})` 是算法2中的缓存字典：
- **V**: 原始词表（每个模型自己的词表）
- **V_sub**: 子词表（交集词表）
- **y_{1:k+1}**: 在子词表中已生成的token序列
- **C[y_{1:k+1}]**: 给定历史序列后，下一个token的概率分布

## 具体例子

### 场景设置

```python
# 模型1 (Llama2): V1 = {"Ġhello", "Ġworld", "Ġ!", "Ġnice", ...}
# 模型2 (Qwen):   V2 = {"▁hello", "▁world", "▁!", "▁nice", ...}
# 交集词表 V_sub = {"▁hello", "▁world", "▁!", "▁nice", ...} (normalized)
```

### Step 1: 生成第一个token

**输入**: 空序列 `[]`

**Llama2 预测** (原词表V1):
```python
p_V1("Ġhello" | []) = 0.7
p_V1("Ġhi" | []) = 0.2
p_V1("Ġworld" | []) = 0.1
```

**映射到交集词表V_sub**:
```python
# "Ġhello" → normalize → "▁hello" (在交集中)
# "Ġhi" → normalize → "▁hi" (假设不在交集中，丢弃)
# "Ġworld" → normalize → "▁world" (在交集中)

S = {}
S["▁hello"] += 0.7
S["▁world"] += 0.1

# 归一化
C[V1, V_sub][tuple()] = {
    "▁hello": 0.7 / 0.8 = 0.875,
    "▁world": 0.1 / 0.8 = 0.125
}
```

**选择**: 采样得到 `"▁hello"`

### Step 2: 生成第二个token

**输入**: 历史序列 `["▁hello"]`

**检查缓存**:
```python
history = ("▁hello",)
if history in C:
    return C[history]  # 如果之前计算过，直接返回
```

**Llama2 预测** (原词表V1):
```python
p_V1("Ġworld" | ["Ġhello"]) = 0.6
p_V1("Ġ!" | ["Ġhello"]) = 0.3
p_V1("Ġnice" | ["Ġhello"]) = 0.1
```

**映射和聚合**:
```python
S = {}
S["▁world"] += 0.6  # Ġworld → ▁world
S["▁!"] += 0.3      # Ġ! → ▁!
S["▁nice"] += 0.1   # Ġnice → ▁nice

# 归一化并缓存
C[("▁hello",)] = {
    "▁world": 0.6,
    "▁!": 0.3,
    "▁nice": 0.1
}
```

### Step 3: 生成第三个token

**输入**: 历史序列 `["▁hello", "▁world"]`

```python
history = ("▁hello", "▁world")

# 检查缓存
if history in C:
    return C[history]  # 命中缓存！
else:
    # 计算并存储...
    C[("▁hello", "▁world")] = {...}
```

## 代码实现

### 1. 初始化LVRCache

```python
from utils.union_method import LVRCache, ensemble_decoding_with_intersection

# 在生成循环外初始化
lvr_cache = LVRCache()
```

### 2. 在生成循环中使用

```python
# 伪代码示例
generated_tokens = []  # 记录生成序列

for step in range(max_length):
    # 各模型forward得到logits
    logits1 = model1.forward(...)
    logits2 = model2.forward(...)
    
    # 放入队列
    generate_v_queue.put(("llama2", tokenizer1, logits1, v1))
    generate_v_queue.put(("qwen", tokenizer2, logits2, v2))
    
    # 使用缓存的ensemble解码
    weight = ensemble_decoding_with_intersection(
        generate_v_queue, 
        ensemble_dict, 
        weight,
        top_k=1000,
        cache=lvr_cache  # 传入缓存对象
    )
    
    # 获取生成的token
    next_token = ensemble_dict[main_model_name][0]
    generated_tokens.append(next_token)
    
    # 缓存检查示例（手动）
    history_tuple = tuple(generated_tokens)
    cached_dist = lvr_cache.get(history_tuple, batch_idx=0)
    if cached_dist:
        print(f"Cache hit for history: {history_tuple}")
```

### 3. 完整示例

```python
from utils.union_method import LVRCache, ensemble_decoding_with_intersection
import queue

# 初始化
lvr_cache = LVRCache()
weight = [0.5, 0.5]  # 两个模型均等权重
ensemble_dict = {}
generate_v_queue = queue.Queue()

# 模拟3个生成步骤
for step in range(3):
    # 模型推理（伪代码）
    v1 = get_top_k_tokens(logits1, tokenizer1, k=10)
    v2 = get_top_k_tokens(logits2, tokenizer2, k=10)
    
    # 放入队列
    generate_v_queue.put(("llama2", tokenizer1, logits1, v1))
    generate_v_queue.put(("qwen", tokenizer2, logits2, v2))
    
    # Ensemble解码
    weight = ensemble_decoding_with_intersection(
        generate_v_queue,
        ensemble_dict,
        weight,
        top_k=1000,
        cache=lvr_cache
    )
    
    # 获取结果
    next_token_ids = ensemble_dict["llama2"][0]
    print(f"Step {step}: Generated token IDs: {next_token_ids}")

# 查看缓存统计
print(f"Total cached entries: {len(lvr_cache.cache)}")
```

## 缓存的好处

### 1. **避免重复计算**

如果多个样本有相同的前缀序列：
```python
Sample 1: "Hello world !"
Sample 2: "Hello world , how are you?"

# "Hello world" 的概率转换只计算一次
```

### 2. **Beam Search场景**

```python
# Beam 1: ["▁hello", "▁world"]
# Beam 2: ["▁hello", "▁!"]
# Beam 3: ["▁hello", "▁world"]  # ← 与Beam 1相同，可复用缓存

# 只需计算一次 C[("▁hello", "▁world")]
```

### 3. **性能提升**

- 首次计算: O(K) (遍历Top-K tokens)
- 缓存命中: O(1) (直接查表)
- 对于长序列生成，缓存命中率越来越高

## 注意事项

### 1. 内存消耗

```python
# 缓存大小与生成序列呈指数关系
# 对于长文本生成，可能需要限制缓存大小

class LVRCache:
    def __init__(self, max_size=10000):
        self.cache = {}
        self.max_size = max_size
    
    def set(self, history_tuple, prob_dist, batch_idx=0):
        if len(self.cache) >= self.max_size:
            # LRU策略：删除最旧的条目
            oldest_key = next(iter(self.cache))
            del self.cache[oldest_key]
        
        key = (batch_idx, history_tuple)
        self.cache[key] = prob_dist
```

### 2. 适用场景

**适合使用缓存**:
- Beam search
- 多样本共享前缀
- 长序列生成

**不适合使用缓存**:
- 单样本greedy decoding
- 每个样本前缀都不同
- 短序列生成（缓存开销 > 收益）

### 3. 当前实现限制

目前的实现是**框架级别的**，缓存需要在更上层维护生成历史。

如果你的生成框架没有记录历史序列，缓存功能暂时无法充分利用，但核心的LVR算法仍然有效。

## 总结

`C_{V,V_sub}(y_{1:k+1})` 的核心思想：

```
记忆化存储: 历史序列 → 下一个token的概率分布

C[("▁hello",)] = {"▁world": 0.6, "▁!": 0.3, ...}
C[("▁hello", "▁world")] = {"▁!": 0.8, "▁,": 0.1, ...}
...
```

这样可以避免重复计算相同序列的概率转换，显著提升长序列生成的效率。

