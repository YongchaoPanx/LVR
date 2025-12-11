# 当前代码 vs 原始算法逻辑对比

## 关键差异

### 1. `step_distribution` 返回值

**原始版本**（理论）：
```python
def step_distribution(...) -> List[Dict[int, float]]:
    # 只返回分布
    return distributions
```

**当前版本**：
```python
def step_distribution(...) -> tuple[List[Dict[int, float]], List[Dict[int, List[Tuple[int, ...]]]]]:
    # 返回分布 + C_next
    return distributions, C_next_list
```

**影响**：
- ✅ **数学上等价**：分布计算逻辑完全相同
- ⚠️ **接口变化**：调用方需要解包两个返回值

### 2. 缓存清理逻辑

**原始版本**（理论）：
```python
# P和C会一直累积，不清理
for step in range(max_new_tokens):
    dist = step_distribution(y_prefix, caches)
    # 没有清理操作
    y_next = max(dist.items(), key=lambda kv: kv[1])[0]
    y_prefix.append(y_next)
```

**当前版本**：
```python
# 选择y_next后，清理缓存只保留选中分支
for step in range(max_new_tokens):
    dist, C_next = step_distribution(y_prefix, caches)
    y_next = max(dist.items(), key=lambda kv: kv[1])[0]
    y_prefix.append(y_next)
    
    # 清理操作
    cover_new = C_next[y_next]
    cache.P = {x: cache.P[x] for x in cover_new if x in cache.P}
    cache.C = {new_y_prefix: cover_new}
```

**数学等价性分析**：

#### ✅ 对于 greedy 解码是等价的

**原因**：
1. **下一步只会用到选中分支**：
   - 下一步调用 `step_distribution(new_y_prefix, caches)`
   - 只会访问 `caches.C[new_y_prefix]`，也就是 `cover_new`
   - 不会访问其他分支的 C

2. **P 中的 x' 只会在 cover 中使用**：
   - 第 7-11 步：遍历 `caches.C[y_prefix_t]` 中的 x'
   - 这些 x' 都在 `cover_new` 中（因为我们清理时只保留了 `cover_new`）
   - 所以清理后的 P 包含了所有需要的 x'

3. **x_prefix_new 的处理**：
   - 当前代码保留了 `x_prefix_new`（第186行）
   - 但用户指出：P 应该只存 C 里有的
   - 如果 `x_prefix_new` 不在 `cover_new` 中，下一步会重新计算：
     ```python
     if x_prefix_t not in caches.P:
         caches.P[x_prefix_t] = 0.0
     ```

#### ⚠️ 潜在问题

**当前代码第186行**：
```python
active_x.add(x_prefix_new)  # 额外添加当前native前缀
```

这可能导致：
- P 中存储了不在 C 中的 x'
- 违反了"P 只存 C 里有的"原则

**应该改为**：
```python
active_x = set(cover_new)  # 只保留 cover 中的 x'
```

### 3. 核心算法逻辑（Algorithm 2）

**完全一致的部分**：
- ✅ Lines 1-2: 前缀转换和模型前向推理
- ✅ Lines 3: 获取覆盖集 CV(y_{1:k})
- ✅ Lines 7-11: 从旧 cover 累积概率
- ✅ Lines 12-16: Top-K 新 token 映射
- ✅ Lines 17-21: 归一化和更新 cover

**差异部分**：
- ⚠️ 缓存清理：原始算法不清理，当前版本清理

## 总结

### 数学等价性
- ✅ **greedy 解码场景下完全等价**
- ✅ **分布计算逻辑完全相同**
- ✅ **清理缓存不影响计算结果**

### 接口变化
- ⚠️ `step_distribution` 多返回了 `C_next`
- ⚠️ 需要修改所有调用方

### 内存行为
- **原始版本**：P 和 C 线性增长 O(生成长度 × top_k)
- **当前版本**：P 和 C 固定大小 O(top_k)

### 建议修复
1. 移除第186行的 `active_x.add(x_prefix_new)`
2. 确保 P 只存储 C 中的 x'

