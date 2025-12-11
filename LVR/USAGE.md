# LVR测试脚本使用说明

## 基本用法

### 1. 最简单的使用（使用默认参数）

```bash
python LVR/test_gsm8k_lvr.py
```

这会：
- 使用默认模型：`Qwen/Qwen2.5-3B-Instruct` 和 `tiiuae/falcon-7b-instruct`
- 从 HuggingFace 加载 GSM8K 测试集
- 使用批次大小 8
- 最大生成 512 tokens
- 输出到 `lvr_gsm8k_results.jsonl`

### 2. 指定模型路径

```bash
python LVR/test_gsm8k_lvr.py \
    --model1_path /path/to/qwen2.5-3b \
    --model2_path /path/to/falcon-7b
```

### 3. 使用本地GSM8K数据集

```bash
python LVR/test_gsm8k_lvr.py \
    --gsm8k_path /path/to/gsm8k_test.jsonl
```

### 4. 自定义批次大小和测试样本数

```bash
python LVR/test_gsm8k_lvr.py \
    --batch_size 16 \
    --max_samples 100
```

### 5. 调整LVR参数

```bash
python LVR/test_gsm8k_lvr.py \
    --top_k 500 \
    --max_new_tokens 256
```

### 6. 指定GPU和数据类型（节省显存）

```bash
# 方式1：使用gpu_id参数
python LVR/test_gsm8k_lvr.py --gpu_id 0

# 方式2：使用device参数
python LVR/test_gsm8k_lvr.py --device cuda:0 --dtype float16

# 方式3：通过环境变量控制可见GPU（推荐）
CUDA_VISIBLE_DEVICES=0,1 python LVR/test_gsm8k_lvr.py --device cuda
# 这样脚本只能看到GPU 0和1，device="auto"会自动分配
```

## 完整参数列表

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model1_path` | `Qwen/Qwen2.5-3B-Instruct` | 第一个模型路径 |
| `--model2_path` | `tiiuae/falcon-7b-instruct` | 第二个模型路径 |
| `--gsm8k_path` | `None` | GSM8K数据集路径（None则从HF加载） |
| `--output_file` | `lvr_gsm8k_results.jsonl` | 输出结果文件 |
| `--max_new_tokens` | `512` | 最大生成token数 |
| `--top_k` | `300` | LVR算法的top_k参数 |
| `--max_samples` | `None` | 最大测试样本数（None=全部） |
| `--batch_size` | `8` | 批量推理的批次大小 |
| `--prompt` | `""` | 自定义prompt前缀 |
| `--device` | `None` | 设备（cuda, cuda:0, cuda:1, cpu，None=自动选择） |
| `--gpu_id` | `None` | 指定GPU ID（0,1,2等），会覆盖--device设置<br>注意：可通过CUDA_VISIBLE_DEVICES环境变量控制可见GPU |
| `--dtype` | `float32` | 数据类型（float32/float16/bfloat16） |

## 使用示例

### 示例1：快速测试（小样本）

```bash
python LVR/test_gsm8k_lvr.py \
    --max_samples 10 \
    --batch_size 4 \
    --max_new_tokens 256
```

### 示例2：完整测试（自定义模型）

```bash
python LVR/test_gsm8k_lvr.py \
    --model1_path Qwen/Qwen2.5-3B-Instruct \
    --model2_path tiiuae/falcon-7b-instruct \
    --batch_size 16 \
    --top_k 500 \
    --max_new_tokens 512 \
    --output_file results/gsm8k_lvr_results.jsonl
```

### 示例3：节省显存（使用float16）

```bash
python LVR/test_gsm8k_lvr.py \
    --dtype float16 \
    --batch_size 4 \
    --max_samples 50
```

### 示例4：使用本地数据集

```bash
python LVR/test_gsm8k_lvr.py \
    --gsm8k_path data/gsm8k_test.jsonl \
    --batch_size 8 \
    --output_file results/my_test.jsonl
```

## 输出格式

结果保存为 JSONL 格式，每行一个样本：

```json
{
    "sample_idx": 0,
    "question": "Janet has 5 apples...",
    "true_answer": "### 16",
    "prediction": "Janet eats 3 apples...",
    "pred_num": 16.0,
    "true_num": 16.0,
    "is_correct": true,
    "time": 2.34
}
```

## 查看结果

### 基本统计

脚本会自动输出：
```
评估结果:
  总样本数: 100
  正确数: 85
  准确率: 0.8500 (85/100)
```

### 查看详细结果

```bash
# 查看前10条结果
head -10 lvr_gsm8k_results.jsonl | python -m json.tool

# 统计正确率
python -c "
import json
results = [json.loads(line) for line in open('lvr_gsm8k_results.jsonl')]
correct = sum(r.get('is_correct', False) for r in results)
total = len(results)
print(f'准确率: {correct}/{total} = {correct/total:.4f}')
"
```

## 注意事项

1. **首次运行**：会从 HuggingFace 下载模型和数据集，需要网络连接
2. **显存要求**：两个模型同时加载，建议至少 16GB GPU 显存（float32）
3. **使用 float16**：可以节省显存，但可能略微影响精度
4. **批次大小**：根据 GPU 显存调整，越大越快但占用更多显存
5. **top_k 参数**：影响 LVR 算法精度和速度，一般 300-500 即可

## 故障排除

### 问题1：显存不足

```bash
# 解决方案：减小批次大小，使用float16
python LVR/test_gsm8k_lvr.py --batch_size 2 --dtype float16
```

### 问题2：模型下载失败

```bash
# 解决方案：使用本地模型路径
python LVR/test_gsm8k_lvr.py \
    --model1_path /local/path/to/qwen \
    --model2_path /local/path/to/falcon
```

### 问题3：数据集加载失败

```bash
# 解决方案：使用本地数据集文件
python LVR/test_gsm8k_lvr.py --gsm8k_path /path/to/gsm8k_test.jsonl
```

## 性能优化建议

1. **批次大小**：根据 GPU 显存调整，通常 8-16 比较好
2. **top_k**：300-500 平衡精度和速度
3. **数据类型**：float16 可以节省约 50% 显存
4. **max_samples**：先用小样本测试，确认无误后再跑全量

