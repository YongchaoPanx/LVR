#!/bin/bash

# LVR融合测试脚本 - GSM8K数据集
# 使用方法: bash LVR/run_test.sh

# ========== 配置区域 ==========
# GPU设置：通过CUDA_VISIBLE_DEVICES控制可见GPU（例如：0,1 或 0,1,2）
export CUDA_VISIBLE_DEVICES=2

# 模型路径
# 注意：请根据实际可用的模型修改路径
MODEL1_PATH="Qwen/Qwen2.5-3B-Instruct"
MODEL2_PATH="tiiuae/falcon-7b-instruct" # 或使用其他可用模型，如 "tiiuae/falcon-rw-7b"

# 测试参数
MAX_SAMPLES=8         # None表示全部，或指定数量如100
BATCH_SIZE=8        # 批量推理大小
MAX_NEW_TOKENS=128      # 最大生成token数
TOP_K=50              # LVR算法的top_k参数

# 设备设置（可选：cuda, cuda:0, cuda:1, cpu，或留空自动选择）
DEVICE="cuda"            # 留空则自动选择

# 数据类型（float32/float16/bfloat16）
DTYPE="float16"          # 推荐使用float16节省显存

# Prompt设置（可选，留空使用默认）
PROMPT=""
PROMPT_FILE="datasets/GSM/gsm_prompt.txt"  # Prompt文件路径

# ========== 执行脚本 ==========
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

echo "=========================================="
echo "LVR融合测试 - GSM8K数据集"
echo "=========================================="
echo "可见GPU: ${CUDA_VISIBLE_DEVICES:-自动}"
echo "模型1: $MODEL1_PATH"
echo "模型2: $MODEL2_PATH"
echo "批次大小: $BATCH_SIZE"
echo "最大新token: $MAX_NEW_TOKENS"
echo "数据类型: $DTYPE"
echo "=========================================="
echo ""

cd "$PROJECT_ROOT"

# 构建命令
CMD="python LVR/test_gsm8k_lvr.py"
CMD="$CMD --model1_path $MODEL1_PATH"
CMD="$CMD --model2_path $MODEL2_PATH"
CMD="$CMD --batch_size $BATCH_SIZE"
CMD="$CMD --max_new_tokens $MAX_NEW_TOKENS"
CMD="$CMD --top_k $TOP_K"
CMD="$CMD --dtype $DTYPE"

if [ -n "$DEVICE" ]; then
    CMD="$CMD --device $DEVICE"
fi

if [ -n "$MAX_SAMPLES" ]; then
    CMD="$CMD --max_samples $MAX_SAMPLES"
fi

if [ -n "$PROMPT_FILE" ] && [ -f "$PROMPT_FILE" ]; then
    CMD="$CMD --prompt_file $PROMPT_FILE"
elif [ -n "$PROMPT" ]; then
    CMD="$CMD --prompt \"$PROMPT\""
fi

# 执行
echo "执行命令:"
echo "$CMD"
echo ""
eval $CMD

