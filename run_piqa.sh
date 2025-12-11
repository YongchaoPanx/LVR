#!/bin/bash

# PIQA数据集集成测试脚本
# 使用方法: bash run_piqa.sh
# 支持 unite2.py (双模型) 和 unite3.py (三模型)

# ========== 配置区域 ==========

# GPU设置：通过CUDA_VISIBLE_DEVICES控制可见GPU
# unite2.py 需要 2 个 GPU，unite3.py 需要 3 个 GPU
# 脚本会自动将模型分配到可见的 GPU 上
# 例如：export CUDA_VISIBLE_DEVICES=0,1,2 表示使用系统 GPU 0,1,2
#      在脚本内部，它们会被映射为 cuda:0, cuda:1, cuda:2
export CUDA_VISIBLE_DEVICES=0,1,2

# 选择使用哪个脚本：unite2 或 unite3
SCRIPT_TYPE="unite3"  # 可选: "unite2" 或 "unite3"

# 模型路径
# 注意：模型顺序对应 unite3.py 中的 model_name 参数
MODEL1_PATH="meta-llama/Llama-3.1-8B-Instruct"    # 对应 'llama3.1'
MODEL2_PATH="meta-llama/Meta-Llama-3-8B-Instruct" # 对应 'llama3'
MODEL3_PATH="Qwen/Qwen2-7B-Instruct"              # 对应 'qwen2'

# 数据路径
TEST_SET="datasets/PIQA/dev_our.jsonl"  # PIQA测试数据路径

# 输出路径
OUTPUT_FILE="results/piqa_ensemble_output.jsonl"

# Prompt文件路径（可选，PIQA通常不需要）
PROMPT_FILE=""  # 留空表示不使用prompt文件

# 批量大小
BATCH_SIZE=8

# 最大新token数（PIQA只需要1个token：A或B）
MAX_NEW_TOKENS=1

# ========== 执行脚本 ==========
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR" && pwd)"

echo "=========================================="
echo "PIQA数据集集成测试"
echo "=========================================="
echo "脚本类型: $SCRIPT_TYPE"
echo "可见GPU: ${CUDA_VISIBLE_DEVICES:-自动}"
echo "模型1: $MODEL1_PATH"
echo "模型2: $MODEL2_PATH"
if [ "$SCRIPT_TYPE" = "unite3" ]; then
    echo "模型3: $MODEL3_PATH"
fi
echo "测试数据: $TEST_SET"
echo "输出文件: $OUTPUT_FILE"
echo "批次大小: $BATCH_SIZE"
echo "最大新token: $MAX_NEW_TOKENS"
echo "=========================================="
echo ""

cd "$PROJECT_ROOT"

# 检查数据文件是否存在
if [ ! -f "$TEST_SET" ]; then
    echo "错误: 测试数据文件不存在: $TEST_SET"
    exit 1
fi

# 创建输出目录
OUTPUT_DIR=$(dirname "$OUTPUT_FILE")
mkdir -p "$OUTPUT_DIR"

# 根据脚本类型构建命令
if [ "$SCRIPT_TYPE" = "unite2" ]; then
    CMD="python unite2.py"
    CMD="$CMD --test_set $TEST_SET"
    CMD="$CMD --model_path1 $MODEL1_PATH"
    CMD="$CMD --model_path2 $MODEL2_PATH"
    CMD="$CMD --output_file $OUTPUT_FILE"
    CMD="$CMD --per_device_batch_size $BATCH_SIZE"
    CMD="$CMD --max_new_tokens $MAX_NEW_TOKENS"
    
    if [ -n "$PROMPT_FILE" ]; then
        CMD="$CMD --prompts $PROMPT_FILE"
    fi
    
elif [ "$SCRIPT_TYPE" = "unite3" ]; then
    CMD="python unite3.py"
    CMD="$CMD --test_set $TEST_SET"
    CMD="$CMD --model_path1 $MODEL1_PATH"
    CMD="$CMD --model_path2 $MODEL2_PATH"
    CMD="$CMD --model_path3 $MODEL3_PATH"
    CMD="$CMD --output_file $OUTPUT_FILE"
    CMD="$CMD --per_device_batch_size $BATCH_SIZE"
    CMD="$CMD --max_new_tokens $MAX_NEW_TOKENS"
    
    if [ -n "$PROMPT_FILE" ]; then
        CMD="$CMD --prompts $PROMPT_FILE"
    fi
else
    echo "错误: SCRIPT_TYPE 必须是 'unite2' 或 'unite3'"
    exit 1
fi

# 执行
echo "执行命令:"
echo "$CMD"
echo ""
eval $CMD

# 检查执行结果
if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "执行完成！结果已保存到: $OUTPUT_FILE"
    echo "=========================================="
else
    echo ""
    echo "=========================================="
    echo "执行失败，请检查错误信息"
    echo "=========================================="
    exit 1
fi

