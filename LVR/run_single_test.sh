#!/bin/bash
# 单个模型GSM8K测试脚本

# 默认参数
CUDA_VISIBLE_DEVICES=0
MODEL_PATH=""
MAX_SAMPLES=100
BATCH_SIZE=8
MAX_NEW_TOKENS=512
DEVICE="cuda"
DTYPE="auto"
PROMPT=""
OUTPUT_FILE=""

# 解析命令行参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --model_path)
            MODEL_PATH="$2"
            shift 2
            ;;
        --gpu_id)
            CUDA_VISIBLE_DEVICES="$2"
            shift 2
            ;;
        --max_samples)
            MAX_SAMPLES="$2"
            shift 2
            ;;
        --batch_size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --max_new_tokens)
            MAX_NEW_TOKENS="$2"
            shift 2
            ;;
        --device)
            DEVICE="$2"
            shift 2
            ;;
        --dtype)
            DTYPE="$2"
            shift 2
            ;;
        --prompt)
            PROMPT="$2"
            shift 2
            ;;
        --output_file)
            OUTPUT_FILE="$2"
            shift 2
            ;;
        --help)
            echo "用法: $0 [选项]"
            echo "选项:"
            echo "  --model_path PATH        模型路径 (必需)"
            echo "  --gpu_id ID              GPU ID (默认: 0)"
            echo "  --max_samples N          最大测试样本数 (默认: 100)"
            echo "  --batch_size N           批次大小 (默认: 8)"
            echo "  --max_new_tokens N       最大生成token数 (默认: 512)"
            echo "  --device DEVICE          设备 (默认: cuda)"
            echo "  --dtype TYPE             数据类型: auto/float16/bfloat16/float32 (默认: auto)"
            echo "  --prompt TEXT            自定义prompt前缀"
            echo "  --output_file PATH       输出文件路径"
            exit 0
            ;;
        *)
            echo "未知参数: $1"
            echo "使用 --help 查看帮助"
            exit 1
            ;;
    esac
done

# 检查必需参数
if [ -z "$MODEL_PATH" ]; then
    echo "错误: 必须指定 --model_path"
    echo "使用 --help 查看帮助"
    exit 1
fi

# 构建Python命令
CMD="CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES python LVR/test_gsm8k_single.py"
CMD="$CMD --model_path \"$MODEL_PATH\""
CMD="$CMD --gpu_id $CUDA_VISIBLE_DEVICES"
CMD="$CMD --max_samples $MAX_SAMPLES"
CMD="$CMD --batch_size $BATCH_SIZE"
CMD="$CMD --max_new_tokens $MAX_NEW_TOKENS"
CMD="$CMD --device $DEVICE"
CMD="$CMD --dtype $DTYPE"

if [ -n "$PROMPT" ]; then
    CMD="$CMD --prompt \"$PROMPT\""
fi

if [ -n "$OUTPUT_FILE" ]; then
    CMD="$CMD --output_file \"$OUTPUT_FILE\""
fi

# 打印配置
echo "=========================================="
echo "单个模型GSM8K测试配置"
echo "=========================================="
echo "模型路径: $MODEL_PATH"
echo "GPU ID: $CUDA_VISIBLE_DEVICES"
echo "最大样本数: $MAX_SAMPLES"
echo "批次大小: $BATCH_SIZE"
echo "最大生成token数: $MAX_NEW_TOKENS"
echo "设备: $DEVICE"
echo "数据类型: $DTYPE"
if [ -n "$PROMPT" ]; then
    echo "Prompt前缀: $PROMPT"
fi
if [ -n "$OUTPUT_FILE" ]; then
    echo "输出文件: $OUTPUT_FILE"
fi
echo "=========================================="
echo ""

# 执行命令
eval $CMD

