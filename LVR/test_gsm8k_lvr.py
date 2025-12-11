#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
LVR融合测试脚本：Qwen2.5-3B + Falcon3-7B 在 GSM8K 数据集上的测试
"""

import argparse
import json
import os
import time
from typing import List, Tuple

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from LVR import LVRPoEEnsembler, LVRReducer, build_mcv_bpe_tokenizer

# 直接导入工具函数（utils目录不是包）
import importlib.util
spec = importlib.util.spec_from_file_location(
    "extract_response", 
    project_root / "utils" / "extract_response.py"
)
extract_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(extract_module)
gsm_extract_math_answer = extract_module.gsm_extract_math_answer


def parse_args():
    parser = argparse.ArgumentParser(description="LVR融合测试 - GSM8K")
    parser.add_argument(
        "--model1_path",
        type=str,
        default="Qwen/Qwen2.5-3B-Instruct",
        help="第一个模型路径 (Qwen2.5-3B)",
    )
    parser.add_argument(
        "--model2_path",
        type=str,
        default="tiiuae/falcon-7b-instruct",
        help="第二个模型路径 (Falcon3-7B)",
    )
    parser.add_argument(
        "--gsm8k_path",
        type=str,
        default=None,
        help="GSM8K测试集JSON文件路径，如果为None则从HuggingFace加载",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="lvr_gsm8k_results.jsonl",
        help="输出结果文件",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=512,
        help="最大生成token数",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=300,
        help="LVR算法的top_k参数",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="最大测试样本数，None表示全部测试",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="批量推理的批次大小",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="",
        help="可选的自定义prompt前缀（文本或文件路径）",
    )
    parser.add_argument(
        "--prompt_file",
        type=str,
        default="datasets/GSM/gsm_prompt.txt",
        help="Prompt文件路径（如果指定，会从文件读取prompt）",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="设备，例如: cuda, cuda:0, cuda:1, cpu。None表示自动选择",
    )
    parser.add_argument(
        "--gpu_id",
        type=int,
        default=None,
        help="指定GPU ID（例如0,1,2），会覆盖--device设置",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="float32",
        choices=["float32", "float16", "bfloat16"],
        help="数据类型",
    )
    return parser.parse_args()


def load_gsm8k_dataset(gsm8k_path: str = None):
    """加载GSM8K数据集"""
    if gsm8k_path and os.path.exists(gsm8k_path):
        print(f"从本地文件加载GSM8K: {gsm8k_path}")
        dataset = load_dataset("json", data_files=gsm8k_path)["train"]
    else:
        print("从HuggingFace加载GSM8K测试集...")
        try:
            dataset = load_dataset("gsm8k", "main", split="test")
        except Exception as e:
            print(f"无法从HuggingFace加载，请提供本地文件路径: {e}")
            raise
    return dataset


def format_gsm8k_prompt(question: str, prompt_prefix: str = "") -> str:
    """格式化GSM8K prompt"""
    if prompt_prefix:
        return f"{prompt_prefix}\n\nQuestion: {question}\nLet's think step by step\n"
    else:
        return f"Question: {question}\nLet's think step by step\n"


def load_models_and_tokenizers(args):
    """加载模型和tokenizer"""
    # 确定设备（可以通过CUDA_VISIBLE_DEVICES环境变量控制可见GPU）
    if args.gpu_id is not None:
        # 优先使用 gpu_id 参数（在CUDA_VISIBLE_DEVICES之后，所以这里的0可能对应实际的GPU 1）
        if torch.cuda.is_available() and args.gpu_id < torch.cuda.device_count():
            device = f"cuda:{args.gpu_id}"
        else:
            raise ValueError(f"GPU {args.gpu_id} 不可用。可用GPU数量: {torch.cuda.device_count()}")
    elif args.device:
        device = args.device
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    dtype = dtype_map[args.dtype]

    print(f"使用设备: {device}, 数据类型: {dtype}")
    if device.startswith("cuda"):
        gpu_idx = int(device.split(":")[-1]) if ":" in device else 0
        print(f"GPU设备: {torch.cuda.get_device_name(gpu_idx)}")

    print(f"加载模型1: {args.model1_path}...")
    # 如果指定了具体GPU，使用device_map指定；否则使用auto
    if device.startswith("cuda:"):
        device_map = {"": device}  # 所有层放到指定GPU
    elif device == "cuda":
        device_map = "auto"  # 自动分配（会使用CUDA_VISIBLE_DEVICES指定的GPU）
    else:
        device_map = None  # CPU
    
    model1 = AutoModelForCausalLM.from_pretrained(
        args.model1_path,
        torch_dtype=dtype,
        device_map=device_map,
        trust_remote_code=True,
    )
    tokenizer1 = AutoTokenizer.from_pretrained(
        args.model1_path, use_fast=True, trust_remote_code=True
    )
    if tokenizer1.pad_token is None:
        tokenizer1.pad_token = tokenizer1.eos_token

    print(f"加载模型2: {args.model2_path}...")
    model2 = AutoModelForCausalLM.from_pretrained(
        args.model2_path,
        torch_dtype=dtype,
        device_map=device_map,
        trust_remote_code=True,
    )
    tokenizer2 = AutoTokenizer.from_pretrained(
        args.model2_path, use_fast=True, trust_remote_code=True
    )
    if tokenizer2.pad_token is None:
        tokenizer2.pad_token = tokenizer2.eos_token

    # 如果使用device_map，模型已经在指定设备上了，需要获取实际设备
    # 否则需要手动移动模型到设备
    if device_map is None:
        # CPU模式，手动移动
        model1.to(device)
        model2.to(device)
    elif isinstance(device_map, dict):
        # 指定了具体GPU，模型已经在指定设备上
        pass
    else:
        # device_map="auto"，模型已自动分配，但需要获取实际设备用于LVRReducer
        # 这里简化处理，使用第一个模型的设备
        if hasattr(model1, 'hf_device_map') and model1.hf_device_map:
            # 如果模型使用了device_map，获取主要设备
            device = list(model1.hf_device_map.values())[0] if model1.hf_device_map else device
        elif hasattr(model1, 'device'):
            device = str(model1.device)
    
    return model1, tokenizer1, model2, tokenizer2, device, dtype


def build_mcv_tokenizer(tokenizer1, tokenizer2):
    """构建MCV tokenizer (交集词表)"""
    print("构建MCV tokenizer (交集词表)...")
    try:
        tokenizer_cap = build_mcv_bpe_tokenizer(tokenizer1, tokenizer2)
        print("MCV tokenizer构建成功")
        return tokenizer_cap
    except Exception as e:
        print(f"MCV tokenizer构建失败: {e}")
        print("尝试使用第一个tokenizer作为fallback...")
        return tokenizer1


def create_lvr_ensemble(model1, tokenizer1, model2, tokenizer2, tokenizer_cap, args, device, dtype, fusion_method="poe"):
    """创建LVR ensemble
    
    Args:
        fusion_method: "poe" (Product-of-Experts) 或 "mixture" (Mixture-of-Experts)
                      默认使用 "mixture"（算术加权平均）
    """
    print("创建LVR reducers...")
    lvr1 = LVRReducer(
        model1,
        tokenizer1,
        tokenizer_cap,
        device=device,
        top_k=args.top_k,
        dtype=dtype,
    )
    lvr2 = LVRReducer(
        model2,
        tokenizer2,
        tokenizer_cap,
        device=device,
        top_k=args.top_k,
        dtype=dtype,
    )

    print(f"创建LVR PoE Ensembler (fusion_method={fusion_method})...")
    poe = LVRPoEEnsembler([lvr1, lvr2], tokenizer_cap, fusion_method=fusion_method)
    return poe


def process_batch_result(
    output: str,
    question: str,
    answer: str,
    sample_idx: int,
    elapsed: float,
) -> dict:
    """处理批量推理的结果"""
    try:
        # 提取答案
        pred_num = gsm_extract_math_answer(output)
        
        # 提取真实答案
        try:
            import re
            true_num_matches = re.findall(r"-?\d+\.?\d*", str(answer))
            if true_num_matches:
                true_num = float(true_num_matches[-1])
            else:
                true_num = None
        except:
            true_num = None
        
        # 检查答案是否正确
        is_correct = False
        if pred_num is not None and true_num is not None:
            try:
                if isinstance(pred_num, float) and (pred_num != pred_num):  # NaN check
                    is_correct = False
                else:
                    is_correct = abs(float(pred_num) - float(true_num)) < 1e-6
            except:
                is_correct = False
        
        return {
            "sample_idx": sample_idx,
            "question": question,
            "true_answer": answer,
            "prediction": output,  # 保留用于兼容性
            "full_output": output,  # 模型的完整输出
            "pred_num": pred_num,
            "true_num": true_num,
            "is_correct": is_correct,
            "time": elapsed,
        }
    except Exception as e:
        print(f"处理样本 {sample_idx} 时出错: {e}")
        return {
            "sample_idx": sample_idx,
            "question": question,
            "true_answer": answer,
            "prediction": "",  # 保留用于兼容性
            "full_output": "",  # 模型的完整输出（出错时为空）
            "error": str(e),
            "is_correct": False,
        }


def generate_output_filename(args, total_samples: int) -> str:
    """生成输出文件名，包含模型名、样本数等信息"""
    # 提取模型名称（从路径中提取最后一部分）
    model1_name = Path(args.model1_path).name.replace("/", "_")
    model2_name = Path(args.model2_path).name.replace("/", "_")
    
    # 数据集名称
    dataset_name = "gsm8k"
    
    # 构建文件名
    filename = f"{model1_name}+{model2_name}_samples{total_samples}_{dataset_name}_batch{args.batch_size}.jsonl"
    
    # 创建结果文件夹
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    
    # 返回完整路径
    return str(results_dir / filename)


def save_results(results: List[dict], output_file: str, mode: str = "a"):
    """保存结果到文件（追加或覆盖模式）"""
    with open(output_file, mode, encoding="utf-8") as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")


def evaluate_gsm8k(results: List[dict], output_file: str):
    """评估结果并保存"""
    total = len(results)
    correct = sum(1 for r in results if r.get("is_correct", False))
    accuracy = correct / total if total > 0 else 0.0
    
    print(f"\n{'='*60}")
    print(f"评估结果:")
    print(f"  总样本数: {total}")
    print(f"  正确数: {correct}")
    print(f"  准确率: {accuracy:.4f} ({correct}/{total})")
    print(f"{'='*60}\n")
    
    # 保存结果（如果文件不存在或需要覆盖）
    save_results(results, output_file, mode="w")
    print(f"结果已保存到: {output_file}")


def main():
    args = parse_args()
    
    print("=" * 60)
    print("LVR融合测试 - Qwen2.5-3B + Falcon3-7B on GSM8K")
    print("=" * 60)
    
    # 加载 prompt（优先从文件读取，如果文件不存在则使用 --prompt 参数）
    prompt_text = args.prompt
    if args.prompt_file and os.path.exists(args.prompt_file):
        with open(args.prompt_file, "r", encoding="utf-8") as f:
            prompt_text = f.read().strip()
        print(f"已从文件加载 prompt: {args.prompt_file}")
    elif args.prompt:
        prompt_text = args.prompt
        print("使用命令行指定的 prompt")
    else:
        prompt_text = ""
        print("未使用 prompt")
    
    # 加载数据集
    dataset = load_gsm8k_dataset(args.gsm8k_path)
    if args.max_samples:
        dataset = dataset.select(range(min(args.max_samples, len(dataset))))
    print(f"数据集大小: {len(dataset)}")
    
    # 加载模型和tokenizer
    model1, tokenizer1, model2, tokenizer2, device, dtype = load_models_and_tokenizers(args)
    
    # 构建MCV tokenizer
    tokenizer_cap = build_mcv_tokenizer(tokenizer1, tokenizer2)
    
    # 创建LVR ensemble
    poe = create_lvr_ensemble(
        model1, tokenizer1, model2, tokenizer2, tokenizer_cap, args, device, dtype
    )
    
    # 准备测试数据
    questions = [item["question"] for item in dataset]
    answers = [item["answer"] for item in dataset]
    
    # 计算批次信息
    results = []
    total_samples = len(questions)
    num_batches = (total_samples + args.batch_size - 1) // args.batch_size
    
    # 生成输出文件名
    output_file = generate_output_filename(args, total_samples)
    print(f"\n结果将保存到: {output_file}")
    print(f"文件名包含: 模型名、样本数({total_samples})、数据集(gsm8k)、batch大小({args.batch_size})")
    
    # 初始化输出文件（清空旧内容）
    if os.path.exists(output_file):
        os.remove(output_file)
    
    # 批量推理
    print(f"\n开始批量推理...")
    print(f"批次大小: {args.batch_size}")
    print(f"总样本数: {total_samples}")
    print(f"总批次数: {num_batches}")
    print(f"提示: 第一次推理可能较慢（初始化缓存和Top-K扩展）")
    print("-" * 60)
    
    # 使用tqdm显示进度
    with tqdm(total=total_samples, desc="推理进度", unit="样本", ncols=100) as pbar:
        for batch_idx, batch_start in enumerate(range(0, total_samples, args.batch_size)):
            batch_end = min(batch_start + args.batch_size, total_samples)
            batch_indices = list(range(batch_start, batch_end))
            
            # 准备批量prompts
            batch_prompts = [
                format_gsm8k_prompt(questions[i], prompt_text)
                for i in batch_indices
            ]
            
            # 批量推理
            pbar.set_description(f"推理进度 (批次 {batch_idx + 1}/{num_batches})")
            if batch_idx == 0:
                pbar.set_postfix({"状态": "首次推理（可能较慢）..."})
            else:
                pbar.set_postfix({"状态": "推理中..."})
            pbar.refresh()  # 立即刷新显示
            start_time = time.time()
            
            # 使用线程来定期更新进度条（显示"计算中"）
            import threading
            stop_flag = threading.Event()
            
            def update_progress():
                """定期更新进度条显示计算状态"""
                dots = 0
                while not stop_flag.is_set():
                    dots = (dots + 1) % 4
                    pbar.set_postfix({"状态": f"计算中{'.' * dots}"})
                    pbar.refresh()
                    time.sleep(0.5)
            
            progress_thread = threading.Thread(target=update_progress, daemon=True)
            progress_thread.start()
            
            try:
                with torch.no_grad():
                    batch_outputs = poe.greedy_decode(
                        batch_prompts,
                        max_new_tokens=args.max_new_tokens
                    )
                elapsed = time.time() - start_time
                stop_flag.set()  # 停止进度更新线程
            except Exception as e:
                stop_flag.set()
                pbar.set_postfix({"状态": f"错误: {str(e)[:50]}"})
                print(f"\n错误发生在批次 {batch_idx + 1}, 样本 {batch_start}-{batch_end-1}")
                raise
            
            # 处理批量结果
            for idx, output in zip(batch_indices, batch_outputs):
                result = process_batch_result(
                    output,
                    questions[idx],
                    answers[idx],
                    idx,
                    elapsed / len(batch_indices)  # 平均时间
                )
                results.append(result)
            
            # 每处理100个样本就保存一次
            if len(results) >= 100:
                # 按sample_idx排序后保存
                results_to_save = sorted(results, key=lambda x: x.get("sample_idx", 0))
                save_results(results_to_save, output_file, mode="a")
                print(f"\n[保存] 已处理 {len(results)} 个样本，结果已保存到 {output_file}")
                results = []  # 清空已保存的结果
            
            # 更新进度条
            pbar.update(len(batch_indices))
            pbar.set_postfix({
                '批次': f"{batch_idx + 1}/{num_batches}",
                '速度': f"{len(batch_indices)/elapsed:.2f} 样本/秒" if elapsed > 0 else "N/A"
            })
    
    # 保存剩余的结果
    if results:
        results_to_save = sorted(results, key=lambda x: x.get("sample_idx", 0))
        save_results(results_to_save, output_file, mode="a")
        print(f"\n[保存] 已保存剩余 {len(results)} 个样本的结果")
    
    # 读取所有结果进行评估
    all_results = []
    if os.path.exists(output_file):
        with open(output_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    all_results.append(json.loads(line))
    
    # 按sample_idx排序
    all_results.sort(key=lambda x: x.get("sample_idx", 0))
    
    # 评估并重新保存（覆盖模式，确保顺序正确）
    evaluate_gsm8k(all_results, output_file)
    
    print("测试完成!")


if __name__ == "__main__":
    main()

