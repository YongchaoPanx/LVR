#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
单个模型测试脚本：Falcon 和 Qwen 在 GSM8K 数据集上的测试
"""

import argparse
import json
import os
import time
from typing import List

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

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
    parser = argparse.ArgumentParser(description="单个模型测试 - GSM8K")
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="模型路径 (例如: Qwen/Qwen2.5-3B-Instruct 或 tiiuae/falcon-7b-instruct)",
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
        default=None,
        help="输出结果文件，如果为None则自动生成",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=512,
        help="最大生成token数",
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
        help="可选的自定义prompt前缀",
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
        help="指定GPU ID (0, 1, 2, ...)，会设置CUDA_VISIBLE_DEVICES",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        choices=["auto", "float16", "bfloat16", "float32"],
        help="模型数据类型",
    )
    return parser.parse_args()


def load_gsm8k_dataset(gsm8k_path=None, max_samples=None):
    """加载GSM8K数据集"""
    print("加载GSM8K数据集...")
    if gsm8k_path and os.path.exists(gsm8k_path):
        with open(gsm8k_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if isinstance(data, list):
            test_data = data
        else:
            test_data = data.get('test', [])
    else:
        dataset = load_dataset("gsm8k", "main", split="test")
        test_data = [{"question": item["question"], "answer": item["answer"]} for item in dataset]
    
    if max_samples:
        test_data = test_data[:max_samples]
    
    print(f"加载了 {len(test_data)} 个测试样本")
    return test_data


def load_model_and_tokenizer(model_path, device, dtype, gpu_id=None):
    """加载模型和tokenizer"""
    print(f"加载模型: {model_path}")
    
    # 设置GPU可见性
    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        print(f"设置 CUDA_VISIBLE_DEVICES={gpu_id}")
    
    # 自动选择设备
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")
    
    # 加载tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 确定数据类型
    if dtype == "auto":
        if device == "cuda" and torch.cuda.is_available():
            if torch.cuda.is_bf16_supported():
                torch_dtype = torch.bfloat16
            else:
                torch_dtype = torch.float16
        else:
            torch_dtype = torch.float32
    else:
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map[dtype]
    
    print(f"使用数据类型: {torch_dtype}")
    
    # 加载模型
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        device_map="auto" if device.startswith("cuda") else None,
        trust_remote_code=True,
    )
    
    # 如果device_map为None，手动移动模型
    if model.device.type != device.replace("cuda:", "").replace("cuda", "cuda"):
        if device.startswith("cuda"):
            model = model.to(device)
        else:
            model = model.to(device)
    
    model.eval()
    print(f"模型加载完成，设备: {model.device}")
    
    return model, tokenizer, device, torch_dtype


def create_prompt(question, prompt_prefix=""):
    """创建prompt"""
    if prompt_prefix:
        return f"{prompt_prefix}\n\nQuestion: {question}\nAnswer:"
    else:
        return f"Question: {question}\nAnswer:"


def greedy_decode_batch(model, tokenizer, prompts, max_new_tokens, device):
    """批量Greedy decode（使用model.generate的greedy模式）"""
    # 编码所有prompts
    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=2048,
    ).to(device)
    
    # 使用model.generate进行greedy decode
    # do_sample=False 表示使用greedy decoding
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,  # Greedy decoding
            num_beams=1,  # 确保是greedy（不是beam search）
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    
    # 解码（只解码新生成的部分）
    generated_texts = []
    for i, output_ids in enumerate(outputs):
        input_length = inputs["input_ids"][i].shape[0]
        generated_ids = output_ids[input_length:]
        generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        generated_texts.append(generated_text)
    
    return generated_texts


def process_result(output, question, answer, sample_idx, elapsed):
    """处理结果"""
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
            "prediction": output,
            "pred_num": pred_num,
            "true_num": true_num,
            "is_correct": is_correct,
            "elapsed_time": elapsed,
        }
    except Exception as e:
        print(f"处理结果时出错 (样本 {sample_idx}): {e}")
        return {
            "sample_idx": sample_idx,
            "question": question,
            "true_answer": answer,
            "prediction": output,
            "pred_num": None,
            "true_num": None,
            "is_correct": False,
            "elapsed_time": elapsed,
            "error": str(e),
        }


def main():
    args = parse_args()
    
    # 设置输出文件
    if args.output_file is None:
        model_name = args.model_path.replace("/", "_").replace("-", "_")
        args.output_file = f"single_{model_name}_gsm8k_results.jsonl"
    
    print("=" * 80)
    print("单个模型GSM8K测试")
    print("=" * 80)
    print(f"模型路径: {args.model_path}")
    print(f"输出文件: {args.output_file}")
    print(f"批次大小: {args.batch_size}")
    print(f"最大生成token数: {args.max_new_tokens}")
    print(f"最大样本数: {args.max_samples or '全部'}")
    print("=" * 80)
    
    # 加载数据
    test_data = load_gsm8k_dataset(args.gsm8k_path, args.max_samples)
    
    # 加载模型
    model, tokenizer, device, dtype = load_model_and_tokenizer(
        args.model_path, args.device, args.dtype, args.gpu_id
    )
    
    # 准备prompts
    prompts = []
    questions = []
    answers = []
    for item in test_data:
        question = item["question"]
        answer = item["answer"]
        prompt = create_prompt(question, args.prompt)
        prompts.append(prompt)
        questions.append(question)
        answers.append(answer)
    
    # 批量推理
    results = []
    total_correct = 0
    total_samples = len(prompts)
    
    print(f"\n开始推理，共 {total_samples} 个样本，分 {((total_samples - 1) // args.batch_size) + 1} 个批次...")
    
    with tqdm(total=total_samples, desc="推理进度") as pbar:
        for batch_idx in range(0, total_samples, args.batch_size):
            batch_end = min(batch_idx + args.batch_size, total_samples)
            batch_prompts = prompts[batch_idx:batch_end]
            batch_questions = questions[batch_idx:batch_end]
            batch_answers = answers[batch_idx:batch_end]
            
            start_time = time.time()
            try:
                batch_outputs = greedy_decode_batch(
                    model, tokenizer, batch_prompts, args.max_new_tokens, device
                )
                elapsed = time.time() - start_time
                
                # 处理结果
                for i, (output, question, answer) in enumerate(
                    zip(batch_outputs, batch_questions, batch_answers)
                ):
                    sample_idx = batch_idx + i
                    result = process_result(output, question, answer, sample_idx, elapsed / len(batch_prompts))
                    results.append(result)
                    if result["is_correct"]:
                        total_correct += 1
                
                pbar.update(len(batch_prompts))
                pbar.set_postfix({
                    "正确率": f"{total_correct}/{len(results)} ({100*total_correct/len(results):.2f}%)"
                })
                
            except Exception as e:
                print(f"\n批次 {batch_idx} 出错: {e}")
                # 为这个批次创建错误结果
                for i in range(len(batch_prompts)):
                    sample_idx = batch_idx + i
                    result = {
                        "sample_idx": sample_idx,
                        "question": batch_questions[i],
                        "true_answer": batch_answers[i],
                        "prediction": "",
                        "pred_num": None,
                        "true_num": None,
                        "is_correct": False,
                        "elapsed_time": 0,
                        "error": str(e),
                    }
                    results.append(result)
                pbar.update(len(batch_prompts))
    
    # 保存结果
    print(f"\n保存结果到 {args.output_file}...")
    with open(args.output_file, 'w', encoding='utf-8') as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + '\n')
    
    # 打印统计信息
    print("\n" + "=" * 80)
    print("测试结果统计")
    print("=" * 80)
    print(f"总样本数: {total_samples}")
    print(f"正确样本数: {total_correct}")
    print(f"准确率: {100 * total_correct / total_samples:.2f}%")
    
    # 计算平均时间
    total_time = sum(r.get("elapsed_time", 0) for r in results)
    avg_time = total_time / len(results) if results else 0
    print(f"平均推理时间: {avg_time:.3f} 秒/样本")
    
    print(f"\n结果已保存到: {args.output_file}")
    print("=" * 80)


if __name__ == "__main__":
    main()

