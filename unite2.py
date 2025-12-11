from accelerate.test_utils import device_count
from tqdm import tqdm
import numpy as np
import re
import seaborn as sns
import time
import json
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from datasets import load_dataset
from typing import List, Dict, Tuple
import torch
import argparse
import os
from utils.ans_process import *
from utils.collate_fun import *
from utils.extract_response import *
from utils.weight_updater import EntropicKLWeightUpdaterNP, PlainKLWeightUpdaterNP, dict_to_numpy_array

from accelerate import Accelerator
from torch.utils.data import DataLoader
from accelerate.utils import gather_object
import matplotlib.pyplot as plt
from torch.amp import autocast


def softmax(x):
  x = x - np.max(x)
  exp_x = np.exp(x)
  sum_exp_x = np.sum(exp_x)
  softmax_x = exp_x / sum_exp_x

  return softmax_x

def qa_collate_fn(batch): #TriviaQA/ NQ
    questions, answers = [], []
    for b in batch:
        ques = b["question"]
        prompt_q = prompt_complex + f'\n\nQuestion: {ques}\nAnswer:'
        questions.append(prompt_q)
        answers.append(b["answer"])
    return questions, answers


def gsm_collate_fn(batch): #GSM8K
    questions, answers = [], []
    for b in batch:
        ques = b["question"]
        prompt_q = prompt_complex + f'\n\nQuestion: {ques}\nLet\'s think step by step\n'
        questions.append(prompt_q)
        answers.append(b["answer"])
    return questions, answers


def count_words_split(text):
  words = text.split()
  return len(words)
"""
logits:(batch,num of V)
return :(batch)(v,logit,id of token)"""
def get_top_k_tokens(logits, tokenizer, k=10)->List[Dict[str, Tuple[float, int]]]:
    probs = logits

    top_k_probs,top_k_indices = torch.topk(probs, k=k,dim=1)
    top_k_probs=top_k_probs.tolist()
    top_k_indices=top_k_indices.tolist()

    batch_results = []
    for prob_row, idx_row in zip(top_k_probs, top_k_indices):
        row_items ={}
        for prob, idx in zip(prob_row, idx_row):
            if idx== tokenizer.eos_token_id:
                row_items["<eos>"]=(prob, [idx])
            else:
                tok = tokenizer.convert_ids_to_tokens(idx)
                tok = tok.replace('▁', 'Ġ').replace('<0x0A>', '/n').replace('Ċ', '/n')
                row_items[tok]= (prob, [idx])
        batch_results.append(row_items)

    return batch_results

def get_union_vocab(v1, v2):
    # Extract unique tokens from both dictionaries
    unique_tokens = []
    for v1_tokens, v2_tokens in zip(v1,v2):
        unique_tokens.append(list(set(v1_tokens.keys()) | set(v2_tokens.keys())))

    return unique_tokens


def update_vocab(v1, vu, tokenizer, logits, model_name):
    for vu_token, v1_token, logit_ele in zip(vu, v1, logits):
        for token in vu_token:
            if token not in v1_token.keys():
                # Take special token id into consideration
                if model_name in ['llama2', 'mistral', 'deepseek', 'openchat']:
                    token = token.replace('Ġ', '▁')
                if token =="<eos>":
                    subtoken_id=tokenizer.eos_token_id
                    logit=logit_ele[subtoken_id]
                    subtoken_id=[subtoken_id]
                elif token != '':
                    subtoken_id = tokenizer.convert_tokens_to_ids(token)
                    if subtoken_id != tokenizer.unk_token_id:  # Mistral and Llama2 oov id 0
                        logit = logit_ele[subtoken_id]
                        subtoken_id=[subtoken_id]
                    else:
                        subtokens = tokenizer.tokenize(token)
                        subtoken_id = tokenizer.convert_tokens_to_ids(subtokens)
                        logit = logit_ele[subtoken_id[0]]
                else:
                    subtoken_id = tokenizer.pad_token_id
                    logit = logit_ele[subtoken_id]
                    subtoken_id=[subtoken_id]
                if model_name in ['llama2', 'mistral', 'deepseek', 'openchat']:
                    token.replace('▁', 'Ġ')
                v1_token[token] = (logit, subtoken_id)

    v1_new = vocab_softmax(v1)
    return v1_new


def vocab_softmax(v1):
    v1_new = []
    for element in v1:
        ele = {}
        ele_values = list(element.values())
        ele_values0, ele_values1 = [], []
        for item in ele_values:
            ele_values0.append(item[0])
            ele_values1.append(item[1])
        ele_values0 = torch.softmax(torch.tensor(ele_values0), dim=0)
        for token, prob, ids in zip(element.keys(),ele_values0,ele_values1):
          ele[token] = [prob, ids]
        v1_new.append(ele)

    return v1_new


def drop_token(v1,v2,t):
    v1_new, v2_new = [], []
    for v1_element, v2_element in zip(v1,v2):
        v1_, v2_ = {}, {}
        for key in v1_element.keys():
            if v1_element[key][0] > t:
                v1_[key] = v1_element[key]
                v2_[key] = v2_element[key]
        v1_new.append(v1_)
        v2_new.append(v2_)
    return v1_new,v2_new


def average_and_sample(v1, v2, lamda, tokenizer, weight_updater=None):
    """
    融合两个模型的概率分布并采样
    
    Args:
        v1, v2: List[Dict[str, List[float, List[int]]]]，两个模型的概率分布
        lamda: 固定权重（如果 weight_updater 为 None 时使用）
        tokenizer: tokenizer
        weight_updater: 动态权重更新器（可选）
    
    Returns:
        next_token, v_avg, next_token_id1, next_token_id2
    """
    # 如果使用动态权重更新器
    if weight_updater is not None:
        # 转换为 NumPy 数组
        p, vocab_union = dict_to_numpy_array([v1, v2])
        
        # 更新权重
        alpha = weight_updater.update(p)
        
        # 使用动态权重融合
        alpha1, alpha2 = alpha[0], alpha[1]
    else:
        # 使用固定权重
        alpha1, alpha2 = lamda, (1 - lamda)
    
    next_token, v_avg, next_token_id1, next_token_id2 = [], [], [], []
    for element_v1, element_v2 in zip(v1, v2):
        assert len(element_v1) == len(element_v2)
        v_av = {}
        flag = False
        for token1 in element_v1:
            if token1 == "<eos>":
                flag = True
            v_av[token1] = alpha1 * element_v1[token1][0] + alpha2 * element_v2[token1][0]

        v_avg.append(v_av)
        if flag:
            top3_keys = sorted(v_av, key=v_av.get, reverse=True)[:3]
            if "<eos>" in top3_keys:
                sample_token = "<eos>"
            else:
                sample_token = top3_keys[0]
        else:
            sample_token = max(v_av, key=v_av.get)
        next_token.append(sample_token)
        next_token_id1.append(element_v1[sample_token][1])
        next_token_id2.append(element_v2[sample_token][1])
    return next_token, v_avg, next_token_id1, next_token_id2

def pad_and_mask_list(list_name,pad_id):
    list_len = [len(item) for item in list_name]
    mask=[[1]*len(row) for row in list_name]
    max_len = max(list_len)
    for item,m in zip(list_name,mask):
        if len(item) < max_len:
            x=(max_len - len(item))
            pad = [pad_id] * x
            new_mask=[0]* x
            pad.extend(item)
            new_mask.extend(m)
            item[:] = pad
            m[:]=new_mask

    return list_name,mask

def ensemble_decoding(test):
    file_path=os.path.dirname(args.output_file)
    os.makedirs(file_path,exist_ok=True)
    fw = open(args.output_file, "w", encoding="utf-8")

    solution_list, pred_list, label_list, ori_ans_list, question_list = [], [], [], [], []
    iter_item = tqdm(ds_loader)
    max_length = args.max_new_tokens
    fw_kwargs = {
        "use_cache": True,
        "return_dict": True,
    }
    pad1=tokenizer1.pad_token_id
    pad2=tokenizer2.pad_token_id
    
    # 初始化权重更新器（如果启用）
    weight_updater = None
    if args.use_dynamic_weights:
        if args.weight_updater_type == "entropic":
            weight_updater = EntropicKLWeightUpdaterNP(
                tau=args.weight_tau, 
                rho=args.weight_rho, 
                num_models=2
            )
            print(f"使用 EntropicKLWeightUpdaterNP (tau={args.weight_tau}, rho={args.weight_rho})")
        else:
            weight_updater = PlainKLWeightUpdaterNP(
                lr=args.weight_lr, 
                num_models=2
            )
            print(f"使用 PlainKLWeightUpdaterNP (lr={args.weight_lr})")
    else:
        print("使用固定权重融合 (lambda=0.5)")
    for questions, answers in iter_item:
        output_ans = []

        inputs1 = tokenizer1(questions, padding=True, return_tensors="pt").to(device1)
        inputs2 = tokenizer2(questions, padding=True, return_tensors="pt").to(device2)
        input_ids1 = inputs1['input_ids'].to(device1)
        input_ids2 = inputs2['input_ids'].to(device2)

        attention_mask1 = inputs1['attention_mask'].to(device1)
        attention_mask2 = inputs2['attention_mask'].to(device2)


        # 假设 questions 是长度 = batch_size 的列表
        # 在循环外初始化：每个样本对应一个 token 列表
        generate_ids = torch.empty((len(questions), 0), dtype=input_ids1.dtype,device=device1)
        finished=torch.zeros(len(questions),dtype=torch.bool)
        with torch.no_grad():
            x=0
            for i in range(max_length):
                x+=1
                if i==0:
                    outputs1 = model1(input_ids=input_ids1, attention_mask=attention_mask1, **fw_kwargs)
                    outputs2 = model2(input_ids=input_ids2, attention_mask=attention_mask2, **fw_kwargs)
                else:
                    outputs1 = model1(
                        input_ids=new_ids1,
                        attention_mask=attention_mask1,
                        past_key_values=past_key_values1,
                        **fw_kwargs)
                    outputs2 = model2(
                        input_ids=new_ids2,
                        attention_mask=attention_mask2,
                        past_key_values=past_key_values2,
                        **fw_kwargs)
                past_key_values1 = outputs1.past_key_values
                past_key_values2 = outputs2.past_key_values

                logits1=outputs1.logits[:,-1,:]
                logits2=outputs2.logits[:,-1,:]


                v1 = get_top_k_tokens(logits1,tokenizer1,10)
                v2 = get_top_k_tokens(logits2,tokenizer2,10)

                vu = get_union_vocab(v1, v2)

                v1_update = update_vocab(v1, vu, tokenizer1, logits1,'qwen2')
                v2_update = update_vocab(v2, vu, tokenizer2, logits2,'llama3')

                v1_new, v2_new = v1_update, v2_update

                next_tokens, v_avg, next_token_id1, next_token_id2 = average_and_sample(
                    v1_new, v2_new, 0.5, tokenizer1, weight_updater=weight_updater
                )

                next_token_id1,new_mask1=pad_and_mask_list(next_token_id1,pad1)
                next_token_id2,new_mask2=pad_and_mask_list(next_token_id2,pad2)

                new_ids1 = torch.tensor(next_token_id1, dtype=input_ids1.dtype,device=device1)
                new_ids2 = torch.tensor(next_token_id2, dtype=input_ids2.dtype,device=device2)

                eos=torch.tensor([t=="<eos>" for t in next_tokens])

                # new_ids1 = new_ids1.masked_fill(finished, pad1)
                # new_ids2 = new_ids2.masked_fill(finished, pad2)
                new_ids1[finished,:]=pad1
                new_ids2[finished, :] = pad2

                generate_ids = torch.cat([generate_ids, new_ids1], dim=1)

                # attention mask 对应新增的 token 全部设为 1
                new_mask1=torch.tensor(new_mask1).masked_fill_(finished.unsqueeze(1),0).to(device1)
                new_mask2=torch.tensor(new_mask2).masked_fill_(finished.unsqueeze(1),0).to(device2)
                attention_mask1=torch.cat([attention_mask1,new_mask1],dim=1)
                attention_mask2 = torch.cat([attention_mask2, new_mask2], dim=1)
                finished |=eos
                if finished.all():
                    break




        output_ans=tokenizer1.batch_decode(generate_ids.tolist(),skip_special_tokens=True)
        torch.cuda.empty_cache()
        ans_num = []
        for gold_ans in answers:
            if 'gsm' in test:
                ans_num.append(float(re.search(r'the answer is\s*(-?\d+)', gold_ans).group(1)))
            else:
                ans_num.append(gold_ans)
        label_list.extend(ans_num)
        ori_ans_list.extend(answers)

        pred_num = []
        ans_list = []
        for gold_ans in output_ans:

            if 'Question' in gold_ans:
                gold_ans = gold_ans.split('Question:')[0].strip()
            if 'Explanation' in gold_ans:
                gold_ans = gold_ans.split('Explanation')[0].strip()
            ans_list.append(gold_ans)
            if 'gsm' in test.lower():
                pred_num.append(gsm_extract_math_answer(gold_ans))
            else:
                pred_num.append(gold_ans)

        pred_list.extend(pred_num)
        solution_list.extend(ans_list)
        question_list.extend(questions)


    print("======= start gather ==========")
    gather_pred = gather_object(pred_list)
    gather_label = gather_object(label_list)
    gather_solution = gather_object(solution_list)
    gather_ori_solution = gather_object(ori_ans_list)
    gather_qs = gather_object(question_list)

    for qs, pred, label, solution, ori_ans in zip(gather_qs, gather_pred, gather_label, gather_solution,
                                                  gather_ori_solution):
        fw.write(json.dumps(
            {"question": qs, "original_sln": ori_ans, "pred_solution": solution, "pred": pred, "label": label},
            ensure_ascii=False) + "\n")


if __name__ == "__main__":
    arg_parse = argparse.ArgumentParser()
    arg_parse.add_argument("--test_set", type=str,
                           default="Your data path")
    arg_parse.add_argument("--prompts", type=str,
                           default="")
    arg_parse.add_argument("--model_path1", type=str, default="Your model path")
    arg_parse.add_argument("--model_path2", type=str, default="Your model path")
    arg_parse.add_argument("--output_file", type=str,
                           default="Your output file path")
    arg_parse.add_argument("--per_device_batch_size", type=int, default=1)
    arg_parse.add_argument("--max_new_tokens", type=int, default=10) #different datasets has different max_token_tokens. For ARC: 1; GSM: 512; PIQA:1; NQ:10; TriviaQA:10
    arg_parse.add_argument("--use_dynamic_weights", action="store_true", help="使用动态权重更新（基于KL散度）")
    arg_parse.add_argument("--weight_updater_type", type=str, default="entropic", choices=["entropic", "plain"], help="权重更新器类型")
    arg_parse.add_argument("--weight_tau", type=float, default=0.5, help="Entropic更新器的温度参数")
    arg_parse.add_argument("--weight_rho", type=float, default=0.1, help="Entropic更新器的EMA步长")
    arg_parse.add_argument("--weight_lr", type=float, default=0.1, help="Plain更新器的学习率")

    args = arg_parse.parse_args()


    accelerator = Accelerator()

    # load device, prompt
    # 自动分配 GPU：使用 device_map="auto" 让模型自动在所有可见 GPU 上分配
    # 通过 CUDA_VISIBLE_DEVICES 环境变量控制可见的 GPU
    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        print(f"检测到 {num_gpus} 个 GPU，将使用 device_map='auto' 自动分配")
        device_map1 = "auto"
        device_map2 = "auto"
    else:
        device_map1 = None
        device_map2 = None
        print("使用 CPU")

    prompt_complex = open(args.prompts, "r", encoding="utf-8").read() if args.prompts!="" else ""

    #load model, tokenizer, generation_config
    model_path1, model_path2= args.model_path1, args.model_path2

    model1 = AutoModelForCausalLM.from_pretrained(model_path1,
                                                  attn_implementation="eager",
                                       #attn_implementation="flash_attention_2",
                                       torch_dtype=torch.bfloat16,
                                       device_map=device_map1).eval()


    model2 = AutoModelForCausalLM.from_pretrained(model_path2,
                                       #attn_implementation="flash_attention_2",
                                                  attn_implementation="eager",
                                       torch_dtype=torch.bfloat16,
                                       device_map=device_map2).eval()

    # 获取模型实际所在的设备
    if hasattr(model1, 'hf_device_map') and model1.hf_device_map:
        # 如果使用 device_map，获取主要设备
        device1 = list(model1.hf_device_map.values())[0]
    else:
        device1 = next(model1.parameters()).device
    
    if hasattr(model2, 'hf_device_map') and model2.hf_device_map:
        device2 = list(model2.hf_device_map.values())[0]
    else:
        device2 = next(model2.parameters()).device
    
    print(f"模型1实际设备: {device1}")
    print(f"模型2实际设备: {device2}")

    tokenizer1, tokenizer2 = AutoTokenizer.from_pretrained(model_path1), AutoTokenizer.from_pretrained(model_path2)
    tokenizer1.pad_token = tokenizer1.eos_token
    tokenizer2.pad_token = tokenizer2.eos_token

    tokenizer1.padding_side = "left"
    tokenizer2.padding_side = "left"
    # load_data
    test_dataset = load_dataset("json", data_files=args.test_set)['train']
    if 'gsm' in args.test_set.lower():
        ds_loader = DataLoader(test_dataset, batch_size=args.per_device_batch_size, collate_fn=gsm_collate_fn, num_workers=2)
    if 'triviaqa' in args.test_set.lower() or 'nq' in args.test_set.lower():
        ds_loader = DataLoader(test_dataset, batch_size=args.per_device_batch_size, collate_fn=qa_collate_fn, num_workers=2)
    if 'arc' in args.test_set.lower():
        ds_loader = DataLoader(test_dataset, batch_size=args.per_device_batch_size, collate_fn=arc_collate_fn, num_workers=2)
    if 'piqa' in args.test_set.lower():
        ds_loader = DataLoader(test_dataset, batch_size=args.per_device_batch_size, collate_fn=piqa_collate_fn, num_workers=2)


    seed_list = [1987]
    for seed in seed_list:
        print('Start ensembling *********************:')
        ensemble_decoding(args.test_set.lower())
        if 'gsm' in args.test_set.lower():
            gsm_parse_pred_ans(args.output_file)
        if 'triviaqa' in args.test_set.lower() or 'nq' in args.test_set.lower():
            qa_parse_pred_ans(args.output_file)
        if 'arc' in args.test_set.lower() or 'piqa' in args.test_set.lower():
            arc_parse_pred_ans(args.output_file)
        print('End ensembling =======================:')
