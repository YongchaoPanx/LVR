import torch
from typing import List, Dict, Tuple
import numpy as np
import queue
import pandas as pd

from scipy.stats import chi2

def pad_to_ndarray(data, pad_value=0):
    # data: List[List[List[Any]]], 假定第 0、1 轴长度固定
    max_c = max(len(inner) for outer in data for inner in outer)
    padded = [
        [ lst + [pad_value]*(max_c - len(lst)) for lst in outer ]
        for outer in data
    ]
    return np.array(padded)

def ensemble_decoding(generate_v_queue:queue.Queue,ensemble_dict,weight,debug_weight=False):
    model_names=[]
    v_list=[]
    logits=[]
    tokenizers=[]
    while not generate_v_queue.empty():
        model_name,tokenizer,logit,v = generate_v_queue.get()
        model_names.append(model_name)
        v_list.append(v)
        logits.append(logit)
        tokenizers.append(tokenizer)
    vu=get_union_vocab(v_list)
    v_updates=[]
    datas=[]
    for v,model_name,tokenizer,logit in zip(v_list,model_names,tokenizers,logits):
        v_upadate,data= update_vocab(v,vu,tokenizer,logit,model_name)
        v_updates.append(v_upadate)
        datas.append(data)
    df = pd.DataFrame(datas)
    datas=pad_to_ndarray(datas)
    weight=get_weight(datas,len(model_names),len(vu),weight,debug=debug_weight)
    next_tokens,v_avg,next_token_ids=average_and_sample_all(v_updates,weight)
    eos=torch.tensor([t=="<eos>" for t in next_tokens])
    for model_name,token_ids in zip(model_names,next_token_ids):
        ensemble_dict[model_name]=(token_ids,eos)
    return  weight

def softmax(x):
  x = x - np.max(x)
  exp_x = np.exp(x)
  sum_exp_x = np.sum(exp_x)
  softmax_x = exp_x / sum_exp_x

  return softmax_x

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

def get_union_vocab(v_list):
    # Extract unique tokens from both dictionaries
    if not v_list:
        return []
    batch_size = len(v_list[0])

    unique_tokens = [[] for _ in range(batch_size)]
    for idx in range(batch_size):
        token_set = set()
        for v in v_list:
            # v 是某个模型在整个 batch 上的结果：List[Dict[str, ...]]
            token_dict = v[idx]
            token_set |= set(token_dict.keys())
        unique_tokens[idx] = list(token_set)

    return unique_tokens

def update_vocab(v, vu, tokenizer, logits, model_name):
    for vu_token, v_token, logit_ele in zip(vu, v, logits):
        for token in vu_token:
            if token not in v_token.keys():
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
                v_token[token] = (logit, subtoken_id)


    #v_new = vocab_normalize(v)
    v_new=vocab_normalize(v)
    data=[]
    for idx,v in enumerate(vu):
        row = []
        for token in v:
            val = v_new[idx][token][0]
            # 处理可能是 tensor 或 float 的情况
            if isinstance(val, torch.Tensor):
                row.append(val.cpu().float().item())
            else:
                row.append(float(val))
        data.append(row)
    return v_new,data
def vocab_normalize(v):
    v_new = []
    for element in v:
        ele = {}
        values = list(element.values())
        probs = [item[0] for item in values]
        ids   = [item[1] for item in values]
        total = sum(probs)
        if total == 0:
            # 防止除零：如果全为 0，就平均分配
            norm_probs = [1.0 / len(probs)] * len(probs)
        else:
            norm_probs = [p / total for p in probs]

        # 重新组装回字典
        for (token, _), p_norm, id_val in zip(element.items(), norm_probs, ids):
            ele[token] = [p_norm, id_val]
        v_new.append(ele)
    return v_new
def vocab_softmax(v):
    v_new = []
    for element in v:
        ele = {}
        ele_values = list(element.values())
        ele_values0, ele_values1 = [], []
        for item in ele_values:
            ele_values0.append(item[0])
            ele_values1.append(item[1])
        ele_values0 = torch.softmax(torch.tensor(ele_values0), dim=0)
        for token, prob, ids in zip(element.keys(),ele_values0,ele_values1):
          ele[token] = [prob, ids]
        v_new.append(ele)

    return v_new

from typing import List, Dict, Tuple, Any

def average_and_sample_all(
    v_list,
    weights = None
):
    n_models = len(v_list)
    if n_models == 0:
        return [], [], []

    batch_size = len(v_list[0])
    if weights is None:
        weights = [1.0 / n_models] * n_models
    else:
        assert len(weights) == n_models, "weights 长度必须等于模型数量"

    next_tokens: List[str] = []
    v_avg: List[Dict[str, float]] = []
    next_token_ids= [
        [None] * batch_size for _ in range(n_models)
    ]


    for idx in range(batch_size):

        dicts = [v_list[m][idx] for m in range(n_models)]
        all_tokens = dicts[0].keys()
        avg_dict: Dict[str, float] = {}
        eos_present = False
        for token in all_tokens:
            prob_sum = 0.0
            for m in range(n_models):
                prob_sum += weights[m] * dicts[m][token][0]
            avg_dict[token] = prob_sum
            if token == "<eos>":
                eos_present = True

        v_avg.append(avg_dict)
        if eos_present:
            top3 = sorted(avg_dict.keys(), key=lambda t: avg_dict[t], reverse=True)[:3]
            if "<eos>" in top3:
                chosen = "<eos>"
            else:
                chosen = top3[0]
        else:
            chosen = max(avg_dict.keys(), key=lambda t: avg_dict[t])

        next_tokens.append(chosen)
        for m in range(n_models):
            next_token_ids[m][idx] = dicts[m][chosen][1]

    return next_tokens, v_avg, next_token_ids


def drop_token_all(
    v_list,
    t: float
):

    if not v_list:
        return []

    n_models = len(v_list)
    batch_size = len(v_list[0])

    new_v_list= [
        [dict() for _ in range(batch_size)] for _ in range(n_models)
    ]

    for idx in range(batch_size):
        v0 = v_list[0][idx]
        for token, (prob0, ids0) in v0.items():
            if prob0 > t:
                for m in range(n_models):
                    vm = v_list[m][idx]

                    if token in vm:
                        new_v_list[m][idx][token] = vm[token]
                    else:
                       pass

    return new_v_list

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
    return list_name, mask

def get_weight(data, workers_num, questions_num, original_weight, debug=False):
    if data.shape[0] != workers_num or data.shape[1] != questions_num:
        raise ValueError("The size of data and workers_num and questions_num must be equal")

    max_ite = 1000  # 降低最大迭代次数，避免卡太久
    ite = 0
    eb_change = np.inf

    beta = np.array(original_weight, dtype=float)
    e = np.sum(beta[:, None, None] * data, axis=0) / (np.sum(beta) + 1e-12)

    # 调试日志
    debug_log = []
    if debug:
        debug_log.append({
            'iteration': 0,
            'beta': beta.tolist(),
            'beta_sum': float(beta.sum()),
            'eb_change': float(eb_change),
            'e_mean': float(e.mean()),
            'e_std': float(e.std())
        })

    mask = (np.abs(data) > 1e-9)
    while ite < max_ite and eb_change > 1e-7:
        
        valid = mask & (mask.sum(axis=0, keepdims=True) == mask.shape[0]) 
        res = (data - e)**2
        res = np.where(valid, res, 0.0)
        diff_embedding = res.sum(axis=(1,2))

        # —— 温度：降温 + 上限
        med = np.median(diff_embedding) + 1e-12
        lam = 0.5 / med                # 降到原来的一半
        lam = min(lam, 5.0)            # 上限，避免过冷

        # —— softmax(-lam*dist)
        scores = -lam * diff_embedding
        scores -= scores.max()
        beta = np.exp(scores)
        beta /= beta.sum() + 1e-12

        # —— 平滑先验，防塌缩
        eps = 0.1
        beta = (1 - eps) * beta + eps * (1.0 / workers_num)

        # 归一化
        s = beta.sum()
        if s > 0:
            beta = beta / s

        e_new = np.sum(beta[:, None, None] * data, axis=0) / (np.sum(beta) + 1e-12)
        eb_change = np.sum((e_new - e) ** 2)
        e = e_new
        ite += 1
        
        # 打印进度（每100次）
        if debug and ite % 100 == 0:
            print(f"  迭代 {ite}: eb_change={eb_change:.6e}, beta={beta}")

        # 记录调试信息
        if debug:
            debug_log.append({
                'iteration': ite,
                'diff_embedding': diff_embedding.tolist(),
                'diff_median': float(med),
                'lambda': float(lam),
                'raw_scores': scores.tolist(),
                'beta': beta.tolist(),
                'beta_sum': float(beta.sum()),
                'eb_change': float(eb_change),
                'e_mean': float(e.mean()),
                'e_std': float(e.std())
            })

    # 保存调试日志
    if debug and debug_log:
        import json
        import time
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        debug_file = f"debug_weight_{timestamp}.json"
        
        converged = bool(eb_change <= 1e-7)
        print(f"权重计算完成: 迭代={ite}, eb_change={eb_change:.6e}, 收敛={'是' if converged else '否（达到最大迭代次数）'}")
        
        with open(debug_file, 'w', encoding='utf-8') as f:
            json.dump({
                'workers_num': workers_num,
                'questions_num': questions_num,
                'data_shape': list(data.shape),
                'data': data.tolist(),
                'original_weight': original_weight,
                'final_weight': beta.tolist(),
                'total_iterations': int(ite),
                'converged': converged,
                'final_eb_change': float(eb_change),
                'iterations': debug_log
            }, f, indent=2, ensure_ascii=False)
        print(f"调试日志已保存到: {debug_file}")

    return beta.tolist()
#
# def softmax(x, axis=None):
#     x_max = np.max(x, axis=axis, keepdims=True)
#     e_x = np.exp(x - x_max)
#     sum_e_x = np.sum(e_x, axis=axis, keepdims=True)
#     return e_x / sum_e_x

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def normalize(x, axis=None, eps=1e-12):
    sum_x = np.sum(x, axis=axis, keepdims=True)
    return x / (sum_x + eps)