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

def ensemble_decoding(generate_v_queue:queue.Queue,ensemble_dict,weight):
    """原始ensemble方法（Union词表，允许路径分叉）"""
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
    weight=get_weight(datas,len(model_names),len(vu),weight)
    next_tokens,v_avg,next_token_ids=average_and_sample_all(v_updates,weight)
    eos=torch.tensor([t=="<eos>" for t in next_tokens])
    for model_name,token_ids in zip(model_names,next_token_ids):
        ensemble_dict[model_name]=(token_ids,eos)
    return  weight


def lvr_ensemble_decoding(
    generate_v_queue: queue.Queue,
    intersection_vocab: set,
    weight: list,
    top_k: int = 1000
):
    """
    LVR Ensemble解码（交集词表，统一路径）
    
    所有模型使用同一个next_token继续生成
    
    Args:
        generate_v_queue: 队列，包含(model_name, tokenizer, logits, v)
        intersection_vocab: 交集词表
        weight: 模型权重
        top_k: Top-K筛选
        
    Returns:
        next_token_ids_dict: {model_name: token_ids} 每个模型的token ID (shape=(batch,))
        log_probs: log概率, shape=(batch,)
        eos_mask: EOS标记, shape=(batch,)
        updated_weight: 更新后的权重
    """
    # 1. 收集所有模型的输出
    model_names = []
    tokenizers = []
    logits_list = []
    v_list = []
    
    while not generate_v_queue.empty():
        model_name, tokenizer, logit, v = generate_v_queue.get()
        model_names.append(model_name)
        tokenizers.append(tokenizer)
        logits_list.append(logit)
        v_list.append(v)
    
    if not model_names:
        return {}, torch.tensor([]), torch.tensor([]), weight
    
    batch_size = logits_list[0].shape[0]
    n_models = len(model_names)
    
    # 2. 使用efficient_lvr_with_intersection约减到交集
    reduced_v_list = efficient_lvr_with_intersection(
        v_list, intersection_vocab, tokenizers, logits_list, model_names, top_k
    )
    
    # 3. Weighted average ensemble
    next_tokens_list = []  # List[str] - 每个batch的chosen token (normalized)
    next_token_ids_dict = {name: [] for name in model_names}  # {model: List[int]}
    log_probs_list = []
    eos_mask_list = []
    
    for idx in range(batch_size):
        # 收集该位置所有模型的约减词表
        reduced_vocabs = [reduced_v_list[m][idx] for m in range(n_models)]
        
        # Ensemble（加权平均）
        ensemble_probs = {}
        for token in reduced_vocabs[0].keys():  # 交集中的tokens
            prob_sum = 0.0
            for m in range(n_models):
                if token in reduced_vocabs[m]:
                    prob_sum += weight[m] * reduced_vocabs[m][token][0]
            ensemble_probs[token] = prob_sum
        
        # 归一化
        total = sum(ensemble_probs.values())
        if total > 0:
            ensemble_probs = {k: v/total for k, v in ensemble_probs.items()}
        
        # 采样（greedy）
        if "<eos>" in ensemble_probs:
            # 检查eos是否在top-3
            top3 = sorted(ensemble_probs.items(), key=lambda x: x[1], reverse=True)[:3]
            top3_tokens = [t for t, _ in top3]
            chosen_token = "<eos>" if "<eos>" in top3_tokens else top3_tokens[0]
        else:
            chosen_token = max(ensemble_probs.items(), key=lambda x: x[1])[0]
        
        next_tokens_list.append(chosen_token)
        
        # Log概率
        log_prob = torch.log(torch.tensor(ensemble_probs.get(chosen_token, 1e-10)))
        log_probs_list.append(log_prob)
        
        # EOS检测
        is_eos = (chosen_token == "<eos>")
        eos_mask_list.append(is_eos)
        
        # 获取每个模型的原始token ID
        for m, model_name in enumerate(model_names):
            if chosen_token in reduced_vocabs[m]:
                token_ids = reduced_vocabs[m][chosen_token][1]  # List[int]
                next_token_ids_dict[model_name].append(token_ids)
            else:
                # Fallback：如果某个模型没有这个token（理论上不应发生）
                tokenizer = tokenizers[m]
                next_token_ids_dict[model_name].append([tokenizer.unk_token_id])
    
    # 4. 转换为tensor
    log_probs = torch.stack(log_probs_list)
    eos_mask = torch.tensor(eos_mask_list, dtype=torch.bool)
    
    # 5. 更新权重（可选）
    # TODO: 这里可以根据模型表现动态调整权重
    updated_weight = weight
    
    return next_token_ids_dict, log_probs, eos_mask, updated_weight

class LVRCache:
    """
    跨step的LVR缓存: C_{V,V_sub}(y_{1:k+1})
    
    存储从原词表V到子词表V_sub的概率转换结果
    """
    def __init__(self):
        self.cache = {}  # {(y1, y2, ..., yk): {token: prob}}
    
    def get(self, history_tuple, batch_idx=0):
        """
        获取缓存的概率分布
        
        Args:
            history_tuple: tuple - 历史生成序列 (y1, y2, ..., yk)
            batch_idx: int - batch索引
        
        Returns:
            Dict[str, float] or None - 缓存的概率分布
        """
        key = (batch_idx, history_tuple)
        return self.cache.get(key)
    
    def set(self, history_tuple, prob_dist, batch_idx=0):
        """
        存储概率分布到缓存
        
        Args:
            history_tuple: tuple - 历史生成序列
            prob_dist: Dict[str, float] - 概率分布
            batch_idx: int - batch索引
        """
        key = (batch_idx, history_tuple)
        self.cache[key] = prob_dist
    
    def clear(self):
        """清空缓存"""
        self.cache.clear()

def ensemble_decoding_with_intersection(generate_v_queue:queue.Queue, ensemble_dict, weight, top_k=1000, cache=None):
    """
    基于交集词表的ensemble解码 (Algorithm 2)
    
    Args:
        generate_v_queue: 模型输出队列
        ensemble_dict: ensemble结果字典
        weight: 模型权重
        top_k: Top-K筛选数量
        cache: LVRCache - 跨step缓存（可选）
    
    Returns:
        weight: 更新后的权重
        
    Example:
        # 初始化缓存（在生成循环外）
        lvr_cache = LVRCache()
        
        # 在每个step使用
        for step in range(max_length):
            weight = ensemble_decoding_with_intersection(
                generate_v_queue, ensemble_dict, weight, 
                top_k=1000, cache=lvr_cache
            )
    """
    model_names = []
    v_list = []
    logits = []
    tokenizers = []
    
    # 收集所有模型输出
    while not generate_v_queue.empty():
        model_name, tokenizer, logit, v = generate_v_queue.get()
        model_names.append(model_name)
        v_list.append(v)
        logits.append(logit)
        tokenizers.append(tokenizer)
    
    # 1. 计算交集词表（只在第一次计算，后续可以复用）
    intersection_vocab = get_vocab_intersection_from_tokenizers(tokenizers, model_names)
    
    if not intersection_vocab:
        print("Warning: No intersection vocabulary found, falling back to union method")
        # 需要重新构造queue
        for model_name, tokenizer, logit, v in zip(model_names, tokenizers, logits, v_list):
            generate_v_queue.put((model_name, tokenizer, logit, v))
        return ensemble_decoding(generate_v_queue, ensemble_dict, weight)
    
    # 2. 使用算法2进行高效的LVR约减
    reduced_v_list = efficient_lvr_with_intersection(
        v_list, intersection_vocab, tokenizers, logits, model_names, top_k
    )
    
    # 3. 如果使用缓存，可以在这里检查和存储
    # 注意：当前实现是单step的，真正的缓存需要记录历史序列
    # TODO: 实现完整的历史序列缓存机制
    
    # 4. 构建数据用于权重计算
    datas = []
    for reduced_v in reduced_v_list:
        data = []
        for idx, v in enumerate(reduced_v):
            row = []
            for token in intersection_vocab:
                if token in v:
                    prob = v[token][0]
                    if isinstance(prob, torch.Tensor):
                        row.append(prob.cpu().float().item())
                    else:
                        row.append(float(prob))
                else:
                    row.append(0.0)  # 不在交集词表中的token概率为0
            data.append(row)
        datas.append(data)
    
    # 5. 计算权重
    datas = pad_to_ndarray(datas)
    weight = get_weight(datas, len(model_names), len(intersection_vocab), weight)
    
    # 6. Ensemble采样
    next_tokens, v_avg, next_token_ids = average_and_sample_all(reduced_v_list, weight)
    
    # 7. 处理EOS
    eos = torch.tensor([t == "<eos>" for t in next_tokens])
    for model_name, token_ids in zip(model_names, next_token_ids):
        ensemble_dict[model_name] = (token_ids, eos)
    
    return weight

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

def detect_space_token(tokenizer):
    """
    自动检测tokenizer使用的空格标记（▁ 或 Ġ）
    
    Args:
        tokenizer: HuggingFace tokenizer
        
    Returns:
        'spm' (▁) 或 'gpt' (Ġ)
    """
    vocab = tokenizer.get_vocab()
    
    # 检查常见的空格token
    for token in vocab.keys():
        if '▁' in token:
            return 'spm'  # SentencePiece style (Llama/Mistral)
        if 'Ġ' in token:
            return 'gpt'  # GPT style
    
    # 默认假设是SentencePiece
    return 'spm'


def normalize_token(token, space_style):
    """
    统一token表示：统一为▁
    
    Args:
        token: 原始token
        space_style: 'spm'（用▁）或 'gpt'（用Ġ）
        
    Returns:
        标准化后的token
    """
    if space_style == 'gpt':
        return token.replace('Ġ', '▁')
    else:
        return token


def denormalize_token(token, space_style):
    """
    还原token表示：根据style转回原格式
    
    Args:
        token: 标准化的token
        space_style: 'spm' 或 'gpt'
        
    Returns:
        还原后的token
    """
    if space_style == 'gpt':
        return token.replace('▁', 'Ġ')
    else:
        return token


def get_vocab_intersection_from_tokenizers(tokenizers, model_names):
    """
    从tokenizers获取词表交集（自动检测格式）
    
    Args:
        tokenizers: tokenizer列表
        model_names: 模型名称列表（用于日志）
        
    Returns:
        Set[str]: normalized后的交集词表
    """
    if not tokenizers:
        return set()
    
    normalized_sets = []
    
    for tokenizer, model_name in zip(tokenizers, model_names):
        # 自动检测格式
        space_style = detect_space_token(tokenizer)
        
        # 获取tokenizer的完整词表
        vocab = tokenizer.get_vocab()
        
        # 统一token表示后加入set
        normalized_set = {
            normalize_token(tok, space_style)
            for tok in vocab.keys()
        }
        normalized_sets.append(normalized_set)
    
    # 计算交集（返回set以提高查找速度）
    intersection_vocab = set.intersection(*normalized_sets) if normalized_sets else set()
    
    print(f"[LVR] 词表交集: {len(intersection_vocab)} tokens")
    for i, tokenizer in enumerate(tokenizers):
        size = len(tokenizer.get_vocab())
        ratio = len(intersection_vocab) / size * 100 if size > 0 else 0
        style = detect_space_token(tokenizer)
        style_name = "▁(SPM)" if style == 'spm' else "Ġ(GPT)"
        print(f"  模型{i} ({model_names[i]}): 词表={size}, 覆盖率={ratio:.1f}%, 格式={style_name}")
    
    return intersection_vocab

def efficient_lvr_with_intersection(v_list, intersection_vocab, tokenizers, logits_list, model_names, top_k=1000):
    """
    算法2: 基于交集词表的高效LVR
    
    Args:
        v_list: List[List[Dict]] - 每个模型的token概率字典
        intersection_vocab: List[str] - 交集词表
        tokenizers: List - tokenizers列表
        logits_list: List - 每个模型的logits
        model_names: List[str] - 模型名称列表
        top_k: int - Top-K筛选数量
    
    Returns:
        List[Dict[str, Tuple[float, List[int]]]] - 每个模型的约减后词表
    """
    if not v_list or not intersection_vocab:
        return v_list
    
    batch_size = len(v_list[0])
    n_models = len(v_list)
    reduced_v_list = []
    
    # 将交集词表转为set以加速查找
    intersection_set = set(intersection_vocab)
    
    for model_idx, (v, tokenizer, logits, model_name) in enumerate(zip(v_list, tokenizers, logits_list, model_names)):
        # 自动检测当前tokenizer的格式
        space_style = detect_space_token(tokenizer)
        
        reduced_v = []
        
        for idx in range(batch_size):
            v_token = v[idx]
            logit_ele = logits[idx]
            
            # 1. 计算原词表top-K概率 (Algorithm 2 Line 2)
            probs = torch.softmax(logit_ele, dim=-1)
            top_k_probs, top_k_indices = torch.topk(probs, k=min(top_k, len(probs)))
            
            # 2. 初始化概率聚合字典 S (Algorithm 2 Line 13)
            S = {}
            
            # 3. 遍历Top-K tokens进行概率聚合 (Algorithm 2 Lines 14-16)
            for prob, token_id in zip(top_k_probs, top_k_indices):
                token_id_int = token_id.item()
                
                # 获取原始token（保持tokenizer原始格式）
                if token_id_int == tokenizer.eos_token_id:
                    orig_token = "<eos>"
                else:
                    orig_token = tokenizer.convert_ids_to_tokens(token_id_int)
                
                # 标准化为交集词表token（统一格式）
                norm_token = normalize_token(orig_token, space_style)
                
                # 如果在交集词表中，聚合概率 (Algorithm 2 Line 16)
                if norm_token in intersection_set:
                    if norm_token not in S:
                        S[norm_token] = {'prob': 0.0, 'ids': [token_id_int]}
                    
                    # 概率聚合: S[y_{k+1}] += p_V(x_{t+1})
                    S[norm_token]['prob'] += prob.item()
            
            # 4. 构建filtered_v字典
            filtered_v = {}
            for norm_token, data in S.items():
                filtered_v[norm_token] = (data['prob'], data['ids'])
            
            # 5. 概率归一化 (Algorithm 2 Lines 19-20)
            # C_{V,V_sub}(y_{k+1}) = S[y_{k+1}] / sum(S)
            if filtered_v:
                total_prob = sum(v[0] for v in filtered_v.values())
                if total_prob > 0:
                    for token in filtered_v:
                        prob, ids = filtered_v[token]
                        filtered_v[token] = (prob / total_prob, ids)
            
            reduced_v.append(filtered_v)
        
        reduced_v_list.append(reduced_v)
    
    return reduced_v_list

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

def get_weight(data, workers_num, questions_num, original_weight):
    if data.shape[0] != workers_num or data.shape[1] != questions_num:
        raise ValueError("The size of data and workers_num and questions_num must be equal")

    max_ite = 10000
    ite = 0
    eb_change = np.inf

    beta = np.array(original_weight, dtype=float)
    e = np.sum(beta[:, None, None] * data, axis=0) / (np.sum(beta) + 1e-12)

    def sigmoid(x):
        # 稳定版 sigmoid
        # 对正负分开，避免溢出
        out = np.empty_like(x, dtype=float)
        pos = x >= 0
        neg = ~pos
        out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
        expx = np.exp(x[neg])
        out[neg] = expx / (1.0 + expx)
        return out

    while ite <= max_ite and eb_change > 1e-7:
        diff_embedding = np.sum((data - e) ** 2, axis=(1, 2))

        # D) Sigmoid(-lambda * distance)
        med = np.median(diff_embedding) + 1e-12
        lam = 1.0 / med
        raw = -lam * diff_embedding
        beta = sigmoid(raw)
        beta = np.nan_to_num(beta, nan=0.0, posinf=1.0, neginf=0.0)

        # 归一化
        s = beta.sum()
        if s > 0:
            beta = beta / s

        e_new = np.sum(beta[:, None, None] * data, axis=0) / (np.sum(beta) + 1e-12)
        eb_change = np.sum((e_new - e) ** 2)
        e = e_new
        ite += 1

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