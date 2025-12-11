"""
构建交集tokenizer - LVR论文实现

功能：
1. 计算多个模型词表的交集 V_∩
2. 自动处理 ▁/Ġ 差异
3. 自动缓存（存在就加载，不存在就构建）

推荐用法：
    from utils.build_intersection_tokenizer import get_intersection_tokenizer
    
    tok = get_intersection_tokenizer(
        tokenizer_paths=["meta-llama/Llama-2-7b-hf", "mistralai/Mistral-7B-v0.1"],
        model_names=["llama2", "mistral"]
    )
    
    encoded = tok.encode("Hello world")
"""

import os
import json
from transformers import AutoTokenizer
from tokenizers import Tokenizer, models


def get_tokenizer_cache_path(model_names, base_dir="./tokenizer_cache"):
    """
    根据model_names自动生成唯一的缓存路径
    
    Args:
        model_names: 模型名称列表（顺序敏感）
        base_dir: 缓存基础目录
        
    Returns:
        缓存路径
    """
    # 用model_names的排序组合生成唯一标识
    model_key = "_".join(sorted(model_names))
    cache_name = f"intersection_{model_key}"
    return os.path.join(base_dir, cache_name)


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
        # GPT系列用Ġ，转为▁
        return token.replace('Ġ', '▁')
    else:
        # SentencePiece本身就用▁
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
        # 转回Ġ
        return token.replace('▁', 'Ġ')
    else:
        return token


def build_intersection_tokenizer(tokenizer_paths, model_names, save_path=None):
    """
    构建交集tokenizer
    
    Args:
        tokenizer_paths: tokenizer路径列表
        model_names: 模型名称列表
        save_path: 保存路径（可选），如果提供则保存tokenizer
        
    Returns:
        新的tokenizer对象
    """
    print("=" * 60)
    print("构建交集Tokenizer")
    print("=" * 60)
    
    # Step 1: 加载原始tokenizers并检测格式
    print("\n【Step 1】加载tokenizers")
    tokenizers = []
    space_styles = []
    
    for path, name in zip(tokenizer_paths, model_names):
        tok = AutoTokenizer.from_pretrained(path)
        tokenizers.append(tok)
        
        # 自动检测空格标记风格
        style = detect_space_token(tok)
        space_styles.append(style)
        
        style_name = "▁(SentencePiece)" if style == 'spm' else "Ġ(GPT)"
        print(f"  ✓ {name}: {len(tok.get_vocab())} tokens, 格式={style_name}")
    
    # Step 2: 计算交集词表 V_∩（标准化后）
    print("\n【Step 2】计算交集词表 V_∩（自动处理格式差异）")
    vocab_sets = []
    original_vocabs = []  # 保存原始vocab用于映射
    
    for tok, name, style in zip(tokenizers, model_names, space_styles):
        original_vocab = tok.get_vocab()
        original_vocabs.append(original_vocab)
        
        # 标准化token（统一为▁）
        normalized_vocab = set()
        for token in original_vocab.keys():
            norm_token = normalize_token(token, style)
            normalized_vocab.add(norm_token)
        
        vocab_sets.append(normalized_vocab)
        print(f"  {name} 词表: {len(original_vocab)} -> 标准化后: {len(normalized_vocab)}")
    
    # 交集（在标准化后的vocab上计算）
    vocab_intersection = vocab_sets[0]
    for vocab_set in vocab_sets[1:]:
        vocab_intersection = vocab_intersection & vocab_set
    
    print(f"\n  交集大小: {len(vocab_intersection)}")
    for i, vocab_set in enumerate(vocab_sets):
        ratio = len(vocab_intersection) / len(vocab_set) * 100
        print(f"    模型{i}: {ratio:.1f}% 在交集中")
    
    # Step 3: 构建merge规则 M_∩
    print("\n【Step 3】构建merge规则 M_∩")
    base_tokenizer = tokenizers[0]
    base_style = space_styles[0]  # 使用检测到的格式
    
    # 获取基础tokenizer的backend
    backend = base_tokenizer.backend_tokenizer
    
    # 获取原始vocab和merges
    original_vocab = backend.model.get_vocab()
    
    # 只保留交集中的tokens（标准化后检查）
    filtered_vocab = {}
    for token, idx in original_vocab.items():
        norm_token = normalize_token(token, base_style)
        if norm_token in vocab_intersection:
            # 重新分配ID
            filtered_vocab[token] = len(filtered_vocab)
    
    print(f"  过滤后词表: {len(filtered_vocab)} tokens")
    
    # 获取merge rules
    merges = []
    if hasattr(backend.model, 'merges'):
        original_merges = backend.model.merges
        print(f"  原始merge规则: {len(original_merges)}")
        
        for merge_str in original_merges:
            parts = merge_str.split()
            if len(parts) == 2:
                token1, token2 = parts
                merged = token1 + token2
                
                # 标准化后检查是否在交集中
                norm_merged = normalize_token(merged, base_style)
                if norm_merged in vocab_intersection:
                    merges.append((token1, token2))
        
        print(f"  过滤后merge规则: {len(merges)}")
    
    # Step 4: 构造新tokenizer
    print("\n【Step 4】构造新tokenizer T_∩")
    
    # 创建BPE模型
    new_tokenizer = Tokenizer(models.BPE(
        vocab=filtered_vocab,
        merges=merges
    ))
    
    # 复制预处理器和解码器
    new_tokenizer.pre_tokenizer = backend.pre_tokenizer
    new_tokenizer.decoder = backend.decoder
    
    print(f"  ✓ 新tokenizer创建完成")
    print(f"  词表大小: {new_tokenizer.get_vocab_size()}")
    
    # Step 5: 保存tokenizer（如果指定了路径）
    if save_path:
        print(f"\n【Step 5】保存tokenizer到 {save_path}")
        
        # 创建目录
        os.makedirs(save_path, exist_ok=True)
        
        # 保存tokenizer
        new_tokenizer.save(os.path.join(save_path, "tokenizer.json"))
        
        # 保存元信息
        metadata = {
            "source_models": model_names,
            "source_paths": tokenizer_paths,
            "vocab_size": new_tokenizer.get_vocab_size(),
            "intersection_size": len(vocab_intersection),
            "merge_rules": len(merges)
        }
        with open(os.path.join(save_path, "metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)
        
        # 保存交集词表
        with open(os.path.join(save_path, "intersection_vocab.txt"), "w") as f:
            for token in sorted(vocab_intersection):
                f.write(token + "\n")
        
        print(f"  ✓ 已保存:")
        print(f"    - tokenizer.json")
        print(f"    - metadata.json")
        print(f"    - intersection_vocab.txt")
    
    return new_tokenizer


def load_intersection_tokenizer(load_path):
    """
    加载已保存的交集tokenizer
    
    Args:
        load_path: 保存的路径
        
    Returns:
        tokenizer对象和元信息
    """
    print(f"从 {load_path} 加载tokenizer...")
    
    # 加载tokenizer
    tokenizer_file = os.path.join(load_path, "tokenizer.json")
    if not os.path.exists(tokenizer_file):
        raise FileNotFoundError(f"找不到 {tokenizer_file}")
    
    new_tokenizer = Tokenizer.from_file(tokenizer_file)
    
    # 加载元信息
    metadata_file = os.path.join(load_path, "metadata.json")
    if os.path.exists(metadata_file):
        with open(metadata_file, "r") as f:
            metadata = json.load(f)
        print(f"  ✓ 词表大小: {metadata['vocab_size']}")
        print(f"  ✓ 源模型: {', '.join(metadata['source_models'])}")
    else:
        metadata = None
    
    return new_tokenizer, metadata


def get_intersection_tokenizer(tokenizer_paths, model_names, base_dir="./tokenizer_cache"):
    """
    自动获取交集tokenizer（自动加载或构建）
    
    如果缓存存在就加载，不存在就构建并保存
    
    Args:
        tokenizer_paths: tokenizer路径列表
        model_names: 模型名称列表
        base_dir: 缓存基础目录
        
    Returns:
        tokenizer对象
    """
    # 生成缓存路径
    cache_path = get_tokenizer_cache_path(model_names, base_dir)
    tokenizer_file = os.path.join(cache_path, "tokenizer.json")
    
    # 检查是否已存在
    if os.path.exists(tokenizer_file):
        print(f"✓ 发现缓存: {cache_path}")
        new_tokenizer, _ = load_intersection_tokenizer(cache_path)
    else:
        print(f"✗ 缓存不存在，开始构建: {cache_path}")
        new_tokenizer = build_intersection_tokenizer(
            tokenizer_paths, 
            model_names, 
            save_path=cache_path
        )
    
    return new_tokenizer

