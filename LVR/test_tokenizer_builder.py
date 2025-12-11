#!/usr/bin/env python3
"""
测试 build_mcv_bpe_tokenizer 函数

测试内容：
1. 基本的 tokenizer 合并功能
2. 往返一致性（round-trip consistency）
3. 单字符 token 的保留
4. EOS token 的处理
5. 与原始 tokenizer 的对比
"""

import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from transformers import AutoTokenizer
from LVR.tokenizer_builder import build_mcv_bpe_tokenizer
from LVR.utils import text_to_ids, ids_to_text


def test_basic_merge():
    """测试基本的 tokenizer 合并功能"""
    print("=" * 60)
    print("测试 1: 基本的 tokenizer 合并功能")
    print("=" * 60)
    
    # 加载两个 tokenizer（示例：使用较小的模型）
    try:
        tokenizer1 = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct", trust_remote_code=True)
        tokenizer2 = AutoTokenizer.from_pretrained("tiiuae/falcon-7b-instruct", trust_remote_code=True)
    except Exception as e:
        print(f"[SKIP] 无法加载 tokenizer: {e}")
        print("请修改为可用的 tokenizer 路径")
        return None
    
    print(f"\nTokenizer1 词表大小: {len(tokenizer1.get_vocab())}")
    print(f"Tokenizer2 词表大小: {len(tokenizer2.get_vocab())}")
    
    # 构建交集 tokenizer
    print("\n构建交集 tokenizer...")
    try:
        tokenizer_cap = build_mcv_bpe_tokenizer(tokenizer1, tokenizer2)
        print(f"✓ 交集 tokenizer 构建成功")
        
        # 获取词表大小
        if hasattr(tokenizer_cap, 'get_vocab_size'):
            vocab_size = tokenizer_cap.get_vocab_size()
        else:
            vocab_size = len(tokenizer_cap.get_vocab())
        print(f"V_cap 词表大小: {vocab_size}")
        
        return tokenizer1, tokenizer2, tokenizer_cap
    except Exception as e:
        print(f"✗ 构建失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_round_trip_consistency(tokenizer1, tokenizer2, tokenizer_cap):
    """测试往返一致性"""
    print("\n" + "=" * 60)
    print("测试 2: 往返一致性（Round-trip Consistency）")
    print("=" * 60)
    
    test_texts = [
        "Hello world",
        "Janet's ducks",
        "Question: Janet's ducks lay 16 eggs per day.\nLet's think step by step\n",
        "The farmers' market",
        "中文测试",
        "Hello\nworld\n",
    ]
    
    print("\n测试文本往返转换:")
    print("-" * 60)
    
    all_passed = True
    for text in test_texts:
        # 测试 tokenizer_cap
        try:
            ids_cap = text_to_ids(tokenizer_cap, text)
            roundtrip_cap = ids_to_text(tokenizer_cap, ids_cap)
            match_cap = (text == roundtrip_cap)
        except Exception as e:
            roundtrip_cap = f"[ERROR: {e}]"
            match_cap = False
        
        # 测试 tokenizer1（作为参考）
        try:
            ids1 = text_to_ids(tokenizer1, text)
            roundtrip1 = ids_to_text(tokenizer1, ids1)
            match1 = (text == roundtrip1)
        except Exception as e:
            roundtrip1 = f"[ERROR: {e}]"
            match1 = False
        
        # 测试 tokenizer2（作为参考）
        try:
            ids2 = text_to_ids(tokenizer2, text)
            roundtrip2 = ids_to_text(tokenizer2, ids2)
            match2 = (text == roundtrip2)
        except Exception as e:
            roundtrip2 = f"[ERROR: {e}]"
            match2 = False
        
        status_cap = "✓" if match_cap else "✗"
        status1 = "✓" if match1 else "✗"
        status2 = "✓" if match2 else "✗"
        
        print(f"\n原文: {repr(text)}")
        print(f"  Tokenizer1: {status1} {repr(roundtrip1)}")
        print(f"  Tokenizer2: {status2} {repr(roundtrip2)}")
        print(f"  V_cap:      {status_cap} {repr(roundtrip_cap)}")
        
        if not match_cap:
            all_passed = False
            # 显示差异
            if text != roundtrip_cap:
                print(f"  差异: 原文长度={len(text)}, 往返长度={len(roundtrip_cap)}")
                # 找出第一个不同的字符
                for i, (c1, c2) in enumerate(zip(text, roundtrip_cap)):
                    if c1 != c2:
                        print(f"    位置 {i}: '{c1}' (U+{ord(c1):04X}) vs '{c2}' (U+{ord(c2):04X})")
                        break
    
    if all_passed:
        print("\n✓ 所有测试文本往返转换一致")
    else:
        print("\n✗ 部分测试文本往返转换不一致")
    
    return all_passed


def test_single_char_tokens(tokenizer1, tokenizer2, tokenizer_cap):
    """测试单字符 token 的保留"""
    print("\n" + "=" * 60)
    print("测试 3: 单字符 token 的保留")
    print("=" * 60)
    
    # 测试一些常见的单字符
    test_chars = ["'", "'", '"', '"', "\n", "\t", " ", "。", "，", "a", "A"]
    
    print("\n测试单字符 token:")
    print("-" * 60)
    
    for char in test_chars:
        try:
            # 检查是否能在 V_cap 中编码
            ids_cap = text_to_ids(tokenizer_cap, char)
            decoded_cap = ids_to_text(tokenizer_cap, ids_cap)
            match_cap = (char == decoded_cap)
            
            # 检查是否在原始 tokenizer 中
            ids1 = text_to_ids(tokenizer1, char)
            decoded1 = ids_to_text(tokenizer1, ids1)
            match1 = (char == decoded1)
            
            ids2 = text_to_ids(tokenizer2, char)
            decoded2 = ids_to_text(tokenizer2, ids2)
            match2 = (char == decoded2)
            
            status = "✓" if match_cap else "✗"
            print(f"  '{char}' (U+{ord(char):04X}): {status} "
                  f"V_cap={match_cap}, T1={match1}, T2={match2}")
        except Exception as e:
            print(f"  '{char}' (U+{ord(char):04X}): ✗ ERROR: {e}")


def test_vocab_intersection(tokenizer1, tokenizer2, tokenizer_cap):
    """测试词表交集"""
    print("\n" + "=" * 60)
    print("测试 4: 词表交集")
    print("=" * 60)
    
    vocab1 = set(tokenizer1.get_vocab().keys())
    vocab2 = set(tokenizer2.get_vocab().keys())
    vocab_cap = set(tokenizer_cap.get_vocab().keys())
    
    intersection = vocab1 & vocab2
    
    print(f"\nTokenizer1 词表大小: {len(vocab1)}")
    print(f"Tokenizer2 词表大小: {len(vocab2)}")
    print(f"理论交集大小: {len(intersection)}")
    print(f"V_cap 词表大小: {len(vocab_cap)}")
    
    # 检查 V_cap 是否是交集的超集
    if intersection.issubset(vocab_cap):
        print("✓ V_cap 包含理论交集")
    else:
        missing = intersection - vocab_cap
        print(f"✗ V_cap 缺少 {len(missing)} 个交集 token")
        if len(missing) <= 10:
            print(f"  缺少的 token: {list(missing)[:10]}")
    
    # 检查是否有额外的 token（单字符 token 等）
    extra = vocab_cap - intersection
    if extra:
        print(f"\nV_cap 额外包含 {len(extra)} 个 token（可能是单字符 token 或 EOS）")
        if len(extra) <= 20:
            print(f"  额外的 token 示例: {list(extra)[:20]}")


def test_encoding_decoding(tokenizer1, tokenizer2, tokenizer_cap):
    """测试编码和解码的一致性"""
    print("\n" + "=" * 60)
    print("测试 5: 编码和解码的一致性")
    print("=" * 60)
    
    test_text = "Question: Janet's ducks lay 16 eggs per day.\nLet's think step by step\n"
    
    print(f"\n测试文本: {repr(test_text)}")
    print("-" * 60)
    
    # 编码
    try:
        ids1 = text_to_ids(tokenizer1, test_text)
        ids2 = text_to_ids(tokenizer2, test_text)
        ids_cap = text_to_ids(tokenizer_cap, test_text)
        
        print(f"\n编码结果:")
        print(f"  Tokenizer1: {len(ids1)} tokens")
        print(f"  Tokenizer2: {len(ids2)} tokens")
        print(f"  V_cap:      {len(ids_cap)} tokens")
        
        # 解码
        decoded1 = ids_to_text(tokenizer1, ids1)
        decoded2 = ids_to_text(tokenizer2, ids2)
        decoded_cap = ids_to_text(tokenizer_cap, ids_cap)
        
        print(f"\n解码结果:")
        print(f"  Tokenizer1: {repr(decoded1)}")
        print(f"  Tokenizer2: {repr(decoded2)}")
        print(f"  V_cap:      {repr(decoded_cap)}")
        
        # 检查一致性
        match1 = (test_text == decoded1)
        match2 = (test_text == decoded2)
        match_cap = (test_text == decoded_cap)
        
        print(f"\n往返一致性:")
        print(f"  Tokenizer1: {'✓' if match1 else '✗'}")
        print(f"  Tokenizer2: {'✓' if match2 else '✗'}")
        print(f"  V_cap:      {'✓' if match_cap else '✗'}")
        
        if not match_cap:
            print(f"\n差异分析:")
            print(f"  原文长度: {len(test_text)}")
            print(f"  往返长度: {len(decoded_cap)}")
            # 逐字符比较
            for i in range(min(len(test_text), len(decoded_cap))):
                if test_text[i] != decoded_cap[i]:
                    print(f"  位置 {i}: '{test_text[i]}' (U+{ord(test_text[i]):04X}) "
                          f"vs '{decoded_cap[i]}' (U+{ord(decoded_cap[i]):04X})")
                    break
            if len(test_text) != len(decoded_cap):
                print(f"  长度不同: {len(test_text)} vs {len(decoded_cap)}")
        
    except Exception as e:
        print(f"✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()


def main():
    """主测试函数"""
    print("=" * 60)
    print("build_mcv_bpe_tokenizer 测试套件")
    print("=" * 60)
    
    # 测试 1: 基本合并
    result = test_basic_merge()
    if result is None:
        print("\n[SKIP] 基本合并测试跳过，无法继续后续测试")
        return
    
    tokenizer1, tokenizer2, tokenizer_cap = result
    
    # 测试 2: 往返一致性
    test_round_trip_consistency(tokenizer1, tokenizer2, tokenizer_cap)
    
    # 测试 3: 单字符 token
    test_single_char_tokens(tokenizer1, tokenizer2, tokenizer_cap)
    
    # 测试 4: 词表交集
    test_vocab_intersection(tokenizer1, tokenizer2, tokenizer_cap)
    
    # 测试 5: 编码解码一致性
    test_encoding_decoding(tokenizer1, tokenizer2, tokenizer_cap)
    
    print("\n" + "=" * 60)
    print("测试完成")
    print("=" * 60)


if __name__ == "__main__":
    main()

