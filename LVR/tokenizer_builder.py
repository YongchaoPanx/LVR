# tokenizer_builder.py
# Helper function to build an approximate MCV tokenizer

def build_mcv_bpe_tokenizer(*tokenizers):
    """
    Build a BPE tokenizer for V_cap by intersecting vocab strings from multiple tokenizers.
    
    For multiple tokenizers: V_cap = V1 ∩ V2 ∩ ... ∩ Vn
    Merges are filtered: M_cap = {(y1, y2) in M_ref | y1+y2 in V_cap}
    
    Args:
        *tokenizers: Variable number of tokenizers to intersect.
            - 可以是 HuggingFace 的 PreTrainedTokenizerFast
            - 也可以直接是 tokenizers.Tokenizer backend
        At least 2 required.
        
    Returns:
        tokenizers.Tokenizer: A BPE tokenizer backend with vocabulary V_cap.
    """
    if len(tokenizers) < 2:
        raise ValueError("At least 2 tokenizers are required for intersection")

    try:
        from tokenizers import Tokenizer
        from tokenizers.models import BPE
    except Exception as e:
        raise RuntimeError("Please install `tokenizers` package.") from e

    # ---------- 小工具：拿 backend（支持 HF tokenizer 或纯 backend） ----------
    def _get_backend(tok):
        if hasattr(tok, "_tokenizer"):      # HF PreTrainedTokenizerFast
            return tok._tokenizer
        if isinstance(tok, Tokenizer):      # 直接是 fast backend
            return tok
        raise TypeError(
            f"Unsupported tokenizer type {type(tok)}; "
            f"expected PreTrainedTokenizerFast or tokenizers.Tokenizer."
        )

    backends = [_get_backend(tok) for tok in tokenizers]
    models = [backend.model for backend in backends]

    # 仅支持 BPE
    if not all(isinstance(m, BPE) for m in models):
        raise NotImplementedError(
            "build_mcv_bpe_tokenizer currently only supports BPE models."
        )

    # ---------- 1) vocab 交集 ----------
    def _vocab_strings(backend):
        vocab = backend.get_vocab()  # dict[token_str -> id]
        return set(vocab.keys())

    vocab_sets = [_vocab_strings(b) for b in backends]
    vcap_set = set(vocab_sets[0])
    for vs in vocab_sets[1:]:
        vcap_set &= vs

    # ---------- 2) 把各 tokenizer 的 special tokens 尽量保留 ----------
    special_tokens = set()
    for tok, backend in zip(tokenizers, backends):
        if hasattr(tok, "all_special_tokens"):
            backend_vocab = backend.get_vocab()
            for s in tok.all_special_tokens:
                if s in backend_vocab:
                    special_tokens.add(s)
    vcap_set |= special_tokens

    # ---------- 3) 保留 single-char tokens ----------
    backend0 = backends[0]
    model0: BPE = models[0]

    vocab0 = backend0.get_vocab()
    decoder0 = backend0.decoder

    single_char_tokens = set()
    for token_str, token_id in vocab0.items():
        try:
            decoded = decoder0.decode([token_id])
        except Exception:
            continue
        if len(decoded) == 1:  # ' ', '\n', '。', '中', '’' 等
            if all(token_str in vs for vs in vocab_sets):
                single_char_tokens.add(token_str)

    if single_char_tokens:
        print(f"[INFO] Preserved {len(single_char_tokens)} single-char tokens in V_cap")
    else:
        print("[WARN] No single-char tokens were preserved; "
              "whitespace/newlines/Unicode chars may round-trip poorly.")

    vcap_set |= single_char_tokens

    vcap = sorted(vcap_set)
    if len(vcap) < 1000:
        print(
            f"[WARN] Very small intersection ({len(vcap)} tokens) from {len(tokenizers)} tokenizers; "
            f"ensure the models use comparable BPEs."
        )

    # ---------- 4) 从 Hugging Face Hub 尝试下载 merges.txt ----------
    merges = []

    def _try_load_merges_from_hub(model_id: str):
        """返回 list[tuple[str,str]] 或 []"""
        try:
            from huggingface_hub import hf_hub_download
        except ImportError:
            print("[WARN] huggingface_hub not installed, cannot download merges.txt")
            return []

        import os

        try:
            merges_path = hf_hub_download(model_id, "merges.txt", repo_type="model")
        except Exception as e:
            print(f"[WARN] Could not download merges.txt from {model_id}: {e}")
            return []

        out = []
        try:
            with open(merges_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    parts = line.split()
                    if len(parts) == 2:
                        out.append((parts[0], parts[1]))
        except Exception as e:
            print(f"[WARN] Failed to parse merges.txt from {model_id}: {e}")
            return []

        print(f"[INFO] Loaded {len(out)} merges from {model_id}/merges.txt")
        return out

    model_id = None
    if hasattr(tokenizers[0], "name_or_path"):
        model_id = tokenizers[0].name_or_path
    elif hasattr(tokenizers[0], "model_id"):
        model_id = tokenizers[0].model_id

    # 先尝试当前模型 ID（比如 Qwen/Qwen2.5-3B-Instruct）
    if model_id:
        merges = _try_load_merges_from_hub(model_id)

        # 如果是 "*-Instruct" 或 "*-Chat" 这种，且没拿到 merges，再试 base 模型
        if (not merges) and isinstance(model_id, str):
            for suffix in ["-Instruct", "-Chat", "-chat", "-instruction"]:
                if model_id.endswith(suffix):
                    base_id = model_id[: -len(suffix)]
                    print(f"[INFO] Trying base model for merges: {base_id}")
                    merges = _try_load_merges_from_hub(base_id)
                    if merges:
                        break

    # ---------- 5) 如果 Hub 也拿不到，就退回 tokenizer 自己的 merges（如果有的话） ----------
    if not merges:
        if hasattr(model0, "get_merges"):
            try:
                merges = list(model0.get_merges())
            except TypeError:
                merges = list(model0.get_merges())
        elif hasattr(model0, "merges"):
            merges = list(model0.merges)

    if not merges:
        raise NotImplementedError(
            f"Cannot obtain merges from tokenizer or Hugging Face Hub (model_id={model_id}). "
            "Cannot build a theoretically aligned V_cap tokenizer. "
            "Please ensure the model (or its base model) has merges.txt "
            "or provide a prebuilt V_cap tokenizer."
        )

    # ---------- 6) 先构建 vocab_cap，再用它来过滤 merges ----------
    # 注意：先有 vocab_cap，再过滤 merges，保证所有 merges token 都在 vocab 里
    vocab_cap = {tok_str: i for i, tok_str in enumerate(vcap)}
    vocab_keys = set(vocab_cap.keys())

    filtered_merges = []
    oov_tokens = set()  # 记录被丢弃的 merge 里用到但不在 vocab 的 token（调试用）

    for m in merges:
        if isinstance(m, tuple) and len(m) == 2:
            y1, y2 = m
        else:
            try:
                y1, y2 = m.split()
            except Exception:
                continue

        merged = y1 + y2

        # 三个 token 都必须在 vocab_keys 里，否则这条 merge 会导致 "Token xxx out of vocabulary"
        if (y1 in vocab_keys) and (y2 in vocab_keys) and (merged in vocab_keys):
            filtered_merges.append((y1, y2))
        else:
            # 记录一下哪些 token 被丢弃，方便 debug（可以不打印）
            if y1 not in vocab_keys:
                oov_tokens.add(y1)
            if y2 not in vocab_keys:
                oov_tokens.add(y2)
            if merged not in vocab_keys:
                oov_tokens.add(merged)

    print(f"[INFO] Kept {len(filtered_merges)} merges after filtering")
    if oov_tokens:
        print(f"[INFO] Dropped {len(oov_tokens)} tokens from merges because they are not in V_cap "
              f"(example: {list(oov_tokens)[:10]})")

    # ---------- 7) 构建最终 BPE 模型 ----------
    model_cap = BPE(vocab=vocab_cap, merges=filtered_merges, unk_token=None)
    tk_cap = Tokenizer(model_cap)


    # ---------- 8) 复用第一个 tokenizer 的 pipeline ----------
    tk_cap.normalizer = backend0.normalizer
    tk_cap.pre_tokenizer = backend0.pre_tokenizer
    tk_cap.decoder = backend0.decoder
    tk_cap.post_processor = backend0.post_processor
     # ---------- 9) 尝试给 V_cap 设置 eos_token / eos_token_id ----------
    # 从输入的 tokenizer 里收集可能的 EOS 字符串
    eos_candidates = []
    for tok in tokenizers:
        eos_str = None
        try:
            if hasattr(tok, "eos_token") and tok.eos_token:
                eos_str = tok.eos_token
            elif hasattr(tok, "eos_token_id") and tok.eos_token_id is not None:
                # 把 eos_token_id 转成字符串（注意这里只是 best-effort）
                if hasattr(tok, "convert_ids_to_tokens"):
                    eos_str = tok.convert_ids_to_tokens(tok.eos_token_id)
        except Exception:
            pass
        if eos_str:
            eos_candidates.append(eos_str)

    # 从 candidate 里选一个既在 V_cap vocab 里的 EOS token
    eos_str_cap = None
    for s in eos_candidates:
        if s in vocab_cap:  # vocab_cap 的 key 就是 token string
            eos_str_cap = s
            break

    if eos_str_cap is not None:
        eos_id_cap = vocab_cap[eos_str_cap]
        # 给 tk_cap 挂上属性，方便上层代码使用
        tk_cap.eos_token = eos_str_cap
        tk_cap.eos_token_id = eos_id_cap
        # 如果你后面可能用到 pad/unk 也可以类似挂一下
        # tk_cap.pad_token = ...
        # tk_cap.pad_token_id = ...
        print(f"[INFO] Set V_cap EOS token: '{eos_str_cap}' (id={eos_id_cap})")
    else:
        print("[WARN] Could not determine a common EOS token for V_cap; "
              "greedy_decode will not be able to early-stop on EOS.")

    return tk_cap
