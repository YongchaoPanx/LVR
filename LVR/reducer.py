# reducer.py
# LVRReducer: Lossless Vocabulary Reduction at inference-time

from __future__ import annotations
from collections import defaultdict
from typing import Dict, List, Optional, Tuple
import math

import torch
from transformers import AutoModelForCausalLM

from .caches import LVRCaches
from .utils import ids_to_text, logsumexp_pair, normalize_logprobs, text_to_ids


class LVRReducer:
    """
    Lossless Vocabulary Reduction at inference-time (Algorithm 2).
    Maps model over V to next-token distribution over V_sub via nested tokenization.

    References: Algorithm 2 and Section 3 of the paper (Efficient LVR).  [cite]
    """

    def __init__(
        self,
        model: AutoModelForCausalLM,
        tokenizer_V,  # native tokenizer T_V
        tokenizer_Vsub,  # sub-vocab tokenizer T_{V_sub} (e.g., MCV tokenizer)
        device: Optional[str] = None,
        top_k: int = 300,  # K in Algorithm 2
        dtype: torch.dtype = torch.float32,
    ):
        self.model = model.eval()
        self.tokenizer_V = tokenizer_V
        self.tokenizer_Vsub = tokenizer_Vsub
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.top_k = top_k
        self.dtype = dtype

        # 缓存 EOS token ID，用于特殊处理
        self.eos_id_V = None
        self.eos_id_Vsub = None
        try:
            if hasattr(tokenizer_V, 'eos_token_id') and tokenizer_V.eos_token_id is not None:
                self.eos_id_V = tokenizer_V.eos_token_id
            elif hasattr(tokenizer_V, 'eos_token') and tokenizer_V.eos_token:
                self.eos_id_V = tokenizer_V.convert_tokens_to_ids(tokenizer_V.eos_token)
        except Exception:
            pass
        
        try:
            if hasattr(tokenizer_Vsub, 'eos_token_id') and tokenizer_Vsub.eos_token_id is not None:
                self.eos_id_Vsub = tokenizer_Vsub.eos_token_id
            elif hasattr(tokenizer_Vsub, 'eos_token') and tokenizer_Vsub.eos_token:
                self.eos_id_Vsub = tokenizer_Vsub.convert_tokens_to_ids(tokenizer_Vsub.eos_token)
        except Exception:
            pass

        # 如果模型已经使用device_map分配，不需要再移动
        # 否则移动到指定设备
        if not hasattr(self.model, 'hf_device_map') or self.model.hf_device_map is None:
            self.model.to(self.device, dtype=self.dtype)

    def _retok_V_to_Vsub(self, v_ids) -> List[int]:
        """Nested tokenization: [x_{1:T}]_{V->V_sub} = concat([[x_t]_A]_{V_sub} for x_t in x_{1:T})"""
        result = []
        for x_t in v_ids:
            txt = ids_to_text(self.tokenizer_V, [x_t])
            result.extend(text_to_ids(self.tokenizer_Vsub, txt))
        return result

    def _retok_single_V_to_Vsub_first(self, x_id: int) -> int:
        """First sub-token of [x]_{V_sub}"""
        # 0. 优先处理 EOS：在 ID 空间里直接映射（避免 decode 成空串导致丢失）
        if self.eos_id_V is not None and self.eos_id_Vsub is not None and x_id == self.eos_id_V:
            return self.eos_id_Vsub

        # 1. 正常 decode → encode
        txt = ids_to_text(self.tokenizer_V, [x_id])

        # 2. 对"空文本 / 纯空白 / 控制字符"统一走 OOV_guard
        # 但如果是 EOS（即使 decode 成空串），也要优先返回 EOS
        if not txt or txt.strip() == "":
            # 检查是否可能是 EOS（某些 tokenizer 的 EOS decode 成空串）
            if self.eos_id_V is not None and x_id == self.eos_id_V and self.eos_id_Vsub is not None:
                return self.eos_id_Vsub
            # 否则走 OOV_guard
            return self._OOV_guard(x_id, txt)

        # 3. 正常 encode 到 V_sub
        y_ids = text_to_ids(self.tokenizer_Vsub, txt)
        if len(y_ids) > 0:
            return y_ids[0]
        else:
            # encode 失败（V_sub 里没有对应 token），再兜底
            # 但如果是 EOS，优先返回 EOS
            if self.eos_id_V is not None and x_id == self.eos_id_V and self.eos_id_Vsub is not None:
                return self.eos_id_Vsub
            return self._OOV_guard(x_id, txt)


    def _OOV_guard(self, x_id: int, txt: str) -> int:
        """
        Handle OOV (Out-Of-Vocabulary) cases when re-tokenization returns empty.
        Try fallback tokens in order:
        0. 优先检查是否是 EOS（避免 EOS 被映射成其他 token）
        1. Check if the token string itself exists in V_sub vocab
        2. Try space-related tokens for whitespace/control characters
        3. Try special tokens (EOS 优先, then UNK, pad)
        4. Use a safe default token (space or first valid token)
        """
        # Strategy 0: 优先检查是否是 EOS（避免 EOS 被映射成空格或其他 token）
        if self.eos_id_V is not None and x_id == self.eos_id_V and self.eos_id_Vsub is not None:
            return self.eos_id_Vsub
        
        # Strategy 1: Check if the token string from native tokenizer exists in V_sub
        # This handles cases where the token exists in both vocabs but decode->encode fails
        try:
            if hasattr(self.tokenizer_V, 'convert_ids_to_tokens'):
                native_token_str = self.tokenizer_V.convert_ids_to_tokens([x_id])[0]
                if native_token_str and hasattr(self.tokenizer_Vsub, 'get_vocab'):
                    vocab_sub = self.tokenizer_Vsub.get_vocab()
                    if native_token_str in vocab_sub:
                        return vocab_sub[native_token_str]
        except Exception:
            pass
        
        # Strategy 2: For whitespace, empty, or control characters, try space-related tokens
        # 但注意：不要在这里把 EOS 映射成空格
        is_whitespace_or_control = (
            not txt or 
            txt.strip() == '' or 
            txt == ' ' or 
            (len(txt) == 1 and ord(txt) < 32)  # Control characters
        )
        
        if is_whitespace_or_control:
            # Try common space tokens: space, tab, newline
            space_tokens = [' ', '\t', '\n', '\r']
            for space_char in space_tokens:
                try:
                    space_ids = text_to_ids(self.tokenizer_Vsub, space_char)
                    if len(space_ids) > 0:
                        return space_ids[0]
                except:
                    continue
            
            # Try BPE-style space prefix (Ġ for GPT models, ▁ for SentencePiece)
            bpe_space_variants = ['Ġ', '▁', 'Ċ', 'ĉ']
            for bpe_space in bpe_space_variants:
                try:
                    test_ids = text_to_ids(self.tokenizer_Vsub, bpe_space)
                    if len(test_ids) > 0:
                        return test_ids[0]
                except:
                    continue
        
        # Strategy 3: Try special tokens (EOS 优先, then UNK, pad)
        # EOS 优先级最高，确保 EOS 不会被其他 token 替代
        if self.eos_id_Vsub is not None:
            return self.eos_id_Vsub
        
        if hasattr(self.tokenizer_Vsub, 'unk_token_id') and self.tokenizer_Vsub.unk_token_id is not None:
            return self.tokenizer_Vsub.unk_token_id
        
        if hasattr(self.tokenizer_Vsub, 'pad_token_id') and self.tokenizer_Vsub.pad_token_id is not None:
            return self.tokenizer_Vsub.pad_token_id
        
        # Strategy 4: Use a safe default - try space first, then first valid token
        try:
            space_ids = text_to_ids(self.tokenizer_Vsub, ' ')
            if len(space_ids) > 0:
                return space_ids[0]
        except:
            pass
        
        # Last resort: find first valid token from vocab
        vocab_size = 1000
        try:
            if hasattr(self.tokenizer_Vsub, 'get_vocab'):
                vocab = self.tokenizer_Vsub.get_vocab()
                vocab_size = len(vocab) if isinstance(vocab, dict) else vocab_size
            elif hasattr(self.tokenizer_Vsub, 'vocab_size'):
                vocab_size = self.tokenizer_Vsub.vocab_size
            elif hasattr(self.tokenizer_Vsub, 'vocab'):
                vocab = self.tokenizer_Vsub.vocab
                vocab_size = len(vocab) if isinstance(vocab, dict) else vocab_size
        except:
            vocab_size = 1000
        
        if vocab_size > 0:
            # Try a wider range of candidate IDs, starting from reasonable positions
            for candidate_id in range(256, min(1000, vocab_size)):  # Start from 256 to skip most special tokens
                try:
                    # Verify this is a valid token by trying to decode it
                    if hasattr(self.tokenizer_Vsub, 'decode'):
                        decoded = self.tokenizer_Vsub.decode([candidate_id])
                        if decoded:  # If it decodes to something, it's likely valid
                            return candidate_id
                except:
                    continue
        
        # If still no valid token found, use a very safe fallback: token ID 256 or 0
        # This should rarely happen if tokenizers are well-formed
        return 256 if vocab_size > 256 else 0

    def _forward_next_logprobs_batch(
        self, v_prefixs: List[List[int]], attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Batch version: Returns log-softmax over native vocab V for multiple prefixes.
        
        Args:
            v_prefixs: List of prefix token lists (each can have different length)
            attention_mask: Optional attention mask (batch_size, seq_len)
            
        Returns:
            logprobs: (batch_size, |V|) tensor of log probabilities
        """
        batch_size = len(v_prefixs)
        if batch_size == 0:
            return torch.empty((0, self.model.config.vocab_size), device=self.device)
        
        # Pad sequences to same length
        max_len = max(len(p) for p in v_prefixs)
        
        # Get pad_token_id with fallback strategy
        pad_token_id = None
        # Strategy 1: Try pad_token_id
        if hasattr(self.tokenizer_V, 'pad_token_id') and self.tokenizer_V.pad_token_id is not None:
            pad_token_id = self.tokenizer_V.pad_token_id
        # Strategy 2: Try eos_token_id (many models use eos as pad)
        elif hasattr(self.tokenizer_V, 'eos_token_id') and self.tokenizer_V.eos_token_id is not None:
            pad_token_id = self.tokenizer_V.eos_token_id
        # Strategy 3: Try unk_token_id
        elif hasattr(self.tokenizer_V, 'unk_token_id') and self.tokenizer_V.unk_token_id is not None:
            pad_token_id = self.tokenizer_V.unk_token_id
        # Strategy 4: Try to get from tokenizer config
        elif hasattr(self.tokenizer_V, 'model_max_length'):
            # Some tokenizers have pad_token in their config
            try:
                if hasattr(self.tokenizer_V, 'pad_token') and self.tokenizer_V.pad_token:
                    pad_token_id = self.tokenizer_V.convert_tokens_to_ids(self.tokenizer_V.pad_token)
            except:
                pass
        # Fallback: use 0 (but this is not recommended)
        if pad_token_id is None:
            pad_token_id = 0
        
        input_ids_list = []
        mask_list = []
        lengths = []  # 每个样本真实长度
        for prefix in v_prefixs:
            L = len(prefix)
            lengths.append(L)
            padded = prefix + [pad_token_id] * (max_len - L)
            input_ids_list.append(padded)
            mask_list.append([1] * L + [0] * (max_len - L))

        input_ids = torch.tensor(input_ids_list, device=self.device)
        if attention_mask is None:
            attention_mask = torch.tensor(mask_list, device=self.device)

        lengths = torch.tensor(lengths, device=self.device)  # shape (batch,)
        last_idx = lengths - 1  # 每个样本最后一个非 pad 位置索引

        with torch.no_grad():
            out = self.model(input_ids=input_ids, attention_mask=attention_mask)
            # 关键改动在这里：按样本各自的 last_idx 取 logits
            logits = out.logits[torch.arange(batch_size, device=self.device), last_idx, :]
            logprobs = torch.log_softmax(logits, dim=-1)
        return logprobs

    def init_caches(self) -> LVRCaches:
        """Initialize caches. y_{1:0} = empty. In native V, x_{1:0} = empty; p(empty*) = 1 (log 1 = 0)."""
        caches = LVRCaches(P={}, C={})
        caches.P[tuple()] = 0.0
        caches.C[tuple()] = [tuple()]  # CV(y=empty) = { empty native prefix }
        return caches

    def greedy_decode(
        self,
        prompt_texts: List[str],
        max_new_tokens: int = 64,
        strip_eos: bool = True,
    ) -> List[str]:
        """
        Greedy decode for prompts (batch processing).
        Supports both single prompt (as list with one element) and multiple prompts.
        
        Args:
            prompt_texts: List of input prompt texts (can be single element list)
            max_new_tokens: Maximum number of new tokens to generate
            strip_eos: If True, remove EOS token from output before decoding
            
        Returns:
            List of decoded output texts
        """
        batch_size = len(prompt_texts)
        if batch_size == 0:
            return []
        
        # Initialize prefixes and caches for each sample
        y_prefixs = [text_to_ids(self.tokenizer_Vsub, prompt) for prompt in prompt_texts]
        initial_prompt_lens = [len(yp) for yp in y_prefixs]  # Save initial prompt lengths for printing
        caches_list = [self.init_caches() for _ in range(batch_size)]
        
        # Get EOS token ID
        eos_token_id = None
        try:
            if hasattr(self.tokenizer_Vsub, 'eos_token_id') and self.tokenizer_Vsub.eos_token_id is not None:
                eos_token_id = self.tokenizer_Vsub.eos_token_id
            elif hasattr(self.tokenizer_Vsub, 'eos_token') and self.tokenizer_Vsub.eos_token:
                eos_token_id = self.tokenizer_Vsub.convert_tokens_to_ids(self.tokenizer_Vsub.eos_token)
        except Exception:
            eos_token_id = None
        
        # Track which samples are still active (not finished)
        active_mask = [True] * batch_size
        
        for step in range(max_new_tokens):
            # Check if all samples are done
            if not any(active_mask):
                break
            
            # Collect active samples for batch processing
            active_indices = [i for i in range(batch_size) if active_mask[i]]
            if not active_indices:
                break
            
            # Prepare batch data for active samples
            active_y_prefixs = [y_prefixs[i] for i in active_indices]
            active_caches = [caches_list[i] for i in active_indices]
            
            # Batch step distribution (uses batch model forward)
            active_dists, active_C_next_list = self.step_distribution(active_y_prefixs, active_caches)
            
            # Process results for each active sample
            for idx_in_active, i in enumerate(active_indices):
                dist = active_dists[idx_in_active]
                C_next = active_C_next_list[idx_in_active]
                
                if not dist:
                    active_mask[i] = False
                    continue
                
                # Greedy: select token with highest probability
                # Use numpy for faster argmax when distribution is large
                if len(dist) > 50:
                    import numpy as np
                    keys = np.array(list(dist.keys()), dtype=np.int32)
                    values = np.array(list(dist.values()), dtype=np.float32)
                    y_next = int(keys[np.argmax(values)])
                else:
                    # For small distributions, pure Python is faster
                    y_next = max(dist.items(), key=lambda kv: kv[1])[0]
                y_prefixs[i].append(y_next)
                
                # Prune cache: only keep the selected branch
                new_y_prefix = tuple(y_prefixs[i])
                cover_new = C_next[y_next]  # C(y_{1:k+1}) for the selected branch
                
                # Only keep P entries that are in the current cover
                active_x = set(cover_new)
                #active_x.add(x_prefix_new)  # Also keep current native prefix for next Top-K expansion
                
                # Prune P: only keep entries in active_x
                caches_list[i].P = {x: caches_list[i].P[x] for x in active_x if x in caches_list[i].P}
                
                # Prune C: only keep the current y_prefix
                caches_list[i].C = {new_y_prefix: cover_new}
                
                # Early stop if EOS token is generated
                if eos_token_id is not None and y_next == eos_token_id:
                    active_mask[i] = False
            
        # Decode all outputs
        outputs = []
        for i, y_prefix in enumerate(y_prefixs):
            if strip_eos and eos_token_id is not None and eos_token_id in y_prefix:
                eos_idx = y_prefix.index(eos_token_id)
                output_ids = y_prefix[:eos_idx]
            else:
                output_ids = y_prefix
            outputs.append(ids_to_text(self.tokenizer_Vsub, output_ids))
        
        return outputs

    def  step_distribution(
        self,
        y_prefix_subs: List[List[int]],  # List of y_{1:k} in V_sub for each sample
        caches_list: List[LVRCaches],    # List of caches for each sample
    ) -> tuple[List[Dict[int, float]], List[Dict[int, List[Tuple[int, ...]]]]]:
        """
        Compute distributions for multiple samples in parallel using batch model forward.
        
        Note: First call may be slower due to cache initialization and Top-K expansion.
        
        Args:
            y_prefix_subs: List of prefix lists in V_sub, one per sample
            caches_list: List of cache objects, one per sample
            
        Returns:
            Tuple of (distributions, C_next_list):
            - distributions: List of distributions, one per sample
            - C_next_list: List of C_next dicts {y_next: cover_list}, one per sample
        """
        batch_size = len(y_prefix_subs)
        if batch_size == 0:
            return [], []
        
        # Convert all prefixes from V_sub to V
        x_prefixs = []
        x_prefix_tuples = []
        y_prefix_tuples = []
        
        for y_prefix_sub in y_prefix_subs:
            x_prefix = text_to_ids(self.tokenizer_V, ids_to_text(self.tokenizer_Vsub, y_prefix_sub))
            x_prefixs.append(x_prefix)
            x_prefix_tuples.append(tuple(x_prefix))
            y_prefix_tuples.append(tuple(y_prefix_sub))
        
        # Batch forward pass: get logprobs for all samples at once
        logprobs_batch = self._forward_next_logprobs_batch(x_prefixs)  # (batch_size, |V|)
        native_vocab_size = logprobs_batch.shape[1]
        
        # Process each sample

        distributions = []
        C_next_list = []  # List of C_next dicts for each sample
        
        for i in range(batch_size):
            y_prefix_sub = y_prefix_subs[i]
            caches = caches_list[i]
            x_prefix = x_prefixs[i]
            x_prefix_t = x_prefix_tuples[i]
            y_prefix_t = y_prefix_tuples[i]
            logprobs_next = logprobs_batch[i]  # (|V|,)
            
            # Ensure P has log p(x_{1:t}*) for this prefix
            if x_prefix_t not in caches.P:
                caches.P[x_prefix_t] = 0.0
            
            # Fetch CV,Vsub(y_{1:k})
            if y_prefix_t not in caches.C:
                caches.C[y_prefix_t] = []
            
            # Prepare accumulators
            S_log: Dict[int, float] = defaultdict(lambda: -float("inf"))
            C_next: Dict[int, List[Tuple[int, ...]]] = defaultdict(list)
            
            # Lines 7-11: iterate x' in CV(y_{1:k})
            cover_list = caches.C[y_prefix_t]
            
            for x_prime in cover_list:
                y_prime = self._retok_V_to_Vsub(x_prime)
                if len(y_prime) <= len(y_prefix_sub):
                    continue
                y_next = y_prime[len(y_prefix_sub)]
                log_p_xprime_star = caches.P.get(x_prime, -float("inf"))
                C_next[y_next].append(x_prime)
                S_log[y_next] = logsumexp_pair(S_log[y_next], log_p_xprime_star)
            

            
            # Lines 12-16: top-K next native tokens
            # 只有当 top_k < vocab_size 时才使用 top_k，否则处理所有 token
            if self.top_k < native_vocab_size:
                topk = torch.topk(logprobs_next, k=self.top_k)
                cand_ids = topk.indices.tolist()
                cand_logp = topk.values.tolist()
            else:
                # 如果 top_k >= vocab_size，直接处理所有 token 更高效
                cand_logp = logprobs_next.tolist()
                cand_ids = list(range(native_vocab_size))
            
            log_p_x_prefix_star = caches.P.get(x_prefix_t, 0.0)
            
            for xt1, logp_cond in zip(cand_ids, cand_logp):
                y_first = self._retok_single_V_to_Vsub_first(xt1)
                x_new = x_prefix + [xt1]
                x_new_t = tuple(x_new)
                log_p_xnew_star = log_p_x_prefix_star + float(logp_cond)
                caches.P[x_new_t] = log_p_xnew_star
                C_next[y_first].append(x_new_t)
                S_log[y_first] = logsumexp_pair(S_log[y_first], log_p_xnew_star)
            # Normalize to get distribution
            dist_log = {y_id: S_log[y_id] for y_id in S_log.keys()}
            dist = normalize_logprobs(dist_log)
            
            # Persist covers (for backward compatibility, but will be pruned in greedy_decode)
            for y_next, cover in C_next.items():
                y_next_prefix = tuple(list(y_prefix_sub) + [y_next])
                caches.C[y_next_prefix] = cover
            
            distributions.append(dist)
            C_next_list.append(C_next)
        
        return distributions, C_next_list

