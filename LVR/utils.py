# utils.py
# Utility functions for LVR

from typing import Dict, Iterable, List
import math
import numpy as np


def logsumexp_pair(a: float, b: float) -> float:
    """Compute log(exp(a) + exp(b)) in a numerically stable way."""
    # For two values, pure Python is faster than numpy overhead
    if a == -float("inf"):
        return b
    if b == -float("inf"):
        return a
    m = a if a > b else b
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def normalize_logprobs(logp: Dict[int, float]) -> Dict[int, float]:
    """Normalize log probabilities to probabilities using numpy for speed."""
    if not logp:
        return {}
    
    # Convert to numpy arrays for vectorized operations
    keys = list(logp.keys())
    values = np.array([logp[k] for k in keys], dtype=np.float32)
    
    # Numerically stable normalization: subtract max before exp
    m = np.max(values)
    exp_values = np.exp(values - m)
    z = np.sum(exp_values)
    
    if z > 0:
        probs = exp_values / z
        return {k: float(p) for k, p in zip(keys, probs)}
    else:
        return {}


def ids_to_text(tokenizer, ids: Iterable[int]) -> str:
    """
    Convert token IDs to text.
    
    Uses skip_special_tokens=False and clean_up_tokenization_spaces=False
    to maintain LVR validity (round-trip consistency).
    """
    # Handle both List[int] and Encoding objects
    if hasattr(ids, 'ids'):
        # Encoding object from tokenizers library
        ids_list = ids.ids
    elif isinstance(ids, (list, tuple)):
        # Already a list or tuple
        ids_list = list(ids)
    else:
        # Try to convert to list (should be iterable)
        ids_list = list(ids)
    # Use skip_special_tokens=False and clean_up_tokenization_spaces=False for validity
    try:
        return tokenizer.decode(ids_list, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    except TypeError:
        # Fallback for tokenizers that don't support these parameters
        try:
            return tokenizer.decode(ids_list, skip_special_tokens=False)
        except TypeError:
            return tokenizer.decode(ids_list)



def text_to_ids(tokenizer, text: str) -> List[int]:
    """
    Convert text to token IDs.
    
    Uses add_special_tokens=False to maintain LVR validity (round-trip consistency).
    """
    result = tokenizer.encode(text, add_special_tokens=False)
    # Handle both List[int] and Encoding objects
    if hasattr(result, 'ids'):
        return result.ids
    return list(result)

