# ensembler.py
# LVRPoEEnsembler: Product-of-Experts ensemble over shared sub-vocabulary

import math
from typing import Dict, List, Set, Optional, Literal

import torch

from .caches import LVRCaches
from .reducer import LVRReducer
from .utils import ids_to_text, normalize_logprobs, text_to_ids
from .fusion import fuse_expert_distributions


class LVRPoEEnsembler:
    """
    Product-of-Experts over the shared sub-vocabulary V_cap.
    Each expert i supplies p_{Vi->Vcap}(y_{k+1} | y_{1:k}); we sum log-probs and renormalize.
    See Section 4 + Eq. (26).  [cite]
    """

    def __init__(
        self, 
        reducers: List[LVRReducer], 
        tokenizer_Vcap,
        fusion_method: Literal["poe", "mixture"] = "mixture",
        missing_token_penalty: float = 1e-40,
        mixture_weights: Optional[List[float]] = None,
    ):
        """
        Args:
            reducers: List of LVRReducer instances (one per expert model)
            tokenizer_Vcap: Tokenizer for the intersection vocabulary V_cap
            fusion_method: "poe" for Product-of-Experts, "mixture" for Mixture-of-Experts
            missing_token_penalty: For PoE, probability for tokens not in an expert's support (default: 1e-40)
            mixture_weights: For Mixture method, weights for each expert. If None, uses uniform weights.
        """
        self.reducers = reducers
        self.tokenizer_Vcap = tokenizer_Vcap
        self.fusion_method = fusion_method
        self.missing_token_penalty = missing_token_penalty
        self.mixture_weights = mixture_weights

    @torch.no_grad()
    def greedy_decode(
        self,
        prompts: List[str],
        max_new_tokens: int = 64,
        strip_eos: bool = True,
    ) -> List[str]:
        """
        Greedy decode using Product-of-Experts ensemble (batch processing).
        Supports both single prompt (as list with one element) and multiple prompts.
        
        Args:
            prompts: List of input prompt texts (can be single element list)
            max_new_tokens: Maximum number of new tokens to generate
            strip_eos: If True, remove EOS token from output before decoding
            
        Returns:
            List of decoded output texts
        """
        batch_size = len(prompts)
        if batch_size == 0:
            return []
        
        # Initialize prefixes and caches for each sample
        y_prefixs = [text_to_ids(self.tokenizer_Vcap, prompt) for prompt in prompts]
        initial_prompt_lens = [len(yp) for yp in y_prefixs]  # Save initial prompt lengths for printing
        # Each sample needs caches for each reducer
        caches_list = [[r.init_caches() for r in self.reducers] for _ in range(batch_size)]
        
        # Get EOS token ID
        eos_token_id = None
        try:
            if hasattr(self.tokenizer_Vcap, 'eos_token_id') and self.tokenizer_Vcap.eos_token_id is not None:
                eos_token_id = self.tokenizer_Vcap.eos_token_id
            elif hasattr(self.tokenizer_Vcap, 'eos_token') and self.tokenizer_Vcap.eos_token:
                eos_token_id = self.tokenizer_Vcap.convert_tokens_to_ids(self.tokenizer_Vcap.eos_token)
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
            
            # Batch gather expert distributions for all active samples
            # Each reducer processes all active samples in batch
            all_expert_dists = []  # List[List[Dict]]: [expert_idx][sample_idx]
            all_expert_C_next = []  # List[List[Dict]]: [expert_idx][sample_idx] -> C_next dicts
            for reducer_idx, reducer in enumerate(self.reducers):
                active_caches = [caches_list[i][reducer_idx] for i in active_indices]
                # Use batch step_distribution for efficient batch processing
                expert_dists_batch, expert_C_next_batch = reducer.step_distribution(
                    active_y_prefixs, active_caches
                )
                all_expert_dists.append(expert_dists_batch)
                all_expert_C_next.append(expert_C_next_batch)
            
            # Process each active sample's PoE fusion
            for idx_in_active, i in enumerate(active_indices):
                # Gather expert distributions for this sample
                expert_dists = [all_expert_dists[expert_idx][idx_in_active] 
                              for expert_idx in range(len(self.reducers))]
                # Fuse expert distributions using selected method
                dist = fuse_expert_distributions(
                    expert_dists,
                    method=self.fusion_method,
                    missing_token_penalty=self.missing_token_penalty,
                    mixture_weights=self.mixture_weights,
                )
                
                # Check if distribution is empty
                if not dist:
                    active_mask[i] = False
                    continue
                
                # Greedy: select token with highest probability
                y_next = max(dist.items(), key=lambda kv: kv[1])[0]
                y_prefixs[i].append(y_next)
                
                # Prune caches for each expert: only keep the selected branch
                new_y_prefix = tuple(y_prefixs[i])
                
                # For each expert, prune its cache
                for reducer_idx, reducer in enumerate(self.reducers):
                    cache = caches_list[i][reducer_idx]
                    C_next = all_expert_C_next[reducer_idx][idx_in_active]
                    
                    # Get cover for selected branch
                    cover_new = C_next.get(y_next, [])
                    
                    # Get current native prefix for next step
                    x_prefix_new = tuple(
                        text_to_ids(
                            reducer.tokenizer_V,
                            ids_to_text(reducer.tokenizer_Vsub, list(new_y_prefix))
                        )
                    )
                    
                    # Only keep P entries that are in the current cover
                    active_x = set(cover_new)
                    active_x.add(x_prefix_new)
                    
                    # Prune P: only keep entries in active_x
                    cache.P = {x: cache.P[x] for x in active_x if x in cache.P}
                    
                    # Prune C: only keep the current y_prefix
                    cache.C = {new_y_prefix: cover_new}
                
                # Early stop if EOS token is generated
                if eos_token_id is not None and y_next == eos_token_id:
                    active_mask[i] = False
        
        # Decode all outputs (only newly generated parts, excluding prompt)
        outputs = []
        for i, y_prefix in enumerate(y_prefixs):
            # Extract only newly generated tokens (after prompt)
            generated_ids = y_prefix[initial_prompt_lens[i]:]
            
            # Strip EOS if requested
            if strip_eos and eos_token_id is not None and eos_token_id in generated_ids:
                eos_idx = generated_ids.index(eos_token_id)
                output_ids = generated_ids[:eos_idx]
            else:
                output_ids = generated_ids
            
            # Decode to text
            outputs.append(ids_to_text(self.tokenizer_Vcap, output_ids))
        
        return outputs

