import json
import os
import threading
import torch
from pandas.io.clipboard import paste
from tqdm import tqdm
import queue

from utils.ans_process import clean_ans
from utils.union_method import get_top_k_tokens,ensemble_decoding,pad_and_mask_list
from .base_model_thread import BaseModelThread


class Assist_model_thread(BaseModelThread):
    def __init__(self, model, tokenizer, model_name, ds_loader,ds_name, device, generate_queue:queue.Queue,ensemble_dict,
                 generation_barrier, ensemble_barrier, args):
        super().__init__(model, tokenizer, model_name, ds_loader, ds_name, device, 
                        generate_queue, ensemble_dict, generation_barrier, ensemble_barrier, args)
    def _initialize_generate_ids(self, size, dtype):
        """辅助模型不需要保存生成序列"""
        return None
    
    def _post_process_batch(self, generate_ids, questions, answers):
        """辅助模型不需要后处理"""
        return None
    
    def run(self):
        try:
            for questions, answers in self.ds_loader:
                try:
                    self._process_batch(questions, answers)
                except Exception as e:
                    print(f"Error in assist model thread: {e}")
                    if self.config.continue_on_error:
                        continue
                    else:
                        raise
                    
        except Exception as e:
            print(f"Fatal error in assist model thread: {e}")
            raise







