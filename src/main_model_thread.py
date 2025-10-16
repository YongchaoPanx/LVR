import json
import os
import threading
import torch
from pandas.io.clipboard import paste
from tqdm import tqdm
import queue
from accelerate import Accelerator

from utils.ans_process import clean_ans
from utils.union_method import get_top_k_tokens,ensemble_decoding,pad_and_mask_list
from .base_model_thread import BaseModelThread


class Main_model_thread(BaseModelThread):
    def __init__(self, model, tokenizer, model_name, ds_loader,ds_name, device, generate_queue:queue.Queue,ensemble_dict,
                 generation_barrier, ensemble_barrier, args):
        super().__init__(model, tokenizer, model_name, ds_loader, ds_name, device, 
                        generate_queue, ensemble_dict, generation_barrier, ensemble_barrier, args)
        self.file_path = os.path.dirname(args.output_file)
        os.makedirs(self.file_path, exist_ok=True)

    def _initialize_generate_ids(self, size, dtype):
        """初始化生成序列张量"""
        return torch.empty((size, 0), dtype=dtype, device=self.device)
    
    def _perform_ensemble_decoding(self):
        """执行集成解码"""
        n_models = self.generation_barrier.parties
        weight = [1.0 / n_models] * n_models
        return ensemble_decoding(self.generate_queue, self.ensemble_dict, weight, debug_weight=self.config.debug_weight)
    
    def _post_process_batch(self, generate_ids, questions, answers):
        """批次后处理"""
        if generate_ids is None:
            return None
            
        output_ans = self.tokenizer.batch_decode(generate_ids.tolist(), skip_special_tokens=True)
        torch.cuda.empty_cache()
        ans_num, pred_num, ans_list = clean_ans(output_ans, answers, self.ds_name)
        return {
            'questions': questions,
            'answers': answers,
            'ans_num': ans_num,
            'pred_num': pred_num,
            'ans_list': ans_list
        }
    
    def run(self):
        try:
            iter_item = tqdm(self.ds_loader)
            solution_list, pred_list, label_list, ori_ans_list, question_list = [], [], [], [], []
            
            for questions, answers in iter_item:
                try:
                    result = self._process_batch(questions, answers)
                    if result is not None:
                        label_list.extend(result['ans_num'])
                        ori_ans_list.extend(result['answers'])
                        pred_list.extend(result['pred_num'])
                        solution_list.extend(result['ans_list'])
                        question_list.extend(result['questions'])
                except Exception as e:
                    print(f"Error processing batch: {e}")
                    if self.config.continue_on_error:
                        continue
                    else:
                        raise
            
            # 使用上下文管理器确保文件正确关闭
            with open(self.args.output_file, "w", encoding="utf-8") as fw:
                for qs, pred, label, solution, ori_ans in zip(question_list, pred_list, label_list, solution_list, ori_ans_list):
                    fw.write(json.dumps(
                        {"question": qs, "original_sln": ori_ans, "pred_solution": solution, "pred": pred, "label": label},
                        ensure_ascii=False) + "\n")
                        
        except Exception as e:
            print(f"Fatal error in main model thread: {e}")
            raise







