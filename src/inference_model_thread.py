import json
import os
import threading
import torch
from tqdm import tqdm
import queue

from utils.union_method import get_top_k_tokens, pad_and_mask_list
from .base_model_thread import BaseModelThread


class InferenceModelThread(BaseModelThread):
    """推理模型线程 - 只负责编码过程，将编码值加入队列等待后续使用"""
    
    def __init__(self, model, tokenizer, model_name, ds_loader, ds_name, device, 
                 generate_queue: queue.Queue, ensemble_dict, generation_barrier, 
                 ensemble_barrier, args, encoding_queue: queue.Queue = None):
        super().__init__(model, tokenizer, model_name, ds_loader, ds_name, device, 
                        generate_queue, ensemble_dict, generation_barrier, ensemble_barrier, args)
        
        # 编码结果队列 - 用于存储编码后的特征
        self.encoding_queue = encoding_queue or queue.Queue()
        
        # 存储编码结果的字典
        self.encoding_results = {}
        
    def _initialize_generate_ids(self, size, dtype):
        """推理模型不需要保存生成序列，只返回None"""
        return None
    
    def _perform_ensemble_decoding(self):
        """推理模型不执行集成解码，只返回None"""
        return None
    
    def _post_process_batch(self, generate_ids, questions, answers):
        """批次后处理 - 将编码结果加入队列"""
        if not self.encoding_results:
            return None
            
        # 将编码结果加入队列
        encoding_data = {
            'model_name': self.model_name,
            'questions': questions,
            'answers': answers,
            'encoding_results': self.encoding_results.copy()
        }
        
        try:
            self.encoding_queue.put(encoding_data, timeout=10)
        except queue.Full:
            print(f"Warning: Encoding queue is full for model {self.model_name}")
        
        # 清空当前批次的编码结果
        self.encoding_results.clear()
        
        return encoding_data
    
    def _process_batch(self, questions, answers):
        """重写批次处理逻辑，专注于编码过程"""
        try:
            inputs = self.tokenizer(questions, padding=True, return_tensors="pt").to(self.device)
            input_ids = inputs['input_ids'].to(self.device)
            attention_mask = inputs['attention_mask'].to(self.device)
            size = len(questions)
            finished = torch.zeros(size, dtype=torch.bool)
            
            # 存储编码特征
            encoded_features = []
            hidden_states = []
            
            with torch.no_grad():
                for i in range(self.max_len):
                    # 模型推理
                    if i == 0:
                        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, 
                                           **self._get_forward_kwargs())
                    else:
                        outputs = self.model(
                            input_ids=new_ids,
                            attention_mask=attention_mask,
                            past_key_values=past_key_values,
                            **self._get_forward_kwargs())
                    
                    past_key_values = outputs.past_key_values
                    logits = outputs.logits[:, -1, :]
                    
                    # 获取top-k tokens
                    v = get_top_k_tokens(logits, self.tokenizer, self.top_k)
                    
                    # 将logits和top-k tokens加入生成队列
                    self.generate_queue.put((self.model_name, self.tokenizer, logits, v))
                    
                    # 存储编码特征
                    if hasattr(outputs, 'hidden_states') and outputs.hidden_states is not None:
                        hidden_states.append(outputs.hidden_states[-1].cpu())  # 最后一层隐藏状态
                    
                    encoded_features.append({
                        'step': i,
                        'logits': logits.cpu(),
                        'top_k_tokens': v,
                        'attention_mask': attention_mask.cpu() if i == 0 else None
                    })

                    # 同步点1：等待所有模型完成推理
                    self.generation_barrier.wait()

                    # 同步点2：等待集成完成
                    self.ensemble_barrier.wait()
                    
                    # 清理队列中的旧数据
                    if self.config.clear_queue_each_step:
                        while not self.generate_queue.empty():
                            try:
                                self.generate_queue.get_nowait()
                            except:
                                break

                    # 获取下一个token
                    next_token_id, eos = self.ensemble_dict.pop(self.model_name)
                    next_token_id, new_mask = pad_and_mask_list(next_token_id, self.tokenizer.pad_token_id)
                    new_ids = torch.tensor(next_token_id, dtype=input_ids.dtype, device=self.device)
                    new_ids[finished, :] = self.tokenizer.pad_token_id

                    new_mask = torch.tensor(new_mask).masked_fill_(finished.unsqueeze(1), 0).to(self.device)
                    attention_mask = torch.cat([attention_mask, new_mask], dim=1)
                    finished |= eos
                    
                    if finished.all():
                        break
            
            # 存储编码结果
            self.encoding_results = {
                'encoded_features': encoded_features,
                'hidden_states': hidden_states if hidden_states else None,
                'input_ids': input_ids.cpu(),
                'attention_mask': attention_mask.cpu(),
                'finished': finished.cpu()
            }
            
            # 清理GPU缓存
            if self.config.clear_cache_each_batch:
                torch.cuda.empty_cache()
            
            # 后处理并返回编码数据
            return self._post_process_batch(None, questions, answers)
            
        except Exception as e:
            print(f"Error processing batch in {self.model_name}: {e}")
            if self.config.clear_cache_each_batch:
                torch.cuda.empty_cache()
            return None
    
    def run(self):
        """线程主运行方法"""
        try:
            iter_item = tqdm(self.ds_loader, desc=f"Encoding with {self.model_name}")
            
            for questions, answers in iter_item:
                try:
                    result = self._process_batch(questions, answers)
                    if result is not None:
                        # 可以在这里添加额外的处理逻辑
                        pass
                        
                except Exception as e:
                    print(f"Error processing batch in {self.model_name}: {e}")
                    if self.config.continue_on_error:
                        continue
                    else:
                        raise
                        
        except Exception as e:
            print(f"Fatal error in inference model thread {self.model_name}: {e}")
            raise
    
    def get_encoding_queue(self):
        """获取编码队列"""
        return self.encoding_queue
    
    def clear_encoding_results(self):
        """清空编码结果"""
        self.encoding_results.clear()
