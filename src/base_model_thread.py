import threading
import torch
from abc import ABC, abstractmethod
from utils.union_method import get_top_k_tokens, pad_and_mask_list
from .config import ModelConfig


class BaseModelThread(threading.Thread, ABC):
    """多模型集成推理的基础线程类"""
    
    def __init__(self, model, tokenizer, model_name, ds_loader, ds_name, device, 
                 generate_queue, ensemble_dict, generation_barrier, ensemble_barrier, args, config: ModelConfig = None):
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.ds_loader = ds_loader
        self.ds_name = ds_name
        self.device = device
        self.generate_queue = generate_queue
        self.ensemble_dict = ensemble_dict
        self.generation_barrier = generation_barrier
        self.ensemble_barrier = ensemble_barrier
        self.args = args
        
        # 配置参数
        self.config = config or ModelConfig()
        self.top_k = self.config.top_k
        self.max_len = getattr(args, 'max_new_tokens', self.config.max_new_tokens)
        
    def _get_forward_kwargs(self):
        """获取模型前向传播参数"""
        return {
            "use_cache": self.config.use_cache,
            "return_dict": self.config.return_dict,
        }
    
    def _process_batch(self, questions, answers):
        """处理单个批次的通用逻辑"""
        try:
            inputs = self.tokenizer(questions, padding=True, return_tensors="pt").to(self.device)
            input_ids = inputs['input_ids'].to(self.device)
            attention_mask = inputs['attention_mask'].to(self.device)
            size = len(questions)
            finished = torch.zeros(size, dtype=torch.bool)
            
            # 子类可以重写此方法来处理生成序列
            generate_ids = self._initialize_generate_ids(size, input_ids.dtype)
            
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
                    v = get_top_k_tokens(logits, self.tokenizer, self.top_k)
                    
                    self.generate_queue.put((self.model_name, self.tokenizer, logits, v))

                    # 同步点1：等待所有模型完成推理
                    self.generation_barrier.wait()

                    # 集成解码（仅主模型执行）
                    if hasattr(self, '_perform_ensemble_decoding'):
                        weight = self._perform_ensemble_decoding()

                    # 同步点2：等待集成完成
                    self.ensemble_barrier.wait()
                    
                    # 清理队列中的旧数据，防止内存泄漏
                    # 必须在所有线程完成ensemble后再清空，避免误删其他线程的数据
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

                    # 更新生成序列（仅主模型）
                    if generate_ids is not None:
                        generate_ids = torch.cat([generate_ids, new_ids], dim=1)

                    new_mask = torch.tensor(new_mask).masked_fill_(finished.unsqueeze(1), 0).to(self.device)
                    attention_mask = torch.cat([attention_mask, new_mask], dim=1)
                    finished |= eos
                    
                    if finished.all():
                        break
            
            # 清理GPU缓存
            if self.config.clear_cache_each_batch:
                torch.cuda.empty_cache()
            
            # 子类特定的后处理
            return self._post_process_batch(generate_ids, questions, answers)
            
        except Exception as e:
            print(f"Error processing batch in {self.model_name}: {e}")
            if self.config.clear_cache_each_batch:
                torch.cuda.empty_cache()  # 确保异常时也清理缓存
            return None
    
    @abstractmethod
    def _initialize_generate_ids(self, size, dtype):
        """初始化生成序列张量"""
        pass
    
    @abstractmethod
    def _post_process_batch(self, generate_ids, questions, answers):
        """批次后处理"""
        pass
    
    @abstractmethod
    def run(self):
        """线程主运行方法"""
        pass
