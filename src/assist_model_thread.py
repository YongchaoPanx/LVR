import json
import os
import threading
import torch
from pandas.io.clipboard import paste
from tqdm import tqdm
import queue

from utils.ans_process import clean_ans
from utils.union_method import get_top_k_tokens,ensemble_decoding,pad_and_mask_list


class Assist_model_thread(threading.Thread):
    def __init__(self, model, tokenizer, model_name, ds_loader,ds_name, device, generate_queue:queue.Queue,ensemble_dict,
                 generation_barrier, ensemble_barrier, args):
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
    def run(self):
        fw_kwargs = {
            "use_cache": True,
            "return_dict": True,
        }
        pad=self.tokenizer.pad_token_id
        max_len=self.args.max_new_tokens
        for questions,answers in self.ds_loader:
            inputs=self.tokenizer(questions,padding=True,return_tensors="pt")
            input_ids=inputs['input_ids'].to(self.device)
            attention_mask = inputs['attention_mask'].to(self.device)
            size=len(questions)
            finished=torch.zeros(size,dtype=torch.bool)
            with torch.no_grad():
                for i in range(max_len):
                    if i==0:
                        outputs=self.model(input_ids=input_ids,attention_mask=attention_mask,**fw_kwargs)
                    else:
                        outputs=self.model(
                            input_ids=new_ids,
                            attention_mask=attention_mask,
                            past_key_values=past_key_values,
                            **fw_kwargs)
                    past_key_values=outputs.past_key_values
                    logits=outputs.logits[:,-1,:]
                    v=get_top_k_tokens(logits,self.tokenizer,10)
                    self.generate_queue.put((self.model_name,self.tokenizer,logits,v))

                    self.generation_barrier.wait()
                    self.ensemble_barrier.wait()

                    next_token_id,eos=self.ensemble_dict.pop(self.model_name)
                    next_token_id,new_mask=pad_and_mask_list(next_token_id,pad)
                    new_ids=torch.tensor(next_token_id, dtype=input_ids.dtype,device=self.device)
                    new_ids[finished,:]=pad
                    new_mask=torch.tensor(new_mask).masked_fill_(finished.unsqueeze(1),0).to(self.device)
                    attention_mask=torch.cat([attention_mask, new_mask], dim=1)
                    finished |=eos
                    if finished.all():
                        break
            torch.cuda.empty_cache()







