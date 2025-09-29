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


class Main_model_thread(threading.Thread):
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
        self.file_path=os.path.dirname(args.output_file)
        os.makedirs(self.file_path,exist_ok=True)

    def run(self):
        fw_kwargs = {
            "use_cache": True,
            "return_dict": True,
        }
        pad=self.tokenizer.pad_token_id
        iter_item=tqdm(self.ds_loader)
        max_len=self.args.max_new_tokens
        solution_list, pred_list, label_list, ori_ans_list, question_list = [], [], [], [], []
        n_models=self.generation_barrier.parties
        weight=[1.0 / n_models] * n_models
        for questions,answers in iter_item:
            inputs=self.tokenizer(questions,padding=True,return_tensors="pt").to(self.device)
            input_ids=inputs['input_ids'].to(self.device)
            attention_mask = inputs['attention_mask'].to(self.device)
            size=len(questions)
            finished=torch.zeros(size,dtype=torch.bool)
            generate_ids = torch.empty((size, 0), dtype=input_ids.dtype,device=self.device)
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

                    weight=ensemble_decoding(self.generate_queue,self.ensemble_dict,weight)

                    self.ensemble_barrier.wait()

                    next_token_id,eos=self.ensemble_dict.pop(self.model_name)
                    next_token_id,new_mask=pad_and_mask_list(next_token_id,pad)
                    new_ids=torch.tensor(next_token_id, dtype=input_ids.dtype,device=self.device)
                    new_ids[finished,:]=pad

                    generate_ids=torch.cat([generate_ids, new_ids], dim=1)

                    new_mask=torch.tensor(new_mask).masked_fill_(finished.unsqueeze(1),0).to(self.device)

                    attention_mask=torch.cat([attention_mask, new_mask], dim=1)
                    finished |=eos
                    if finished.all():
                        break
            output_ans=self.tokenizer.batch_decode(generate_ids.tolist(),skip_special_tokens=True)
            torch.cuda.empty_cache()
            ans_num,pred_num,ans_list=clean_ans(output_ans,answers,self.ds_name)
            label_list.extend(ans_num)
            ori_ans_list.extend(answers)
            pred_list.extend(pred_num)
            solution_list.extend(ans_list)
            question_list.extend(questions)
        fw=open(self.args.output_file, "w", encoding="utf-8")
        for qs, pred, label, solution, ori_ans in zip(question_list, pred_list, label_list, solution_list, ori_ans_list):
            fw.write(json.dumps(
                {"question": qs, "original_sln": ori_ans, "pred_solution": solution, "pred": pred, "label": label},
                ensure_ascii=False) + "\n")







