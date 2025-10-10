import argparse
import queue
from threading import Barrier

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.assist_model_thread import Assist_model_thread
from src.main_model_thread import Main_model_thread
from utils.ans_process import gsm_parse_pred_ans, qa_parse_pred_ans, arc_parse_pred_ans
from utils.dataloader_factory import dataloader_factory


def main():
    arg_parse = argparse.ArgumentParser()
    arg_parse.add_argument("--test_set", type=str,
                           default="Your data path")
    arg_parse.add_argument("--prompts", type=str,
                           default="")
    arg_parse.add_argument("--main_model_path", type=str,required=True)
    arg_parse.add_argument("--main_model_name", type=str,required=True)
    arg_parse.add_argument("--assist_model_paths", type=str,nargs="+",required=True)
    arg_parse.add_argument("--assist_model_names", type=str,nargs="+",required=True)
    arg_parse.add_argument("--output_file", type=str,
                           default="Your output file path")
    arg_parse.add_argument("--per_device_batch_size", type=int, default=1)
    arg_parse.add_argument("--max_new_tokens", type=int, default=10) #different datasets has different max_token_tokens. For ARC: 1; GSM: 512; PIQA:1; NQ:10; TriviaQA:10

    args = arg_parse.parse_args()
    
    # 确定可用的 GPU 设备（通过 CUDA_VISIBLE_DEVICES 控制）
    if not torch.cuda.is_available():
        raise RuntimeError("No GPU available for ensemble inference")
    
    n_gpus = torch.cuda.device_count()
    if n_gpus == 0:
        raise RuntimeError("No GPU available")
    
    print(f"Available GPUs: {n_gpus}")
    
    main_model_path=args.main_model_path
    assist_model_paths=args.assist_model_paths
    
    # 计算总模型数量
    n_models = len(assist_model_paths) + 1
    print(f"Total models: {n_models}, Available GPUs: {n_gpus}")
    print("Mode: Auto - Models will be automatically distributed across GPUs")
    
    # 模型加载函数：使用 device_map="auto" 自动分配
    def load_model(model_path):
        return AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            attn_implementation="eager",
            torch_dtype=torch.bfloat16
        ).eval()
    
    def get_model_device(model):
        """获取模型第一层所在的设备（用于放置输入数据）"""
        if hasattr(model, 'hf_device_map'):
            # 如果使用了 device_map，获取第一个设备
            first_device = next(iter(model.hf_device_map.values()))
            return torch.device(first_device)
        else:
            # 否则获取模型参数的设备
            return next(model.parameters()).device
    
    # 加载主模型（自动分配到可用 GPU）
    print(f"Loading main model...")
    main_model = load_model(main_model_path)
    main_device = get_model_device(main_model)
    print(f"Main model first layer device: {main_device}")
    if hasattr(main_model, 'hf_device_map'):
        print(f"Main model device map: {main_model.hf_device_map}")
    
    main_tokenizer=AutoTokenizer.from_pretrained(main_model_path)
    main_tokenizer.pad_token=main_tokenizer.eos_token
    main_tokenizer.padding_side="left"
    
    # 加载辅助模型（自动分配到可用 GPU）
    assist_models=[]
    assist_models_tokenizers=[]
    assist_devices=[]

    for idx, model_path in enumerate(assist_model_paths):
        print(f"Loading assist model {idx+1}...")
        
        assist_model = load_model(model_path)
        assist_device = get_model_device(assist_model)
        print(f"Assist model {idx+1} first layer device: {assist_device}")
        if hasattr(assist_model, 'hf_device_map'):
            print(f"Assist model {idx+1} device map: {assist_model.hf_device_map}")
        
        tokenizer=AutoTokenizer.from_pretrained(model_path)
        tokenizer.pad_token=tokenizer.eos_token
        tokenizer.padding_side="left"
        
        assist_models.append(assist_model)
        assist_models_tokenizers.append(tokenizer)
        assist_devices.append(assist_device)

    test_dataset = load_dataset("json", data_files=args.test_set)['train']
    
    generate_queue=queue.Queue()
    ensemble_dict={}
    generation_barrier=Barrier(n_models)
    ensemble_barrier=Barrier(n_models)
    print('Start ensembling *********************:')
    
    # 为主线程创建独立的 DataLoader
    main_ds_loader = dataloader_factory.get_dataloader(test_dataset, args)
    main_model_thread=Main_model_thread(
        model=main_model,
        tokenizer=main_tokenizer,
        model_name=args.main_model_name,
        ds_loader=main_ds_loader,
        ds_name=args.test_set,
        device=main_device,  # 使用从模型获取的实际设备
        generate_queue=generate_queue,
        ensemble_dict=ensemble_dict,
        generation_barrier=generation_barrier,
        ensemble_barrier=ensemble_barrier,
        args=args
    )
    main_model_thread.start()
    
    # 为每个辅助线程创建独立的 DataLoader
    assist_model_threads=[]
    for idx, (model, tokenizer, model_name, device) in enumerate(zip(
        assist_models, assist_models_tokenizers, args.assist_model_names, assist_devices
    )):
        assist_ds_loader = dataloader_factory.get_dataloader(test_dataset, args)
        assist_model_thread=Assist_model_thread(
            model=model,
            tokenizer=tokenizer,
            model_name=model_name,
            ds_loader=assist_ds_loader,
            ds_name=args.test_set,
            device=device,  # 使用从模型获取的实际设备
            generate_queue=generate_queue,
            ensemble_dict=ensemble_dict,
            generation_barrier=generation_barrier,
            ensemble_barrier=ensemble_barrier,
            args=args
        )
        assist_model_thread.start()
        assist_model_threads.append(assist_model_thread)

    main_model_thread.join()
    for assist_model_thread in assist_model_threads:
        assist_model_thread.join()

    if 'gsm' in args.test_set.lower():
        gsm_parse_pred_ans(args.output_file)
    if 'triviaqa' in args.test_set.lower() or 'nq' in args.test_set.lower():
        qa_parse_pred_ans(args.output_file)
    if 'arc' in args.test_set.lower() or 'piqa' in args.test_set.lower():
        arc_parse_pred_ans(args.output_file)
    print('End ensembling =======================:')

if __name__ == '__main__':
    main()

