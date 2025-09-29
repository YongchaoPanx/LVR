import argparse
import queue
from threading import Barrier

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from accelerate import Accelerator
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
    accelerator=Accelerator()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    prompt_complex = open(args.prompts, "r", encoding="utf-8").read() if args.prompts!="" else ""
    main_model_path=args.main_model_path
    assist_model_paths=args.assist_model_paths
    main_model=AutoModelForCausalLM.from_pretrained(main_model_path,
                                device_map="auto",
                                attn_implementation="eager",
                                torch_dtype=torch.bfloat16).eval()
    main_tokenizer=AutoTokenizer.from_pretrained(main_model_path)
    main_tokenizer.pad_token=main_tokenizer.eos_token
    main_model, main_tokenizer = accelerator.prepare(main_model, main_tokenizer)
    main_tokenizer.padding_side="left"
    assist_models=[]
    assist_models_tokenizers=[]

    for model_path in assist_model_paths:
        assist_model=AutoModelForCausalLM.from_pretrained(model_path,
                                device_map="auto",
                                attn_implementation="eager",
                                torch_dtype=torch.bfloat16 ).eval()
        tokenizer=AutoTokenizer.from_pretrained(model_path)
        tokenizer.pad_token=tokenizer.eos_token
        assist_model, tokenizer = accelerator.prepare(assist_model, tokenizer)
        tokenizer.padding_side="left"
        assist_models.append(assist_model)
        assist_models_tokenizers.append(tokenizer)

    test_dataset = load_dataset("json", data_files=args.test_set)['train']
    generate_queue=queue.Queue()
    ensemble_dict={}
    n_models=len(assist_models)+1
    generation_barrier=Barrier(n_models)
    ensemble_barrier=Barrier(n_models)
    print('Start ensembling *********************:')
    main_model_thread=Main_model_thread(
        model=main_model,
        tokenizer=main_tokenizer,
        model_name=args.main_model_name,
        ds_loader=dataloader_factory.get_dataloader(test_dataset,args),
        ds_name=args.test_set,
        device=device,
        generate_queue=generate_queue,
        ensemble_dict=ensemble_dict,
        generation_barrier=generation_barrier,
        ensemble_barrier=ensemble_barrier,
        args=args
    )
    main_model_thread.start()
    assist_model_threads=[]
    for model,tokenizer,model_name in zip(assist_models,assist_models_tokenizers,args.assist_model_names):
        assist_model_thread=Assist_model_thread(
            model=model,
            tokenizer=tokenizer,
            model_name=model_name,
            ds_loader=dataloader_factory.get_dataloader(test_dataset,args),
            ds_name=args.test_set,
            device=device,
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

