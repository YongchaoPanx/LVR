"""
使用改进后的多模型集成推理系统的示例
"""
import threading
import queue
from src.main_model_thread import Main_model_thread
from src.assist_model_thread import Assist_model_thread
from src.config import ModelConfig, update_config_from_args


def create_ensemble_threads(models, tokenizers, model_names, ds_loader, ds_name, devices, args):
    """
    创建多模型集成推理线程
    
    Args:
        models: 模型列表
        tokenizers: 分词器列表
        model_names: 模型名称列表
        ds_loader: 数据加载器
        ds_name: 数据集名称
        devices: 设备列表
        args: 命令行参数
    
    Returns:
        threads: 线程列表
    """
    # 创建配置
    config = ModelConfig()
    config = update_config_from_args(config, args)
    
    # 创建同步对象
    n_models = len(models)
    generation_barrier = threading.Barrier(n_models)
    ensemble_barrier = threading.Barrier(n_models)
    
    # 创建共享对象
    generate_queue = queue.Queue()
    ensemble_dict = {}
    
    # 创建线程
    threads = []
    
    # 主模型线程（第一个模型）
    main_thread = Main_model_thread(
        model=models[0],
        tokenizer=tokenizers[0],
        model_name=model_names[0],
        ds_loader=ds_loader,
        ds_name=ds_name,
        device=devices[0],
        generate_queue=generate_queue,
        ensemble_dict=ensemble_dict,
        generation_barrier=generation_barrier,
        ensemble_barrier=ensemble_barrier,
        args=args
    )
    threads.append(main_thread)
    
    # 辅助模型线程
    for i in range(1, n_models):
        assist_thread = Assist_model_thread(
            model=models[i],
            tokenizer=tokenizers[i],
            model_name=model_names[i],
            ds_loader=ds_loader,
            ds_name=ds_name,
            device=devices[i],
            generate_queue=generate_queue,
            ensemble_dict=ensemble_dict,
            generation_barrier=generation_barrier,
            ensemble_barrier=ensemble_barrier,
            args=args
        )
        threads.append(assist_thread)
    
    return threads


def run_ensemble_inference(threads):
    """
    运行集成推理
    
    Args:
        threads: 线程列表
    """
    # 启动所有线程
    for thread in threads:
        thread.start()
    
    # 等待所有线程完成
    for thread in threads:
        thread.join()
    
    print("所有模型推理完成！")


# 使用示例
if __name__ == "__main__":
    # 这里需要根据实际情况提供模型、数据加载器等
    # 示例代码结构：
    
    # models = [model1, model2, model3]
    # tokenizers = [tokenizer1, tokenizer2, tokenizer3]
    # model_names = ["qwen2", "llama3", "deepseek"]
    # ds_loader = your_data_loader
    # ds_name = "your_dataset"
    # devices = ["cuda:0", "cuda:1", "cuda:2"]
    # args = your_args
    
    # threads = create_ensemble_threads(
    #     models, tokenizers, model_names, ds_loader, ds_name, devices, args
    # )
    # run_ensemble_inference(threads)
    
    print("示例代码已准备就绪，请根据实际情况配置模型和数据加载器")
