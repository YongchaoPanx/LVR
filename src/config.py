"""
配置参数管理
"""
from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelConfig:
    """模型配置参数"""
    # 生成参数
    max_new_tokens: int = 512
    top_k: int = 10
    temperature: float = 1.0
    do_sample: bool = True
    
    # 模型参数
    use_cache: bool = True
    return_dict: bool = True
    
    # 集成参数
    ensemble_weight_decay: float = 0.1
    min_ensemble_weight: float = 0.01
    
    # 内存管理
    clear_queue_each_step: bool = True
    clear_cache_each_batch: bool = True
    
    # 错误处理
    max_retries: int = 3
    continue_on_error: bool = True
    
    # 输出配置
    output_file: Optional[str] = None
    save_intermediate: bool = False
    
    # 调试配置
    debug_weight: bool = True  # 是否保存权重计算的调试信息


def get_default_config() -> ModelConfig:
    """获取默认配置"""
    return ModelConfig()


def update_config_from_args(config: ModelConfig, args) -> ModelConfig:
    """从命令行参数更新配置"""
    if hasattr(args, 'max_new_tokens'):
        config.max_new_tokens = args.max_new_tokens
    if hasattr(args, 'top_k'):
        config.top_k = args.top_k
    if hasattr(args, 'output_file'):
        config.output_file = args.output_file
    if hasattr(args, 'temperature'):
        config.temperature = args.temperature
    if hasattr(args, 'do_sample'):
        config.do_sample = args.do_sample
    
    return config
