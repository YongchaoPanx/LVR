from functools import partial
from torch.utils.data import DataLoader

from utils.collate_fun import gsm_collate_fn, qa_collate_fn, arc_collate_fn, piqa_collate_fn


class dataloader_factory:
    @staticmethod
    def get_dataloader(dataset, args):
        name = args.test_set.lower()
        
        # 读取 prompt（如果有）
        prompt_complex = open(args.prompts, "r", encoding="utf-8").read() if args.prompts != "" else ""
        
        # 根据数据集类型选择 collate_fn
        collate_fn = None
        if "gsm" in name:
            collate_fn = partial(gsm_collate_fn, prompt_complex)
        elif "triviaqa" in name or "nq" in name:
            collate_fn = partial(qa_collate_fn, prompt_complex)
        elif "arc" in name:
            collate_fn = arc_collate_fn
        elif "piqa" in name:
            collate_fn = piqa_collate_fn
        else:
            raise ValueError(f"can't recognize test_set: {name!r}")
        
        return DataLoader(
            dataset,
            batch_size=args.per_device_batch_size,
            collate_fn=collate_fn,
            num_workers=0,  # 单进程确保确定性，避免多线程冲突
            shuffle=False,  # 不打乱顺序，确保所有 DataLoader 产生相同顺序的数据
            persistent_workers=False
        )