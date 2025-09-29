from torch.utils.data import DataLoader

from utils.collate_fun import gsm_collate_fn, qa_collate_fn, arc_collate_fn, piqa_collate_fn


class dataloader_factory:
    @staticmethod
    def get_dataloader(dataset,args):
        name = args.test_set.lower()
        collate_map = {
            "gsm": gsm_collate_fn,
            "triviaqa": qa_collate_fn,
            "nq": qa_collate_fn,
            "arc": arc_collate_fn,
            "piqa": piqa_collate_fn,
        }
        for key, collate_fn in collate_map.items():
            if key in name:
                return DataLoader(
                    dataset,
                    batch_size=args.per_device_batch_size,
                    collate_fn=collate_fn,
                    num_workers=2
                )
        # 如果都没匹配到，可以抛错或返回默认 loader
        raise ValueError(f"can't recognize test_set: {name!r}")