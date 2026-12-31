"""
Loader of paired CC and MLO views (ccmlo).

Unlike the pseudo-pairs of pseudo_pair_loader.py, CC and MLO views are
of the same breast of the same patient, matched by the abnormality number. Lesion
correspondence is assumed on multi-lesion sides (the views are not pixel-registered,
as they image the breast from different angles).

A lesion is keyed by (patient_id, side, abnormality_num); the pair is its CC and
MLO rows. A lesion whose two views have different labels is left out. CC goes to the
"mammography" branch and MLO to the "ultrasound" branch of the dual-encoder models,
so the models are used unchanged.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from src.data.datasets import get_train_transforms, get_eval_transforms, load_norm_stats

_CFG = {
    "cbis_masses": ("data/splits/cbis_masses_splits.csv", "data/processed/cbis_masses/norm_stats.txt"),
    "cbis_calcs":  ("data/splits/cbis_calcs_splits.csv",  "data/processed/cbis_calcs/norm_stats.txt"),
}


class CCMLOPairDataset(Dataset):
    def __init__(self, dataset_name, split, data_root="data", augment=None):
        csv_path, norm_path = _CFG[dataset_name]
        df = pd.read_csv(Path(data_root) / Path(csv_path).relative_to("data"))
        df = df[df["final_split"] == split].reset_index(drop=True)
        self.mean, self.std = load_norm_stats(Path(data_root) / Path(norm_path).relative_to("data"))
        aug = (split == "train") if augment is None else augment
        self.transform = get_train_transforms(self.mean, self.std) if aug else get_eval_transforms(self.mean, self.std)

        pairs, self.left_out = [], 0
        key_cols = ["patient_id", "side", "abnormality_num"]
        for _, g in df.groupby(key_cols):
            views = {str(r["view"]).upper(): r for _, r in g.iterrows()}
            if "CC" in views and "MLO" in views:
                if g["label"].nunique() != 1:  # the two views have different labels: the lesion is left out
                    self.left_out += 1
                    continue
                lab = int(g["label"].mode().iloc[0])
                pairs.append((views["CC"]["output_path"], views["MLO"]["output_path"], lab))
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        cc_path, mlo_path, label = self.pairs[idx]
        cc = self.transform(Image.open(cc_path).convert("L"))
        mlo = self.transform(Image.open(mlo_path).convert("L"))
        return cc, mlo, label

    @property
    def labels(self):
        return np.array([p[2] for p in self.pairs])


def build_ccmlo_loaders(dataset_name, batch_size=8, num_workers=0, data_root="data"):
    loaders, datasets = {}, {}
    for split in ["train", "val", "test"]:
        ds = CCMLOPairDataset(dataset_name, split, data_root)
        datasets[split] = ds
        loaders[split] = DataLoader(ds, batch_size=batch_size, shuffle=(split == "train"),
                                    num_workers=num_workers, pin_memory=True,
                                    drop_last=(split == "train"))
        n = len(ds); b = int((ds.labels == 0).sum()); m = int((ds.labels == 1).sum())
        print(f"  ccmlo({dataset_name})/{split}: {n} lesion pairs (B={b}, M={m}); left out, different labels: {ds.left_out}")
    return loaders, datasets


if __name__ == "__main__":
    for name in ["cbis_masses", "cbis_calcs"]:
        print(f"--- {name} ---")
        loaders, ds = build_ccmlo_loaders(name, batch_size=4)
        cc, mlo, y = next(iter(loaders["train"]))
        print(f"  CC {tuple(cc.shape)}, MLO {tuple(mlo.shape)}, labels {y.tolist()}\n")
