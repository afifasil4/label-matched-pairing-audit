"""
Loader of mammography-ultrasound pseudo-pairs (the two images come from different datasets and patients).
Every mammography image gets one ultrasound partner, drawn with replacement by one of two rules (pair_mode):
"aligned" = label-matched pairing; "random" = label-independent pairing. The pair has the mammography label.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from src.data.datasets import build_dataset


class PseudoPairDataset(Dataset):
    """Pseudo-pairs of mammography and ultrasound images.

    Each __getitem__ returns (img_m, img_u, label), where label is the
    mammography label; with "aligned", both images have this label.
    reshuffle_pairs() draws new ultrasound partners.
    """

    def __init__(self, mammo_dataset_name, us_dataset_name, split,
                 data_root="data", seed=2026, pair_mode="aligned"):
        # pair_mode: "aligned" pairs US of the same class (leaks the label);
        # "random" pairs US drawn independently of the label.
        self.pair_mode = pair_mode
        self.ds_m = build_dataset(mammo_dataset_name, split, data_root)
        self.ds_u = build_dataset(us_dataset_name, split, data_root)

        # Build class-conditioned index pools
        labels_m = self.ds_m.labels
        labels_u = self.ds_u.labels

        self.idx_m_0 = np.where(labels_m == 0)[0]
        self.idx_m_1 = np.where(labels_m == 1)[0]
        self.idx_u_0 = np.where(labels_u == 0)[0]
        self.idx_u_1 = np.where(labels_u == 1)[0]

        # One pair for each mammography image; the classes are not balanced here.
        self.rng = np.random.RandomState(seed)
        self._build_pairs()

    def _build_pairs(self):
        """Create list of (mammo_idx, us_idx, label) tuples."""
        pairs = []
        n_u = len(self.ds_u)
        for m_idx in range(len(self.ds_m)):
            label = int(self.ds_m.labels[m_idx])
            if self.pair_mode == "random":
                # Label-independent US: the pairing carries no class information.
                u_idx = self.rng.choice(n_u)
            elif label == 0:
                u_idx = self.rng.choice(self.idx_u_0)
            else:
                u_idx = self.rng.choice(self.idx_u_1)
            pairs.append((m_idx, int(u_idx), label))
        self.pairs = pairs

    def reshuffle_pairs(self):
        """Draw new partners; the training scripts call this before each epoch after the first."""
        self._build_pairs()

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        m_idx, u_idx, label = self.pairs[idx]
        img_m, _ = self.ds_m[m_idx]
        img_u, _ = self.ds_u[u_idx]
        return img_m, img_u, label


def build_pseudo_pair_loaders(mammo_name, us_name="busi", batch_size=8,
                               num_workers=0, data_root="data", seed=2026,
                               pair_mode="aligned"):
    """Build train/val/test pseudo-pair DataLoaders.

    Args:
        mammo_name: 'cbis_masses' or 'cbis_calcs'
        us_name: 'busi', 'busi_grouped' or 'busbra'
        pair_mode: 'aligned' (label-matched, default) or 'random' (label-independent).
    """
    loaders = {}
    datasets = {}

    for split in ["train", "val", "test"]:
        ds = PseudoPairDataset(mammo_name, us_name, split, data_root, seed, pair_mode)
        datasets[split] = ds
        loaders[split] = DataLoader(
            ds, batch_size=batch_size, shuffle=(split == "train"),
            num_workers=num_workers, pin_memory=True, drop_last=(split == "train"),
        )
        print(f"  pseudo_pair({mammo_name}+{us_name})/{split}: {len(ds)} pairs")

    return loaders, datasets


if __name__ == "__main__":
    print("Testing pseudo-pair loading...\n")
    loaders, datasets = build_pseudo_pair_loaders("cbis_masses", "busi",
                                                   batch_size=4, num_workers=0)
    img_m, img_u, labels = next(iter(loaders["train"]))
    print(f"Mammo batch:  {img_m.shape}")
    print(f"US batch:     {img_u.shape}")
    print(f"Labels:       {labels.tolist()}")
