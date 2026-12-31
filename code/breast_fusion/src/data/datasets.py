"""
Datasets, transforms and loaders of the single-modality lesion crops, with class-balanced
sampling and class weights for training.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as T


def load_norm_stats(stats_path):
    stats = {}
    with open(stats_path, "r") as f:
        for line in f:
            key, val = line.strip().split("=")
            stats[key] = float(val)
    return stats["mean"], stats["std"]


class RepeatChannels:
    """1ch → 3ch. Picklable (unlike lambda)."""
    def __call__(self, x):
        return x.repeat(3, 1, 1)


def get_train_transforms(mean, std):
    """Training augmentations."""
    return T.Compose([
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.3),
        T.RandomAffine(degrees=15, translate=(0.08, 0.08), scale=(0.9, 1.1), shear=5),
        T.ColorJitter(brightness=0.15, contrast=0.15),
        T.RandomPerspective(distortion_scale=0.1, p=0.3),
        T.ToTensor(),
        T.Normalize(mean=[mean], std=[std]),
        T.RandomErasing(p=0.2, scale=(0.02, 0.1)),  # cutout-style
        RepeatChannels(),
    ])


def get_eval_transforms(mean, std):
    return T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[mean], std=[std]),
        RepeatChannels(),
    ])


class BreastLesionDataset(Dataset):
    def __init__(self, split_csv, split, split_column="split",
                 norm_stats_path=None, augment=False):
        df = pd.read_csv(split_csv)
        self.df = df[df[split_column] == split].reset_index(drop=True)
        if len(self.df) == 0:
            raise ValueError(f"No samples for split='{split}' in column='{split_column}'")
        if norm_stats_path is not None:
            self.mean, self.std = load_norm_stats(norm_stats_path)
        else:
            self.mean, self.std = 0.5, 0.5
        self.transform = get_train_transforms(self.mean, self.std) if augment else get_eval_transforms(self.mean, self.std)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["output_path"]).convert("L")
        img_tensor = self.transform(img)
        return img_tensor, int(row["label"])

    @property
    def labels(self):
        return self.df["label"].values

    @property
    def num_benign(self):
        return int((self.df["label"] == 0).sum())

    @property
    def num_malignant(self):
        return int((self.df["label"] == 1).sum())

    def get_class_weights(self):
        """Compute inverse-frequency class weights for loss weighting."""
        labels = self.labels
        counts = np.bincount(labels, minlength=2).astype(float)
        weights = len(labels) / (2.0 * counts)
        return torch.FloatTensor(weights)

    def get_sample_weights(self):
        """Per-sample weights for WeightedRandomSampler (balanced sampling)."""
        labels = self.labels
        counts = np.bincount(labels, minlength=2).astype(float)
        weight_per_class = 1.0 / counts
        return torch.DoubleTensor([weight_per_class[l] for l in labels])


def build_dataset(dataset_name, split, data_root="data"):
    data_root = Path(data_root)
    augment = (split == "train")
    configs = {
        "busi": {
            "split_csv": data_root / "splits" / "busi_splits.csv",
            "split_column": "split",
            "norm_stats": data_root / "processed" / "busi" / "norm_stats.txt",
        },
        # Duplicate-grouped re-split (scripts/make_busi_grouped_split.py); same crops as "busi".
        "busi_grouped": {
            "split_csv": data_root / "splits" / "busi_grouped_splits.csv",
            "split_column": "split",
            "norm_stats": data_root / "processed" / "busi_grouped" / "norm_stats.txt",
        },
        # Second ultrasound source, BUS-BRA replication (O3; Paper1/BUSBRA_PROTOCOL.md; src/data/preprocess_busbra.py).
        "busbra": {
            "split_csv": data_root / "splits" / "busbra_splits.csv",
            "split_column": "split",
            "norm_stats": data_root / "processed" / "busbra" / "norm_stats.txt",
        },
        "cbis_masses": {
            "split_csv": data_root / "splits" / "cbis_masses_splits.csv",
            "split_column": "final_split",
            "norm_stats": data_root / "processed" / "cbis_masses" / "norm_stats.txt",
        },
        "cbis_calcs": {
            "split_csv": data_root / "splits" / "cbis_calcs_splits.csv",
            "split_column": "final_split",
            "norm_stats": data_root / "processed" / "cbis_calcs" / "norm_stats.txt",
        },
    }
    if dataset_name not in configs:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    cfg = configs[dataset_name]
    return BreastLesionDataset(
        split_csv=str(cfg["split_csv"]), split=split,
        split_column=cfg["split_column"],
        norm_stats_path=str(cfg["norm_stats"]), augment=augment,
    )


def build_dataloaders(dataset_name, batch_size=16, num_workers=0,
                      data_root="data", balanced_sampling=True):
    """Build DataLoaders with optional class-balanced sampling for training."""
    loaders = {}
    class_weights = None

    for split in ["train", "val", "test"]:
        ds = build_dataset(dataset_name, split, data_root)

        if split == "train" and balanced_sampling:
            sample_weights = ds.get_sample_weights()
            sampler = WeightedRandomSampler(sample_weights, len(ds), replacement=True)
            loader = DataLoader(ds, batch_size=batch_size, sampler=sampler,
                                num_workers=num_workers, pin_memory=True, drop_last=True)
        else:
            loader = DataLoader(ds, batch_size=batch_size, shuffle=(split == "train"),
                                num_workers=num_workers, pin_memory=True,
                                drop_last=(split == "train"))

        loaders[split] = loader
        print(f"  {dataset_name}/{split}: {len(ds)} samples, B={ds.num_benign}, M={ds.num_malignant}")

        if split == "train":
            class_weights = ds.get_class_weights()
            print(f"    Class weights: benign={class_weights[0]:.3f}, malignant={class_weights[1]:.3f}")

    return loaders, class_weights


if __name__ == "__main__":
    print("Testing dataset loading...\n")
    for name in ["busi", "cbis_masses", "cbis_calcs"]:
        print(f"--- {name} ---")
        try:
            loaders, cw = build_dataloaders(name, batch_size=4, num_workers=0)
            imgs, labels = next(iter(loaders["train"]))
            print(f"  Batch shape: {imgs.shape}, labels: {labels.tolist()}")
            print(f"  Pixel range: [{imgs.min():.2f}, {imgs.max():.2f}]\n")
        except Exception as e:
            print(f"  ERROR: {e}\n")
