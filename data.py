from __future__ import annotations

from typing import Tuple

import torch
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torchvision import datasets, transforms


def _build_transforms(dataset: str, image_size: int, augment_level: str):
    dataset = dataset.lower()
    if dataset == "cifar10":
        mean = (0.4914, 0.4822, 0.4465)
        std = (0.2470, 0.2435, 0.2616)
    else:
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)

    if augment_level == "strong":
        train_tf = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
    else:
        train_tf = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )

    eval_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    return train_tf, eval_tf


class TransformSubset(Dataset):
    def __init__(self, subset: Subset, transform) -> None:
        self.subset = subset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.subset)

    def __getitem__(self, idx: int):
        image, label = self.subset[idx]
        if self.transform:
            image = self.transform(image)
        return image, label


def _limit_subset(ds: Dataset, max_samples: int | None) -> Dataset:
    if max_samples is None or max_samples <= 0 or max_samples >= len(ds):
        return ds
    indices = list(range(max_samples))
    return Subset(ds, indices)


def create_dataloaders(
    dataset_name: str,
    data_dir: str,
    batch_size: int,
    num_workers: int,
    image_size: int,
    augment_level: str,
    val_ratio: float,
    max_train_samples: int | None,
    max_val_samples: int | None,
    seed: int,
    dry_run: bool,
) -> Tuple[DataLoader, DataLoader, int]:
    train_tf, eval_tf = _build_transforms(dataset_name, image_size, augment_level)

    if dry_run:
        train_ds = datasets.FakeData(
            size=512,
            image_size=(3, image_size, image_size),
            num_classes=10,
            transform=transforms.ToTensor(),
        )
        val_ds = datasets.FakeData(
            size=128,
            image_size=(3, image_size, image_size),
            num_classes=10,
            transform=transforms.ToTensor(),
        )
        num_classes = 10
    elif dataset_name == "cifar10":
        full_train = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=None)
        val_len = int(len(full_train) * val_ratio)
        train_len = len(full_train) - val_len
        gen = torch.Generator().manual_seed(seed)
        train_base, val_base = random_split(full_train, [train_len, val_len], generator=gen)

        train_ds = TransformSubset(train_base, transform=train_tf)
        val_ds = TransformSubset(val_base, transform=eval_tf)
        num_classes = 10
    elif dataset_name == "flowers102":
        train_ds = datasets.Flowers102(root=data_dir, split="train", download=True, transform=train_tf)
        val_ds = datasets.Flowers102(root=data_dir, split="val", download=True, transform=eval_tf)
        num_classes = 102
    else:
        raise ValueError("dataset_name must be one of: cifar10, flowers102")

    train_ds = _limit_subset(train_ds, max_train_samples)
    val_ds = _limit_subset(val_ds, max_val_samples)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader, num_classes
