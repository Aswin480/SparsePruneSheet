"""
data.py
─────────────────────────────────────────────────────────────────────────────
DynamicSparseNet: CIFAR-10 Data Pipeline

Augmentation strategy
─────────────────────
  Train:
    • RandomCrop(32, padding=4)        – spatial jitter
    • RandomHorizontalFlip(p=0.5)      – flipping diversity
    • TrivialAugmentWide               – auto-augment (PyTorch ≥1.11)
    • Normalize(CIFAR10 mean/std)
    • RandomErasing(p=0.2)             – CutOut-style occlusion

  Val/Test:
    • Normalize only (no augmentation)

Note: pin_memory is disabled on MPS (Apple Silicon) — CUDA only.
─────────────────────────────────────────────────────────────────────────────
"""

import torch
from torch.utils.data import DataLoader, random_split
import torchvision
import torchvision.transforms as T


# CIFAR-10 statistics (computed over training set)
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2470, 0.2435, 0.2616)


def get_cifar10_loaders(
    data_dir: str = "./data",
    batch_size: int = 128,
    num_workers: int = 4,
    val_split: float = 0.1,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Returns (train_loader, val_loader, test_loader) for CIFAR-10.

    The validation split is carved from the training set (not test),
    ensuring the test set remains a clean holdout.

    Parameters
    ----------
    data_dir   : str   – where to download/cache CIFAR-10
    batch_size : int   – batch size for all loaders
    num_workers: int   – DataLoader workers
    val_split  : float – fraction of train set used for validation
    seed       : int   – for reproducibility

    Returns
    -------
    train_loader, val_loader, test_loader
    """
    # pin_memory is only supported on CUDA — disable on MPS / CPU
    _pin_memory = torch.cuda.is_available()

    # ── Transforms ────────────────────────────────────────────────────────
    train_transforms = T.Compose([
        T.RandomCrop(32, padding=4, padding_mode="reflect"),
        T.RandomHorizontalFlip(p=0.5),
        T.TrivialAugmentWide(),
        T.ToTensor(),
        T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        T.RandomErasing(p=0.2, scale=(0.02, 0.2), ratio=(0.3, 3.3)),
    ])

    eval_transforms = T.Compose([
        T.ToTensor(),
        T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    # ── Download datasets ──────────────────────────────────────────────────
    full_train = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=train_transforms
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=eval_transforms
    )

    # ── Train / val split ──────────────────────────────────────────────────
    n_val   = int(len(full_train) * val_split)
    n_train = len(full_train) - n_val
    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset = random_split(
        full_train, [n_train, n_val], generator=generator
    )

    # Val uses eval transforms — re-wrap with a clean dataset
    val_dataset.dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=False, transform=eval_transforms
    )

    # ── DataLoaders ────────────────────────────────────────────────────────
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=_pin_memory,
        persistent_workers=(num_workers > 0),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=_pin_memory,
        persistent_workers=(num_workers > 0),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=_pin_memory,
        persistent_workers=(num_workers > 0),
    )

    print(
        f"  Data loaded: {len(train_dataset)} train │ "
        f"{len(val_dataset)} val │ {len(test_dataset)} test"
    )

    return train_loader, val_loader, test_loader
