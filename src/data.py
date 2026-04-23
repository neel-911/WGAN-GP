# Data loading and preprocessing
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from .config import DATA_DIR, BATCH_SIZE


def get_loader(batch_size: int = BATCH_SIZE, num_workers: int = 2) -> DataLoader:
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    ds = datasets.CIFAR10(root=DATA_DIR, train=True, download=True, transform=tfm)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
        pin_memory=False,
    )