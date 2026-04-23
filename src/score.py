# Scoring/evaluation
import torch
from .config import DEVICE
from .data import get_loader


@torch.no_grad()
def score_image(C, img_tensor, class_idx: int, device=DEVICE):
    """img_tensor: (3, 32, 32) in [-1, 1]. Returns critic score (higher ≈ more real)."""
    C.eval()
    x = img_tensor.unsqueeze(0).to(device)
    label = torch.tensor([class_idx], dtype=torch.long, device=device)
    return float(C(x, label).item())


@torch.no_grad()
def baseline_distribution(C, class_idx: int, n: int = 1000, device=DEVICE):
    """Collect critic scores for n real CIFAR images of the given class."""
    C.eval()
    loader = get_loader(batch_size=128, num_workers=0)
    scores = []
    for imgs, labels in loader:
        mask = labels == class_idx
        if mask.any():
            sel = imgs[mask].to(device)
            lab = labels[mask].to(device)
            scores.extend(C(sel, lab).cpu().tolist())
        if len(scores) >= n:
            break
    return scores[:n]


def preprocess_uploaded(pil_img):
    """PIL -> (3, 32, 32) tensor in [-1, 1]."""
    from torchvision import transforms
    tfm = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    return tfm(pil_img.convert("RGB"))