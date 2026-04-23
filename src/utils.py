# Utility functions
import os
import torch
from torchvision.utils import make_grid as tv_make_grid
from PIL import Image
import numpy as np
from .config import CKPT_DIR


def denorm(x):
    return (x.clamp(-1, 1) + 1) / 2


def tensor_grid_to_pil(imgs, nrow=8):
    grid = tv_make_grid(denorm(imgs.cpu()), nrow=nrow, padding=2)
    arr = (grid.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return Image.fromarray(arr)


def save_ckpt(G, C, opt_g, opt_c, epoch, mode, path=None):
    if path is None:
        path = os.path.join(CKPT_DIR, f"wgan_{mode}_epoch{epoch}.pt")
    torch.save({
        "G": G.state_dict(),
        "C": C.state_dict(),
        "opt_g": opt_g.state_dict(),
        "opt_c": opt_c.state_dict(),
        "epoch": epoch,
        "mode": mode,
    }, path)
    return path


def load_ckpt(path, G, C, opt_g=None, opt_c=None, map_location="cpu"):
    ck = torch.load(path, map_location=map_location)
    G.load_state_dict(ck["G"])
    C.load_state_dict(ck["C"])
    if opt_g is not None and "opt_g" in ck:
        opt_g.load_state_dict(ck["opt_g"])
    if opt_c is not None and "opt_c" in ck:
        opt_c.load_state_dict(ck["opt_c"])
    return ck.get("epoch", 0), ck.get("mode", "gp")


def latest_ckpt(mode=None):
    if not os.path.isdir(CKPT_DIR):
        return None
    files = [f for f in os.listdir(CKPT_DIR) if f.endswith(".pt")]
    if mode:
        files = [f for f in files if f.startswith(f"wgan_{mode}_")]
    if not files:
        return None
    files.sort(key=lambda f: os.path.getmtime(os.path.join(CKPT_DIR, f)))
    return os.path.join(CKPT_DIR, files[-1])