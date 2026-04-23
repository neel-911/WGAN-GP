# Configuration settings
import os
import torch

IMG_SIZE = 32
CHANNELS = 3
NUM_CLASSES = 10
Z_DIM = 128
EMBED_DIM = 50

BATCH_SIZE = 64
EPOCHS = 50
N_CRITIC = 5
LAMBDA_GP = 10
CLIP_VALUE = 0.01

LR_GP = 1e-4
BETAS_GP = (0.0, 0.9)
LR_CLIP = 5e-5

DATA_DIR = "./data"
CKPT_DIR = "./checkpoints"
ASSETS_DIR = "./assets"
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(ASSETS_DIR, exist_ok=True)

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")