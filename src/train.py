# Training script
import argparse
import torch
from torch import autograd, optim
from tqdm import tqdm

from .config import (
    DEVICE, Z_DIM, NUM_CLASSES, BATCH_SIZE, EPOCHS, N_CRITIC,
    LAMBDA_GP, CLIP_VALUE, LR_GP, BETAS_GP, LR_CLIP,
)
from .data import get_loader
from .models import Generator, Critic
from .utils import save_ckpt, load_ckpt, latest_ckpt


def gradient_penalty(C, real, fake, labels, device):
    b = real.size(0)
    eps = torch.rand(b, 1, 1, 1, device=device)
    interp = (eps * real + (1 - eps) * fake).requires_grad_(True)
    scores = C(interp, labels)
    grads = autograd.grad(
        outputs=scores, inputs=interp,
        grad_outputs=torch.ones_like(scores),
        create_graph=True, retain_graph=True,
    )[0]
    grads = grads.view(b, -1)
    return ((grads.norm(2, dim=1) - 1) ** 2).mean()


def train(mode="gp", epochs=EPOCHS, batch_size=BATCH_SIZE,
          resume=False, log_callback=None, stop_flag=None):
    device = DEVICE
    loader = get_loader(batch_size)
    G = Generator().to(device)
    C = Critic().to(device)

    if mode == "gp":
        opt_g = optim.Adam(G.parameters(), lr=LR_GP, betas=BETAS_GP)
        opt_c = optim.Adam(C.parameters(), lr=LR_GP, betas=BETAS_GP)
    else:
        opt_g = optim.RMSprop(G.parameters(), lr=LR_CLIP)
        opt_c = optim.RMSprop(C.parameters(), lr=LR_CLIP)

    start_epoch = 0
    if resume:
        p = latest_ckpt(mode)
        if p:
            start_epoch, _ = load_ckpt(p, G, C, opt_g, opt_c, map_location=device)
            start_epoch += 1
            print(f"[resume] from {p} at epoch {start_epoch}")

    step = 0
    for epoch in range(start_epoch, epochs):
        pbar = tqdm(loader, desc=f"epoch {epoch+1}/{epochs} [{mode}]")
        for real, labels in pbar:
            if stop_flag is not None and stop_flag():
                save_ckpt(G, C, opt_g, opt_c, epoch, mode)
                return
            real = real.to(device)
            labels = labels.to(device)
            b = real.size(0)

            # --- Critic ---
            for _ in range(N_CRITIC):
                z = torch.randn(b, Z_DIM, device=device)
                fake_labels = torch.randint(0, NUM_CLASSES, (b,), device=device)
                fake = G(z, fake_labels).detach()
                loss_c = C(fake, fake_labels).mean() - C(real, labels).mean()
                if mode == "gp":
                    gp = gradient_penalty(C, real, fake, fake_labels, device)
                    loss_c = loss_c + LAMBDA_GP * gp
                opt_c.zero_grad()
                loss_c.backward()
                opt_c.step()
                if mode == "clip":
                    for p in C.parameters():
                        p.data.clamp_(-CLIP_VALUE, CLIP_VALUE)

            # --- Generator ---
            z = torch.randn(b, Z_DIM, device=device)
            gen_labels = torch.randint(0, NUM_CLASSES, (b,), device=device)
            fake = G(z, gen_labels)
            loss_g = -C(fake, gen_labels).mean()
            opt_g.zero_grad()
            loss_g.backward()
            opt_g.step()

            w_est = float(-loss_c.detach().cpu())
            pbar.set_postfix(loss_c=float(loss_c), loss_g=float(loss_g), W=w_est)
            if log_callback is not None:
                log_callback(step, float(loss_c), float(loss_g), w_est, G)
            step += 1

        save_ckpt(G, C, opt_g, opt_c, epoch, mode)
    return G, C


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gp", "clip"], default="gp")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch", type=int, default=BATCH_SIZE)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    train(mode=args.mode, epochs=args.epochs, batch_size=args.batch, resume=args.resume)