import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm
import os

import config
from dataset import FacadesDataset
from generator import Generator
from discriminator import Discriminator
from utils import save_examples, save_checkpoint

def train():
    # ── Dataset ─────────────────────────────────────────
    train_dataset = FacadesDataset("data/facades", split="train")
    train_loader  = DataLoader(
        train_dataset,
        batch_size  = config.BATCH_SIZE,
        shuffle     = True,
        num_workers = 2,          # Parallel data loading
        pin_memory  = True        # Faster CPU→GPU transfer
    )

    # ── Models on GPU ────────────────────────────────────
    gen  = Generator().to(config.DEVICE)
    disc = Discriminator().to(config.DEVICE)

    print(f"\nGenerator     params: {sum(p.numel() for p in gen.parameters()):,}")
    print(f"Discriminator params: {sum(p.numel() for p in disc.parameters()):,}\n")

    # ── Optimizers ───────────────────────────────────────
    opt_gen  = torch.optim.Adam(gen.parameters(),
                                lr=config.LEARNING_RATE, betas=(0.5, 0.999))
    opt_disc = torch.optim.Adam(disc.parameters(),
                                lr=config.LEARNING_RATE, betas=(0.5, 0.999))

    # ── Loss Functions ───────────────────────────────────
    bce = nn.BCEWithLogitsLoss()
    l1  = nn.L1Loss()

    # ── Mixed Precision Scaler (RTX GPU speedup) ─────────
    scaler_gen  = GradScaler()
    scaler_disc = GradScaler()

    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)

    # ── Training Loop ────────────────────────────────────
    for epoch in range(config.NUM_EPOCHS):
        loop = tqdm(train_loader,
                    desc=f"Epoch [{epoch+1}/{config.NUM_EPOCHS}]",
                    leave=True)
        d_losses, g_losses = [], []

        for input_img, real_img in loop:
            input_img = input_img.to(config.DEVICE, non_blocking=True)
            real_img  = real_img.to(config.DEVICE,  non_blocking=True)

            # ── Train Discriminator ──────────────────────
            with autocast():
                fake_img     = gen(input_img)
                d_real       = disc(input_img, real_img)
                d_fake       = disc(input_img, fake_img.detach())
                loss_d_real  = bce(d_real, torch.ones_like(d_real))
                loss_d_fake  = bce(d_fake, torch.zeros_like(d_fake))
                loss_d       = (loss_d_real + loss_d_fake) / 2

            opt_disc.zero_grad()
            scaler_disc.scale(loss_d).backward()
            scaler_disc.step(opt_disc)
            scaler_disc.update()

            # ── Train Generator ──────────────────────────
            with autocast():
                d_fake_g   = disc(input_img, fake_img)
                loss_g_adv = bce(d_fake_g, torch.ones_like(d_fake_g))
                loss_g_l1  = l1(fake_img, real_img) * config.L1_LAMBDA
                loss_g     = loss_g_adv + loss_g_l1

            opt_gen.zero_grad()
            scaler_gen.scale(loss_g).backward()
            scaler_gen.step(opt_gen)
            scaler_gen.update()

            d_losses.append(loss_d.item())
            g_losses.append(loss_g.item())
            loop.set_postfix(
                D     = f"{loss_d.item():.3f}",
                G     = f"{loss_g.item():.3f}",
                VRAM  = f"{torch.cuda.memory_reserved(0)/1e9:.1f}GB"
            )

        avg_d = sum(d_losses) / len(d_losses)
        avg_g = sum(g_losses) / len(g_losses)
        print(f"  Avg → D: {avg_d:.4f} | G: {avg_g:.4f}")

        # ── Save every N epochs ──────────────────────────
        if (epoch + 1) % config.SAVE_FREQ == 0:
            save_examples(gen, train_loader, epoch, config.DEVICE)
            save_checkpoint(gen,  opt_gen,
                f"{config.CHECKPOINT_DIR}/gen_epoch{epoch+1}.pth")
            save_checkpoint(disc, opt_disc,
                f"{config.CHECKPOINT_DIR}/disc_epoch{epoch+1}.pth")

if __name__ == "__main__":
    train()