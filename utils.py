import torch
import torchvision
import os

def save_examples(gen, loader, epoch, device, folder="saved_images"):
    os.makedirs(folder, exist_ok=True)
    gen.eval()
    with torch.no_grad():
        input_img, real_img = next(iter(loader))
        input_img = input_img.to(device)
        fake_img  = gen(input_img)
        # Strip: input | generated | real
        grid = torch.cat([input_img.cpu(),
                          fake_img.cpu(),
                          real_img], dim=3)
        torchvision.utils.save_image(
            grid * 0.5 + 0.5,
            f"{folder}/epoch_{epoch+1:03d}.png"
        )
        print(f"  Saved → {folder}/epoch_{epoch+1:03d}.png")
    gen.train()

def save_checkpoint(model, optimizer, filepath):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "optimizer":  optimizer.state_dict()
    }, filepath)

def load_checkpoint(filepath, model, optimizer, lr, device):
    ckpt = torch.load(filepath, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    optimizer.load_state_dict(ckpt["optimizer"])
    for pg in optimizer.param_groups:
        pg["lr"] = lr
    print(f"  Loaded ← {filepath}")