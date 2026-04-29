import os
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import random

class FacadesDataset(Dataset):
    def __init__(self, root_dir, split="train"):
        self.image_dir = os.path.join(root_dir, split)
        self.files = sorted([
            f for f in os.listdir(self.image_dir)
            if f.endswith(".jpg") or f.endswith(".png")
        ])
        print(f"  [{split}] Found {len(self.files)} images")

    def transform(self, input_img, target_img):
        resize = T.Resize((286, 286))
        input_img  = resize(input_img)
        target_img = resize(target_img)

        # Same random crop for both images
        i, j, h, w = T.RandomCrop.get_params(input_img, (256, 256))
        input_img  = TF.crop(input_img,  i, j, h, w)
        target_img = TF.crop(target_img, i, j, h, w)

        # Same random flip for both images
        if random.random() > 0.5:
            input_img  = TF.hflip(input_img)
            target_img = TF.hflip(target_img)

        # Normalize to [-1, 1] for Tanh output
        norm = T.Compose([T.ToTensor(), T.Normalize([0.5]*3, [0.5]*3)])
        return norm(input_img), norm(target_img)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = os.path.join(self.image_dir, self.files[idx])
        full_img = Image.open(path).convert("RGB")
        w, h = full_img.size
        input_img  = full_img.crop((0,    0, w//2, h))
        target_img = full_img.crop((w//2, 0, w,    h))
        return self.transform(input_img, target_img)