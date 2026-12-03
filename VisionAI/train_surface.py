"""Train on aligned, normal inspection images. Calibrate residual thresholds separately."""

import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from vision.core import MODELS


class NormalImages(Dataset):
    def __init__(self, folder):
        self.files = sorted(
            p
            for p in Path(folder).rglob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        with Image.open(self.files[idx]) as im:
            return torch.from_numpy(
                np.asarray(im.convert("L").resize((128, 128)), dtype="float32")[None]
                / 255
            )


def train(folder, epochs):
    samples = NormalImages(folder)
    if not samples or epochs < 1:
        raise ValueError("Provide normal images and a positive epoch count.")
    torch.manual_seed(7)
    net = nn.Sequential(
        nn.Conv2d(1, 8, 3, 2, 1),
        nn.ReLU(),
        nn.Conv2d(8, 4, 3, 2, 1),
        nn.ReLU(),
        nn.ConvTranspose2d(4, 8, 4, 2, 1),
        nn.ReLU(),
        nn.ConvTranspose2d(8, 1, 4, 2, 1),
        nn.Sigmoid(),
    )
    optimizer = torch.optim.Adam(net.parameters())
    loader = DataLoader(samples, batch_size=8, shuffle=True)
    for epoch in range(epochs):
        for images in loader:
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(net(images), images)
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch+1} final batch MSE {loss.item():.6f}")
    MODELS.mkdir(exist_ok=True)
    dest = MODELS / "surface-ae.pt"
    temp = dest.with_suffix(".tmp")
    torch.jit.script(net.eval()).save(str(temp))
    temp.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("normal_folder")
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()
    train(args.normal_folder, args.epochs)
