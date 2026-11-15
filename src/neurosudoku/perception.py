"""Neural perception: a small CNN that reads one Sudoku cell.

Classes: 0 = blank cell, 1..9 = digit.  Trained on the MNIST *training* split
(digit 0 is dropped, it never occurs in Sudoku) plus synthetic blank tiles,
with random Gaussian pixel noise as augmentation.  Output probabilities are
calibrated with temperature scaling on a held-out validation split so that
they can be used as costs (-log p) by the symbolic repair step.
"""

import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Resolve against the repo root (parent of src/), not the caller's CWD,
# so the pretrained model loads no matter where Python is launched from.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_PATH = os.path.join(_REPO_ROOT, "models", "digit_cnn.pt")


class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.drop = nn.Dropout(0.3)
        self.fc1 = nn.Linear(128 * 3 * 3, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):                            # x: (B, 1, 28, 28)
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)   # 14x14
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)   # 7x7
        x = F.max_pool2d(F.relu(self.conv3(x)), 2)   # 3x3
        x = self.drop(torch.flatten(x, 1))
        x = self.drop(F.relu(self.fc1(x)))
        return self.fc2(x)                           # logits


def _training_arrays(root="data", n_blank=6000, seed=0):
    from torchvision.datasets import MNIST
    ds = MNIST(root=root, train=True, download=True)
    x = ds.data.numpy().astype(np.float32) / 255.0
    y = ds.targets.numpy().astype(np.int64)
    keep = y != 0
    x, y = x[keep], y[keep]
    blanks = np.zeros((n_blank, 28, 28), dtype=np.float32)
    x = np.concatenate([x, blanks])
    y = np.concatenate([y, np.zeros(n_blank, dtype=np.int64)])
    perm = np.random.default_rng(seed).permutation(len(x))
    return x[perm], y[perm]


def _add_noise(x, max_sigma, gen):
    sigma = torch.rand(x.shape[0], 1, 1, 1, generator=gen) * max_sigma
    return (x + torch.randn(x.shape, generator=gen) * sigma).clamp(0.0, 1.0)


def train(root="data", out=DEFAULT_PATH, epochs=3, batch_size=128, lr=1e-3,
          max_noise=0.3, n_val=5000, seed=0, log=print):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    x, y = _training_arrays(root, seed=seed)
    x = torch.from_numpy(x).unsqueeze(1)
    y = torch.from_numpy(y)
    xv, yv, xt, yt = x[:n_val], y[:n_val], x[n_val:], y[n_val:]
    xv = _add_noise(xv, max_noise, gen)  # fixed noisy validation set

    model = DigitCNN()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr * 3, total_steps=epochs * math.ceil(len(xt) / batch_size))
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xt), generator=gen)
        total = 0.0
        for i in range(0, len(xt), batch_size):
            idx = perm[i:i + batch_size]
            xb = _add_noise(xt[idx], max_noise, gen)
            loss = F.cross_entropy(model(xb), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        acc = _accuracy(model, xv, yv)
        log(f"epoch {ep + 1}/{epochs}  train loss {total / len(xt):.4f}  val acc {acc:.4f}")

    temperature = fit_temperature(model, xv, yv)
    log(f"temperature scaling: T = {temperature:.3f}")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "temperature": temperature,
                "val_acc": _accuracy(model, xv, yv)}, out)
    log(f"saved {out}")
    return model, temperature


@torch.no_grad()
def _logits(model, x, batch=2048):
    model.eval()
    return torch.cat([model(x[i:i + batch]) for i in range(0, len(x), batch)])


def _accuracy(model, x, y):
    return (_logits(model, x).argmax(1) == y).float().mean().item()


def fit_temperature(model, x, y):
    """Temperature T minimising validation negative log-likelihood (grid search)."""
    logits = _logits(model, x)
    best_t, best_nll = 1.0, float("inf")
    for t in np.arange(0.5, 5.01, 0.05):
        nll = F.cross_entropy(logits / t, y).item()
        if nll < best_nll:
            best_t, best_nll = float(t), nll
    return best_t


class CellReader:
    """Loads the trained CNN and turns cell images into class probabilities."""

    def __init__(self, path=None):
        path = path or DEFAULT_PATH
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"CNN checkpoint not found: {path}\n"
                "Train it with: python scripts/train_cnn.py\n"
                "(or pass an explicit path to CellReader).")
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        self.model = DigitCNN()
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.temperature = float(ckpt["temperature"])

    @torch.no_grad()
    def probs(self, tiles):
        """tiles: (n, 28, 28) float array in [0, 1] -> (n, 10) probabilities."""
        x = torch.from_numpy(np.asarray(tiles, dtype=np.float32)).unsqueeze(1)
        return F.softmax(self.model(x) / self.temperature, dim=1).numpy()
