"""D4: a small CNN on the pooled log spectrogram (64 bands x frames), CPU only (PyTorch).

Architecture (fixed before any test data was seen):
    conv 3x3 (1->8) + ReLU + maxpool 2 -> conv 3x3 (8->16) + ReLU + maxpool 2
    -> conv 3x3 (16->32) + ReLU -> global average + global max pooling -> linear (64->1)
Training: binary cross-entropy, Adam (lr 1e-3), 12 epochs, batch 32, seed fixed, on TUNING
windows only (H1 at every power of the grid, with random payloads and, for W3, random keys
other than the true one; H0 from tuning-room silence).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

EPOCHS, BATCH, LR, SEED = 12, 32, 1e-3, 7


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU())
        self.head = nn.Linear(64, 1)

    def forward(self, x):
        h = self.f(x)
        h = torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1)
        return self.head(h).squeeze(1)


def n_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def train(X: np.ndarray, y: np.ndarray) -> tuple[SmallCNN, dict]:
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = SmallCNN()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    lossf = nn.BCEWithLogitsLoss()
    Xt = torch.from_numpy(X[:, None])
    yt = torch.from_numpy(y.astype(np.float32))
    hist = []
    for ep in range(EPOCHS):
        idx = rng.permutation(len(X))
        tot = 0.0
        model.train()
        for i in range(0, len(idx), BATCH):
            b = idx[i:i + BATCH]
            opt.zero_grad()
            loss = lossf(model(Xt[b]), yt[b])
            loss.backward()
            opt.step()
            tot += float(loss) * len(b)
        hist.append(tot / len(X))
    return model, dict(epochs=EPOCHS, loss=hist, params=n_params(model))


@torch.no_grad()
def score(model, X: np.ndarray) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), 256):
        out.append(model(torch.from_numpy(X[i:i + 256, None])).numpy())
    return np.concatenate(out) if out else np.zeros(0)
