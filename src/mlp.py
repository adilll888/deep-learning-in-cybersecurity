"""
PyTorch MLP for binary intrusion detection.

Architecture (ResidualMLP):
    input -> Linear(d, width) -> LayerNorm -> GELU
          -> N x ResidualBlock(width)            # explicit architectural choice
          -> Linear(width, bottleneck) -> LayerNorm -> GELU -> Dropout
          -> Linear(bottleneck, 1)  (logit)

ResidualBlock:  x + Dropout(Linear(GELU(Linear(LayerNorm(x)))))
Residual (skip) connections keep gradients flowing through the deeper network
and let each block learn only a correction to the previous representation,
which makes training stable even with strong dropout and weight decay.

Training: AdamW, cosine-annealing learning rate, class-weighted
BCEWithLogitsLoss (pos_weight) or focal loss, early stopping on validation
PR-AUC with restoration of the best checkpoint.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .metrics import pr_auc


def get_device() -> torch.device:
    """Apple-Silicon GPU (MPS) on a Mac, CUDA on NVIDIA, otherwise CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    """Make weight init, dropout masks and batch order reproducible."""
    np.random.seed(seed)
    torch.manual_seed(seed)


class ResidualBlock(nn.Module):
    """Pre-norm residual block: x + F(x)."""

    def __init__(self, width: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.fc1(self.norm(x))
        h = F.gelu(h)
        h = self.drop(self.fc2(h))
        return x + h  # skip connection


class ResidualMLP(nn.Module):
    """MLP with an input projection, residual blocks and a bottleneck head."""

    def __init__(self, n_features: int, width: int = 128, n_blocks: int = 2,
                 bottleneck: int = 32, dropout: float = 0.2):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(n_features, width), nn.LayerNorm(width), nn.GELU())
        self.blocks = nn.Sequential(*[ResidualBlock(width, dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(
            nn.Linear(width, bottleneck), nn.LayerNorm(bottleneck), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(bottleneck, 1),
        )

    def forward(self, x):
        return self.head(self.blocks(self.stem(x))).squeeze(-1)  # raw logit


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class FocalLoss(nn.Module):
    """
    Binary focal loss (Lin et al., 2017) with an alpha weight for the positive
    class. Down-weights easy, already well-classified flows so that training
    focuses on the hard, rare ones.
    """

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = torch.exp(-bce)  # probability of the true class
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        return (alpha_t * (1 - p_t) ** self.gamma * bce).mean()


@torch.no_grad()
def predict_proba(model, X: np.ndarray, device=None, batch_size: int = 16384) -> np.ndarray:
    """Attack probability for every row of X."""
    device = device or next(model.parameters()).device
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i:i + batch_size]).to(device)
        out.append(torch.sigmoid(model(xb)).float().cpu().numpy())
    return np.concatenate(out)


def train_mlp(X_train, y_train, X_val, y_val, *, seed=42, lr=1e-3, weight_decay=1e-4,
              loss="weighted_bce", width=128, n_blocks=2, bottleneck=32, dropout=0.2,
              batch_size=2048, max_epochs=30, patience=5, device=None, verbose=True):
    """
    Train one ResidualMLP and return (model, history, train_seconds).

    Early stopping: after every epoch the validation PR-AUC is computed; the
    best weights are kept and restored at the end; training stops after
    `patience` epochs without improvement.
    """
    set_seed(seed)
    device = device or get_device()
    model = ResidualMLP(X_train.shape[1], width, n_blocks, bottleneck, dropout).to(device)

    # Class imbalance: pos_weight = (#benign / #attack) makes one missed attack
    # cost as much as all the benign flows it is outnumbered by.
    n_pos = float(y_train.sum())
    n_neg = float(len(y_train) - n_pos)
    if loss == "weighted_bce":
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_neg / n_pos, device=device))
    elif loss == "focal":
        criterion = FocalLoss(alpha=0.75, gamma=2.0)
    else:
        raise ValueError(loss)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    Xt = torch.from_numpy(X_train)
    yt = torch.from_numpy(y_train.astype(np.float32))
    generator = torch.Generator().manual_seed(seed)

    history = {"epoch": [], "train_loss": [], "val_loss": [], "val_pr_auc": [], "lr": []}
    best_score, best_state, bad_epochs = -np.inf, None, 0
    start = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(len(Xt), generator=generator)
        running, seen = 0.0, 0
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = Xt[idx].to(device), yt[idx].to(device)
            optimizer.zero_grad(set_to_none=True)
            batch_loss = criterion(model(xb), yb)
            batch_loss.backward()
            optimizer.step()
            running += batch_loss.item() * len(idx)
            seen += len(idx)
        scheduler.step()

        # ---- validation ----
        val_prob = predict_proba(model, X_val, device)
        with torch.no_grad():
            vp = torch.from_numpy(np.clip(val_prob, 1e-7, 1 - 1e-7))
            val_logits = torch.log(vp / (1 - vp)).to(device)
            val_loss = criterion(val_logits, torch.from_numpy(y_val.astype(np.float32)).to(device)).item()
        score = pr_auc(y_val, val_prob)

        history["epoch"].append(epoch)
        history["train_loss"].append(running / seen)
        history["val_loss"].append(val_loss)
        history["val_pr_auc"].append(score)
        history["lr"].append(optimizer.param_groups[0]["lr"])
        if verbose:
            print(f"  epoch {epoch:2d}  train_loss={running / seen:.4f}  "
                  f"val_loss={val_loss:.4f}  val_PR-AUC={score:.5f}")

        if score > best_score + 1e-5:
            best_score, best_state, bad_epochs = score, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                if verbose:
                    print(f"  early stop at epoch {epoch}; best val PR-AUC={best_score:.5f}")
                break

    model.load_state_dict(best_state)  # checkpoint restoration
    history["best_epoch"] = int(history["epoch"][int(np.argmax(history["val_pr_auc"]))])
    return model, history, time.perf_counter() - start
