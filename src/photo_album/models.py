"""Attention classifier over a set of image features, and the per-image segmentation head."""
import torch
from torch import nn


def _init_like_keras(module):
    for layer in module.modules():
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)


class AttentionClassifier(nn.Module):
    """score = Linear(x); weights = softmax over images; pooled -> 128 ReLU -> classes."""

    def __init__(self, dim, classes, hidden=128):
        super().__init__()
        self.score = nn.Linear(dim, 1)
        self.hidden = nn.Linear(dim, hidden)
        self.out = nn.Linear(hidden, classes)
        _init_like_keras(self)

    def forward(self, x):
        """x: (albums, images, dim) -> logits (albums, classes), weights (albums, images)."""
        weights = self.score(x).squeeze(-1).softmax(dim=1)
        pooled = (weights.unsqueeze(-1) * x).sum(dim=1)
        return self.out(torch.relu(self.hidden(pooled))), weights

    def forward_groups(self, x, starts):
        """Same computation for albums of different length.

        x: (images, dim); starts: first row of each album, beginning with 0.
        """
        lengths = torch.diff(torch.as_tensor([*starts, len(x)]))
        group = torch.repeat_interleave(torch.arange(len(starts)), lengths).to(x.device)
        score = self.score(x).squeeze(-1)
        top = torch.full((len(starts),), -torch.inf, device=x.device, dtype=score.dtype)
        top = top.scatter_reduce(0, group, score, "amax")
        weights = (score - top[group]).exp()
        total = torch.zeros(len(starts), device=x.device, dtype=score.dtype)
        weights = weights / total.index_add(0, group, weights)[group]
        pooled = torch.zeros(len(starts), x.shape[1], device=x.device, dtype=x.dtype)
        pooled = pooled.index_add(0, group, weights.unsqueeze(-1) * x)
        return self.out(torch.relu(self.hidden(pooled))), weights


class ImageClassifier(nn.Linear):
    """One dense layer; its confidence vectors decide where a photo stream is cut."""

    def __init__(self, dim, classes):
        super().__init__(dim, classes)
        _init_like_keras(self)
