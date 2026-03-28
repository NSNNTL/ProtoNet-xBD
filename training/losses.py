"""
losses.py
Prototypical Network loss for episodic training.

The loss is cross-entropy over the softmax of negative distances
between query embeddings and class prototypes.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PrototypicalLoss(nn.Module):
    """
    Standard prototypical loss from Snell et al. 2017.

    L = -1/(N*Q) * sum_{i,k} log P(y=k | x_i)
    where P(y=k | x_i) = softmax(-||z_i - c_k||^2)
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        logits:       torch.Tensor,   # [N*Q, N]  (raw scores, not softmax)
        query_labels: torch.Tensor,   # [N*Q]     0-indexed class labels
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            loss:     scalar cross-entropy loss
            accuracy: episode accuracy (float)
        """
        loss = F.cross_entropy(logits, query_labels)
        preds = logits.argmax(dim=-1)
        acc   = (preds == query_labels).float().mean()
        return loss, acc
