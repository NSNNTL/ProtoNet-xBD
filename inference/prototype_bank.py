"""
prototype_bank.py
Manages a bank of class prototypes for stable ProtoNet inference.

Supports:
  - Computing prototypes from a labeled reference set
  - Saving / loading prototype banks to disk (for fast inference)
  - Online prototype updating (exponential moving average)
"""

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch

log = logging.getLogger(__name__)

DAMAGE_NAMES = {0: "no-damage", 1: "minor-damage", 2: "major-damage", 3: "destroyed"}


class PrototypeBank:
    """
    Stores and manages class prototype vectors for ProtoNet inference.

    Args:
        embedding_dim:  dimensionality of each prototype (default 512)
        n_classes:      number of damage classes (default 4)
        device:         torch device
        momentum:       EMA momentum for online updates (0 = static, 1 = replace)
    """

    def __init__(
        self,
        embedding_dim: int   = 512,
        n_classes:     int   = 4,
        device:        torch.device = torch.device("cpu"),
        momentum:      float = 0.0,
    ):
        self.embedding_dim = embedding_dim
        self.n_classes     = n_classes
        self.device        = device
        self.momentum      = momentum

        self.prototypes: Optional[torch.Tensor] = None    # [N, D]
        self.counts: dict = {i: 0 for i in range(n_classes)}
        self.metadata: dict = {}

    # ── Build from labeled dataset ─────────────────────────────────────────

    def build_from_dataset(
        self,
        model,                       # ProtoNet instance
        dataset,                     # XBDPatchDataset
        k_per_class: int = 50,
        batch_size:  int = 64,
    ) -> torch.Tensor:
        """
        Compute prototypes from k_per_class examples per class in dataset.
        Returns prototypes tensor [N, D].
        """
        from torch.utils.data import DataLoader, Subset

        class_indices = dataset.get_class_indices()
        support_pre, support_post, support_lbl = [], [], []

        for orig_cls, idxs in sorted(class_indices.items()):
            cls = orig_cls - 1
            chosen = idxs[:k_per_class]
            sub = Subset(dataset, chosen)
            loader = DataLoader(sub, batch_size=batch_size, shuffle=False)
            for pre, post, _ in loader:
                support_pre.append(pre)
                support_post.append(post)
                support_lbl.extend([cls] * len(pre))
            self.counts[cls] = len(chosen)
            log.info(f"  Class {DAMAGE_NAMES[cls]:16s}: {len(chosen)} support examples")

        sup_pre  = torch.cat(support_pre).to(self.device)
        sup_post = torch.cat(support_post).to(self.device)
        sup_lbl  = torch.tensor(support_lbl, device=self.device)

        with torch.no_grad():
            self.prototypes = model.compute_prototypes(
                sup_pre, sup_post, sup_lbl, self.n_classes
            )

        log.info(f"Built prototype bank: {self.prototypes.shape}")
        return self.prototypes

    # ── Online update ──────────────────────────────────────────────────────

    def update(self, new_prototypes: torch.Tensor):
        """
        Update prototypes using exponential moving average.
        If momentum=0, prototypes are static (no update).
        """
        if self.momentum == 0.0 or self.prototypes is None:
            self.prototypes = new_prototypes.to(self.device)
        else:
            self.prototypes = (
                (1 - self.momentum) * self.prototypes +
                self.momentum * new_prototypes.to(self.device)
            )

    # ── Persistence ───────────────────────────────────────────────────────

    def save(self, path: str):
        """Save prototype bank to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "prototypes":   self.prototypes.cpu(),
            "counts":       self.counts,
            "metadata":     self.metadata,
            "embedding_dim": self.embedding_dim,
            "n_classes":    self.n_classes,
        }, path)
        log.info(f"Saved prototype bank to {path}")

    @classmethod
    def load(cls, path: str, device: torch.device) -> "PrototypeBank":
        """Load a saved prototype bank from disk."""
        ckpt = torch.load(path, map_location=device)
        bank = cls(
            embedding_dim=ckpt["embedding_dim"],
            n_classes=ckpt["n_classes"],
            device=device,
        )
        bank.prototypes = ckpt["prototypes"].to(device)
        bank.counts     = ckpt.get("counts", {})
        bank.metadata   = ckpt.get("metadata", {})
        log.info(f"Loaded prototype bank from {path} "
                 f"(shape={bank.prototypes.shape})")
        return bank

    # ── Properties ────────────────────────────────────────────────────────

    @property
    def tensor(self) -> torch.Tensor:
        if self.prototypes is None:
            raise RuntimeError("Prototype bank is empty. Call build_from_dataset() first.")
        return self.prototypes

    def __repr__(self):
        status = f"{self.prototypes.shape}" if self.prototypes is not None else "empty"
        return f"PrototypeBank({status}, device={self.device})"
