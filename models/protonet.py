"""
protonet.py
Full Prototypical Network for xBD building damage classification.

Combines:
  - SiameseEncoder    (shared ResNet-34 backbone)
  - ChangeDiffusionFusion (concat + diff MLP)
  - Prototype computation and nearest-prototype classification
"""

from typing import Optional, Tuple, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.encoder import SiameseEncoder
from models.fusion  import ChangeDiffusionFusion


class ProtoNet(nn.Module):
    """
    Prototypical Network for bi-temporal building damage classification.

    Forward pass (training — episodic):
        Given support and query sets, compute prototypes from support,
        classify queries by nearest prototype, return logits + loss.

    Forward pass (inference):
        Given pre-computed prototypes and a query patch, return predicted label.

    Args:
        backbone:       timm backbone name (default 'resnet34')
        pretrained:     ImageNet initialization (default True)
        embedding_dim:  final embedding / prototype dimension (default 512)
        dropout:        MLP dropout (default 0.3)
        distance:       'euclidean' or 'cosine' (default 'euclidean')
        use_diff:       include |h_post - h_pre| in fusion (default True)
    """

    def __init__(
        self,
        backbone:      str   = "resnet34",
        pretrained:    bool  = True,
        embedding_dim: int   = 512,
        dropout:       float = 0.3,
        distance:      str   = "euclidean",
        use_diff:      bool  = True,
    ):
        super().__init__()
        self.distance = distance

        self.encoder = SiameseEncoder(
            backbone=backbone,
            pretrained=pretrained,
            output_dim=embedding_dim,
        )
        self.fusion = ChangeDiffusionFusion(
            input_dim=embedding_dim,
            output_dim=embedding_dim,
            dropout=dropout,
            use_diff=use_diff,
        )
        self.embedding_dim = embedding_dim

    # ── Core embedding ────────────────────────────────────────────────────────

    def embed(self, x_pre: torch.Tensor, x_post: torch.Tensor) -> torch.Tensor:
        """
        Embed a batch of patch pairs into the prototype space.
        Returns z: [B, embedding_dim]
        """
        h_pre, h_post = self.encoder(x_pre, x_post)
        z = self.fusion(h_pre, h_post)
        return z

    # ── Prototype computation ─────────────────────────────────────────────────

    def compute_prototypes(
        self,
        support_pre:    torch.Tensor,   # [N*K, 3, H, W]
        support_post:   torch.Tensor,   # [N*K, 3, H, W]
        support_labels: torch.Tensor,   # [N*K]
        n_way:          int,
    ) -> torch.Tensor:
        """
        Compute class prototypes as mean embeddings over support set.
        Returns prototypes: [N, embedding_dim]
        """
        z = self.embed(support_pre, support_post)           # [N*K, D]
        prototypes = torch.zeros(n_way, self.embedding_dim, device=z.device)

        for cls in range(n_way):
            mask = (support_labels == cls)
            prototypes[cls] = z[mask].mean(dim=0)

        return prototypes

    # ── Distance computation ──────────────────────────────────────────────────

    def compute_distances(
        self,
        query_embeddings: torch.Tensor,   # [Q, D]
        prototypes:       torch.Tensor,   # [N, D]
    ) -> torch.Tensor:
        """
        Compute pairwise distances between query embeddings and prototypes.
        Returns distances: [Q, N]  (lower = closer)
        """
        if self.distance == "euclidean":
            # Squared Euclidean: ||q - c||^2
            q = query_embeddings.unsqueeze(1)     # [Q, 1, D]
            p = prototypes.unsqueeze(0)           # [1, N, D]
            return ((q - p) ** 2).sum(dim=-1)    # [Q, N]

        elif self.distance == "cosine":
            q_norm = F.normalize(query_embeddings, p=2, dim=-1)   # [Q, D]
            p_norm = F.normalize(prototypes,        p=2, dim=-1)   # [N, D]
            # Cosine similarity → distance = 1 - similarity
            sim = q_norm @ p_norm.T                                # [Q, N]
            return 1.0 - sim

        else:
            raise ValueError(f"Unknown distance metric: {self.distance}")

    # ── Episodic forward (training) ───────────────────────────────────────────

    def forward(
        self,
        support_pre:    torch.Tensor,   # [N*K, 3, H, W]
        support_post:   torch.Tensor,   # [N*K, 3, H, W]
        support_labels: torch.Tensor,   # [N*K]  0-indexed
        query_pre:      torch.Tensor,   # [N*Q, 3, H, W]
        query_post:     torch.Tensor,   # [N*Q, 3, H, W]
        n_way:          int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Episodic forward pass.

        Returns:
            logits: [N*Q, N]  — log-softmax scores over classes
            prototypes: [N, D]
        """
        prototypes = self.compute_prototypes(
            support_pre, support_post, support_labels, n_way
        )
        query_z = self.embed(query_pre, query_post)          # [N*Q, D]
        dists   = self.compute_distances(query_z, prototypes) # [N*Q, N]
        logits  = -dists                                      # higher = closer
        return logits, prototypes

    # ── Inference ────────────────────────────────────────────────────────────

    @torch.no_grad()
    def predict(
        self,
        x_pre:      torch.Tensor,   # [B, 3, H, W]
        x_post:     torch.Tensor,   # [B, 3, H, W]
        prototypes: torch.Tensor,   # [N, D]
    ) -> torch.Tensor:
        """
        Predict damage class for a batch of building patches.
        Returns predicted class indices: [B]  (0-indexed)
        """
        z    = self.embed(x_pre, x_post)
        dist = self.compute_distances(z, prototypes)
        return dist.argmin(dim=-1)

    # ── Optimizer param groups ────────────────────────────────────────────────

    def get_param_groups(self, lr: float = 1e-3, backbone_lr_factor: float = 0.1):
        """
        Returns optimizer param groups with separate LRs for backbone vs. head.
        Backbone gets lr × backbone_lr_factor (e.g. 1e-4) to preserve pretrained features.
        """
        return [
            {"params": self.encoder.get_backbone_params(),
             "lr": lr * backbone_lr_factor,
             "name": "backbone"},
            {"params": list(self.encoder.get_head_params()) +
                        list(self.fusion.parameters()),
             "lr": lr,
             "name": "head"},
        ]
