"""
fusion.py
Change-difference fusion module for bi-temporal damage classification.

Fuses pre- and post-disaster feature vectors as:
    z = MLP([h_pre || h_post || |h_post - h_pre|])

This explicit difference term provides an inductive bias toward
change-relevant features, as demonstrated in the ablation study.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChangeDiffusionFusion(nn.Module):
    """
    Fuses Siamese branch outputs into a single change embedding.

    z = MLP(concat(h_pre, h_post, |h_post - h_pre|))

    Args:
        input_dim:    dimension of each branch output (e.g. 512)
        output_dim:   final embedding dimension (default 512)
        dropout:      dropout rate in MLP (default 0.3)
        use_diff:     include absolute difference term (ablation flag)
    """

    def __init__(
        self,
        input_dim:  int   = 512,
        output_dim: int   = 512,
        dropout:    float = 0.3,
        use_diff:   bool  = True,
    ):
        super().__init__()
        self.use_diff  = use_diff
        self.input_dim = input_dim

        concat_dim = input_dim * 3 if use_diff else input_dim * 2

        self.mlp = nn.Sequential(
            nn.Linear(concat_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(1024, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(inplace=True),
        )

        self.out_dim = output_dim
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(
        self,
        h_pre:  torch.Tensor,
        h_post: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            h_pre:  [B, input_dim]
            h_post: [B, input_dim]
        Returns:
            z: [B, output_dim] — change embedding
        """
        if self.use_diff:
            diff = torch.abs(h_post - h_pre)
            fused = torch.cat([h_pre, h_post, diff], dim=1)   # [B, 3*input_dim]
        else:
            fused = torch.cat([h_pre, h_post], dim=1)         # [B, 2*input_dim]

        return self.mlp(fused)                                 # [B, output_dim]
