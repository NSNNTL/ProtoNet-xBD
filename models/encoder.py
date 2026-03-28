"""
encoder.py
Siamese ResNet-34 encoder for bi-temporal building damage classification.

Both branches share identical weights (weight tying via a single model instance).
Supported backbones: resnet18, resnet34, resnet50, efficientnet_b4.
"""

import torch
import torch.nn as nn
import timm


BACKBONE_OUT_DIM = {
    "resnet18":        512,
    "resnet34":        512,
    "resnet50":       2048,
    "resnet101":      2048,
    "efficientnet_b4": 1792,
}


class SiameseEncoder(nn.Module):
    """
    Shared-weight Siamese encoder.

    Given a pre-disaster patch and a post-disaster patch, returns
    two 512-d (or backbone_dim-d) feature vectors h_pre and h_post.

    Args:
        backbone:        timm model name (default 'resnet34')
        pretrained:      load ImageNet weights (default True)
        output_dim:      project to this dim via global avg pool (None = keep backbone dim)
    """

    def __init__(
        self,
        backbone:    str  = "resnet34",
        pretrained:  bool = True,
        output_dim:  int  = 512,
    ):
        super().__init__()
        self.backbone_name = backbone
        self.feature_dim   = BACKBONE_OUT_DIM.get(backbone, 512)

        # Single backbone instance — weight sharing is automatic
        self.backbone = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=0,          # remove classifier head
            global_pool="avg",      # global average pooling
        )

        # Optional projection to uniform output_dim
        if output_dim and output_dim != self.feature_dim:
            self.projector = nn.Sequential(
                nn.Linear(self.feature_dim, output_dim),
                nn.BatchNorm1d(output_dim),
                nn.ReLU(inplace=True),
            )
            self.out_dim = output_dim
        else:
            self.projector = nn.Identity()
            self.out_dim   = self.feature_dim

    def forward_one(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a single patch batch. x: [B, 3, H, W] → [B, out_dim]"""
        feat = self.backbone(x)
        return self.projector(feat)

    def forward(
        self,
        x_pre:  torch.Tensor,
        x_post: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x_pre:  [B, 3, H, W] pre-disaster patches
            x_post: [B, 3, H, W] post-disaster patches
        Returns:
            h_pre:  [B, out_dim]
            h_post: [B, out_dim]
        """
        h_pre  = self.forward_one(x_pre)
        h_post = self.forward_one(x_post)
        return h_pre, h_post

    def get_backbone_params(self):
        return self.backbone.parameters()

    def get_head_params(self):
        return self.projector.parameters()
