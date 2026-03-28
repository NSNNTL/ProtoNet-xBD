"""
localization.py
Wrapper around a pretrained U-Net building localization model.

Produces binary building masks from pre-disaster satellite imagery,
which are then used to crop individual building patches for ProtoNet
damage classification.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)


class LocalizationModel(nn.Module):
    """
    Lightweight U-Net for binary building segmentation.
    Encoder: ResNet-34 (ImageNet pretrained).
    Decoder: 4× upsampling with skip connections.

    Input:  [B, 3, 1024, 1024] pre-disaster tiles
    Output: [B, 1, 1024, 1024] building probability map (sigmoid)
    """

    def __init__(self, encoder_name: str = "resnet34", pretrained: bool = True):
        super().__init__()
        import timm

        # Encoder
        self.encoder = timm.create_model(
            encoder_name, pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3, 4),
        )
        enc_channels = self.encoder.feature_info.channels()  # e.g. [64,64,128,256,512]

        # Decoder blocks (simple bilinear + conv)
        self.dec4 = self._dec_block(enc_channels[4] + enc_channels[3], 256)
        self.dec3 = self._dec_block(256 + enc_channels[2], 128)
        self.dec2 = self._dec_block(128 + enc_channels[1], 64)
        self.dec1 = self._dec_block(64  + enc_channels[0], 32)
        self.head = nn.Conv2d(32, 1, kernel_size=1)

    @staticmethod
    def _dec_block(in_ch: int, out_ch: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e0, e1, e2, e3, e4 = self.encoder(x)

        d = F.interpolate(e4, size=e3.shape[2:], mode="bilinear", align_corners=False)
        d = self.dec4(torch.cat([d, e3], dim=1))

        d = F.interpolate(d,  size=e2.shape[2:], mode="bilinear", align_corners=False)
        d = self.dec3(torch.cat([d, e2], dim=1))

        d = F.interpolate(d,  size=e1.shape[2:], mode="bilinear", align_corners=False)
        d = self.dec2(torch.cat([d, e1], dim=1))

        d = F.interpolate(d,  size=e0.shape[2:], mode="bilinear", align_corners=False)
        d = self.dec1(torch.cat([d, e0], dim=1))

        d = F.interpolate(d, size=x.shape[2:], mode="bilinear", align_corners=False)
        return torch.sigmoid(self.head(d))


class BuildingLocalizer:
    """
    High-level interface for running building localization on xBD tiles.

    Args:
        checkpoint:  path to pretrained localization model checkpoint
        device:      torch device
        threshold:   binary mask threshold (default 0.5)
        tile_size:   expected input tile size (default 1024)
    """

    def __init__(
        self,
        checkpoint:  str,
        device:      torch.device,
        threshold:   float = 0.5,
        tile_size:   int   = 1024,
    ):
        self.device    = device
        self.threshold = threshold
        self.tile_size = tile_size

        self.model = LocalizationModel()
        ckpt = torch.load(checkpoint, map_location=device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.to(device).eval()

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    @torch.no_grad()
    def predict_mask(self, image: np.ndarray) -> np.ndarray:
        """
        Args:
            image: [H, W, 3] uint8 RGB numpy array
        Returns:
            mask: [H, W] binary numpy array (1 = building)
        """
        from PIL import Image
        img_t = self.transform(Image.fromarray(image)).unsqueeze(0).to(self.device)
        prob  = self.model(img_t).squeeze().cpu().numpy()
        return (prob > self.threshold).astype(np.uint8)

    def extract_polygons(self, mask: np.ndarray) -> list:
        """
        Extract connected building polygons from a binary mask using OpenCV contours.

        Returns:
            list of dicts with keys: uid, centroid_x, centroid_y, coords, area_px
        """
        import cv2
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        polygons = []
        for i, cnt in enumerate(contours):
            if cv2.contourArea(cnt) < 16:   # skip tiny artifacts
                continue
            M  = cv2.moments(cnt)
            cx = int(M["m10"] / max(M["m00"], 1))
            cy = int(M["m01"] / max(M["m00"], 1))
            polygons.append({
                "uid":        f"building_{i:06d}",
                "centroid_x": cx,
                "centroid_y": cy,
                "coords":     [tuple(p[0]) for p in cnt],
                "area_px":    int(cv2.contourArea(cnt)),
            })
        return polygons
