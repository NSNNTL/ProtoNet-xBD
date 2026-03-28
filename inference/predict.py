"""
predict.py
Full inference pipeline: pre/post image pair → damage map.

Usage:
    python inference/predict.py \\
        --checkpoint checkpoints/protonet_full/best.pth \\
        --pre_image  /path/to/pre_disaster.png \\
        --post_image /path/to/post_disaster.png \\
        --reference_dir /data/xbd_processed/train/ \\
        --output_dir ./results/
"""

import sys
import json
import argparse
import logging
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.protonet import ProtoNet
from data.xbd_dataset import LABEL_COLORS, LABEL_NAMES, DAMAGE_LABELS

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

normalize = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def crop_patch(img: np.ndarray, cx: int, cy: int, size: int = 128) -> torch.Tensor:
    half = size // 2
    h, w = img.shape[:2]
    x1, y1 = max(0, cx - half), max(0, cy - half)
    x2, y2 = min(w, x1 + size), min(h, y1 + size)
    patch = img[y1:y2, x1:x2]
    patch = Image.fromarray(patch).resize((size, size))
    return normalize(patch)


def load_model(checkpoint_path: str, device: torch.device) -> tuple[ProtoNet, dict]:
    ckpt  = torch.load(checkpoint_path, map_location=device)
    cfg   = ckpt["config"]
    model = ProtoNet(
        backbone=cfg.get("encoder", "resnet34"),
        embedding_dim=cfg.get("embedding_dim", 512),
        dropout=0.0,
        distance=cfg.get("distance", "euclidean"),
        use_diff=cfg.get("use_diff", True),
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, cfg


def build_prototypes_from_dir(
    model: ProtoNet,
    reference_dir: str,
    device: torch.device,
    patch_size: int = 128,
    k_per_class: int = 50,
) -> torch.Tensor:
    """
    Build reference prototypes from a directory of labeled xBD tiles.
    Loads JSON annotations to sample k_per_class patches per damage class.
    """
    from data.xbd_dataset import XBDPatchDataset
    from data.augmentations import get_val_transform
    from torch.utils.data import DataLoader

    root = Path(reference_dir).parent
    split = Path(reference_dir).name

    ds = XBDPatchDataset(
        str(root), split=split,
        transform=get_val_transform(patch_size), patch_size=patch_size,
    )
    class_indices = ds.get_class_indices()

    support_pre, support_post, support_lbl = [], [], []
    for orig_cls, idxs in class_indices.items():
        cls = orig_cls - 1
        for idx in idxs[:k_per_class]:
            pre, post, _ = ds[idx]
            support_pre.append(pre); support_post.append(post)
            support_lbl.append(cls)

    sup_pre  = torch.stack(support_pre).to(device)
    sup_post = torch.stack(support_post).to(device)
    sup_lbl  = torch.tensor(support_lbl, device=device)

    with torch.no_grad():
        return model.compute_prototypes(sup_pre, sup_post, sup_lbl, 4)


def run_inference(
    model:       ProtoNet,
    pre_img:     np.ndarray,
    post_img:    np.ndarray,
    polygons:    list,
    prototypes:  torch.Tensor,
    device:      torch.device,
    patch_size:  int = 128,
    batch_size:  int = 64,
) -> list:
    """
    Run ProtoNet inference over all detected building polygons.

    Args:
        polygons: list of dict with keys 'uid', 'centroid_x', 'centroid_y', 'geometry'
    Returns:
        list of dict with keys 'uid', 'pred_label', 'pred_name', 'color'
    """
    results = []
    pre_patches, post_patches, uids = [], [], []

    for poly in polygons:
        cx, cy = int(poly["centroid_x"]), int(poly["centroid_y"])
        pre_patch  = crop_patch(pre_img,  cx, cy, patch_size)
        post_patch = crop_patch(post_img, cx, cy, patch_size)
        pre_patches.append(pre_patch)
        post_patches.append(post_patch)
        uids.append(poly.get("uid", ""))

    # Batch inference
    for i in range(0, len(pre_patches), batch_size):
        bp = torch.stack(pre_patches[i:i+batch_size]).to(device)
        bq = torch.stack(post_patches[i:i+batch_size]).to(device)
        with torch.no_grad():
            preds = model.predict(bp, bq, prototypes).cpu().numpy()
        for j, pred in enumerate(preds):
            label   = int(pred) + 1    # back to 1-indexed
            results.append({
                "uid":        uids[i + j],
                "pred_label": label,
                "pred_name":  LABEL_NAMES.get(label, "unknown"),
                "color":      LABEL_COLORS.get(label, (128, 128, 128)),
            })

    return results


def save_damage_map(
    post_img: np.ndarray,
    polygons: list,
    results:  list,
    output_path: str,
    alpha: float = 0.5,
):
    """Overlay predicted damage classes on the post-disaster image."""
    overlay = Image.fromarray(post_img).convert("RGBA")
    draw    = ImageDraw.Draw(overlay)

    uid_to_result = {r["uid"]: r for r in results}
    for poly in polygons:
        uid = poly.get("uid", "")
        if uid not in uid_to_result:
            continue
        color = uid_to_result[uid]["color"] + (int(255 * alpha),)
        coords = poly.get("coords", [])
        if len(coords) >= 3:
            draw.polygon(coords, fill=color, outline=(255, 255, 255, 200))

    out = Image.alpha_composite(
        Image.fromarray(post_img).convert("RGBA"), overlay
    ).convert("RGB")
    out.save(output_path)
    log.info(f"Saved damage map to {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",     required=True)
    parser.add_argument("--pre_image",      required=True)
    parser.add_argument("--post_image",     required=True)
    parser.add_argument("--reference_dir",  required=True)
    parser.add_argument("--output_dir",     default="./results")
    parser.add_argument("--patch_size",     type=int, default=128)
    parser.add_argument("--k_ref",          type=int, default=50)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(args.checkpoint, device)

    log.info("Building reference prototypes...")
    prototypes = build_prototypes_from_dir(
        model, args.reference_dir, device,
        patch_size=args.patch_size, k_per_class=args.k_ref
    )

    pre_img  = np.array(Image.open(args.pre_image).convert("RGB"))
    post_img = np.array(Image.open(args.post_image).convert("RGB"))
    log.info(f"Image size: {pre_img.shape}")

    # Note: in production, polygons come from the U-Net localization model
    # For demonstration, we generate a grid of sample points
    h, w = pre_img.shape[:2]
    stride = args.patch_size
    demo_polygons = [
        {"uid": f"{r}_{c}", "centroid_x": c, "centroid_y": r, "coords": []}
        for r in range(stride//2, h, stride)
        for c in range(stride//2, w, stride)
    ]

    log.info(f"Running inference on {len(demo_polygons)} building locations...")
    results = run_inference(
        model, pre_img, post_img, demo_polygons, prototypes, device, args.patch_size
    )

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    json_path = Path(args.output_dir) / "predictions.json"
    with open(json_path, "w") as f:
        json.dump([{k: v for k, v in r.items() if k != "color"} for r in results], f, indent=2)
    log.info(f"Saved {len(results)} predictions to {json_path}")

    class_summary = {}
    for r in results:
        n = r["pred_name"]
        class_summary[n] = class_summary.get(n, 0) + 1
    log.info("\nPrediction summary:")
    for name, count in sorted(class_summary.items()):
        log.info(f"  {name:16s}: {count:4d} buildings ({100*count/len(results):.1f}%)")


if __name__ == "__main__":
    main()
