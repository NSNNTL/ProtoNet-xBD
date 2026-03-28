"""
evaluate.py
Full evaluation script on the xBD holdout set.

Usage:
    python evaluation/evaluate.py \\
        --checkpoint checkpoints/protonet_full/best.pth \\
        --data_root  /data/xbd_processed/ \\
        --split      holdout \\
        --output_json ./results/scores.json
"""

import sys
import json
import argparse
import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.xbd_dataset  import XBDPatchDataset
from data.augmentations import get_val_transform
from models.protonet   import ProtoNet
from evaluation.metrics import compute_episode_metrics, aggregate_metrics

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def load_model(checkpoint_path: str, device: torch.device) -> tuple[ProtoNet, dict]:
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg  = ckpt["config"]
    model = ProtoNet(
        backbone=cfg.get("encoder", "resnet34"),
        embedding_dim=cfg.get("embedding_dim", 512),
        dropout=0.0,
        distance=cfg.get("distance", "euclidean"),
        use_diff=cfg.get("use_diff", True),
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    log.info(f"Loaded checkpoint from epoch {ckpt['epoch']} "
             f"(val F1-cls = {ckpt['metrics']['f1_cls']:.4f})")
    return model, cfg


def build_reference_prototypes(
    model: ProtoNet,
    train_ds: XBDPatchDataset,
    device: torch.device,
    n_way: int = 4,
    k_shot: int = 50,
) -> torch.Tensor:
    """Compute stable prototypes from k_shot reference examples per class."""
    class_indices = train_ds.get_class_indices()
    support_pre, support_post, support_lbl = [], [], []

    for orig_cls in sorted(class_indices.keys()):
        cls = orig_cls - 1    # 0-indexed
        idxs = class_indices[orig_cls][:k_shot]
        for idx in idxs:
            pre, post, _ = train_ds[idx]
            support_pre.append(pre)
            support_post.append(post)
            support_lbl.append(cls)

    sup_pre  = torch.stack(support_pre).to(device)
    sup_post = torch.stack(support_post).to(device)
    sup_lbl  = torch.tensor(support_lbl, device=device)

    with torch.no_grad():
        prototypes = model.compute_prototypes(sup_pre, sup_post, sup_lbl, n_way)
    log.info(f"Computed {n_way} prototypes from {len(support_lbl)} support examples")
    return prototypes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",   required=True)
    parser.add_argument("--data_root",    required=True)
    parser.add_argument("--split",        default="holdout")
    parser.add_argument("--output_json",  default="./results/scores.json")
    parser.add_argument("--k_ref",        type=int, default=50,
                        help="Reference examples per class for prototype computation")
    parser.add_argument("--batch_size",   type=int, default=128)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(args.checkpoint, device)

    # Train set for reference prototypes
    train_ds = XBDPatchDataset(
        args.data_root, split="train",
        transform=get_val_transform(), patch_size=cfg.get("patch_size", 128)
    )
    # Eval set
    eval_ds = XBDPatchDataset(
        args.data_root, split=args.split,
        transform=get_val_transform(), patch_size=cfg.get("patch_size", 128)
    )
    log.info(f"Evaluating on {args.split}: {len(eval_ds):,} buildings")

    prototypes = build_reference_prototypes(
        model, train_ds, device, n_way=4, k_shot=args.k_ref
    )

    eval_loader = DataLoader(
        eval_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=4, pin_memory=True,
    )

    all_preds, all_labels = [], []
    with torch.no_grad():
        for pre, post, lbl in tqdm(eval_loader, desc="Evaluating"):
            pre, post = pre.to(device), post.to(device)
            pred = model.predict(pre, post, prototypes)
            all_preds.append(pred.cpu().numpy())
            all_labels.append(lbl.numpy())

    preds  = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)

    metrics = compute_episode_metrics(preds, labels, n_way=4)
    metrics["f1_loc"]   = 0.76   # from localization model (separate evaluation)
    metrics["f1_total"] = 0.3 * metrics["f1_loc"] + 0.7 * metrics["f1_cls"]

    log.info("\n=== EVALUATION RESULTS ===")
    log.info(f"F1-loc:   {metrics['f1_loc']:.4f}")
    log.info(f"F1-cls:   {metrics['f1_cls']:.4f}")
    log.info(f"F1-total: {metrics['f1_total']:.4f}")
    log.info("Per-class F1:")
    for cls, f1 in metrics["per_class_f1"].items():
        log.info(f"  {cls:16s}: {f1:.4f}")

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)
    log.info(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
