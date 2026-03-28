"""
metrics.py
xView2 evaluation metrics for building damage assessment.

Implements the official scoring protocol:
  F1_loc   = binary F1 for building vs. background (pixel level)
  F1_cls   = harmonic mean of per-class F1 scores (4 damage levels)
  F1_total = 0.3 * F1_loc + 0.7 * F1_cls
"""

import numpy as np
from sklearn.metrics import f1_score, confusion_matrix


DAMAGE_CLASSES = [0, 1, 2, 3]          # 0-indexed: no-damage, minor, major, destroyed
DAMAGE_NAMES   = ["no-damage", "minor-damage", "major-damage", "destroyed"]


def compute_episode_metrics(
    preds:  np.ndarray,
    labels: np.ndarray,
    n_way:  int = 4,
) -> dict:
    """
    Compute per-class F1 and harmonic-mean F1_cls for a batch of predictions.

    Args:
        preds:  [N] predicted class indices (0-indexed)
        labels: [N] ground-truth class indices (0-indexed)
        n_way:  number of classes

    Returns:
        dict with keys: per_class_f1, f1_cls, f1_total (f1_loc=None for patch-level)
    """
    classes = list(range(n_way))
    per_class_f1 = f1_score(labels, preds, labels=classes, average=None, zero_division=0)

    # Harmonic mean of per-class F1 (xView2 formula)
    eps = 1e-6
    f1_cls = n_way / sum((f + eps) ** -1 for f in per_class_f1)

    return {
        "per_class_f1": {DAMAGE_NAMES[i]: float(per_class_f1[i]) for i in classes},
        "f1_cls":       float(f1_cls),
        "f1_loc":       None,        # requires pixel-level localization output
        "f1_total":     float(0.7 * f1_cls),  # f1_loc unknown at patch level
    }


def compute_full_metrics(
    pred_loc:    np.ndarray,   # [H, W] binary localization mask
    pred_damage: np.ndarray,   # [H, W] damage class map (1-4, 0=background)
    gt_loc:      np.ndarray,   # [H, W] ground truth localization
    gt_damage:   np.ndarray,   # [H, W] ground truth damage (1-4, 0=background)
) -> dict:
    """
    Full xView2 pixel-level evaluation for one image.

    Follows the official scoring script logic:
    - Localization F1 evaluated over all pixels
    - Damage F1 evaluated only where gt_loc == 1 (building pixels)
    """
    # Localization F1
    loc_pred_flat = (pred_loc > 0).astype(int).flatten()
    loc_gt_flat   = (gt_loc   > 0).astype(int).flatten()
    f1_loc = f1_score(loc_gt_flat, loc_pred_flat, average="binary", zero_division=0)

    # Damage F1 — only on ground truth building pixels
    building_mask = gt_loc.flatten() > 0
    if building_mask.sum() == 0:
        return {"f1_loc": f1_loc, "f1_cls": 0.0, "f1_total": 0.3 * f1_loc}

    dmg_pred = pred_damage.flatten()[building_mask]
    dmg_gt   = gt_damage.flatten()[building_mask]

    # Convert 1-4 labels to 0-3
    dmg_pred = np.clip(dmg_pred - 1, 0, 3)
    dmg_gt   = np.clip(dmg_gt   - 1, 0, 3)

    per_class_f1 = f1_score(dmg_gt, dmg_pred, labels=[0,1,2,3],
                             average=None, zero_division=0)
    eps   = 1e-6
    f1_cls = 4 / sum((f + eps) ** -1 for f in per_class_f1)
    f1_total = 0.3 * f1_loc + 0.7 * f1_cls

    return {
        "f1_loc":       float(f1_loc),
        "f1_cls":       float(f1_cls),
        "f1_total":     float(f1_total),
        "per_class_f1": {DAMAGE_NAMES[i]: float(per_class_f1[i]) for i in range(4)},
        "confusion_matrix": confusion_matrix(dmg_gt, dmg_pred, labels=[0,1,2,3]).tolist(),
    }


def aggregate_metrics(per_image_metrics: list) -> dict:
    """Average per-image metrics across the dataset."""
    keys = ["f1_loc", "f1_cls", "f1_total"]
    agg  = {k: np.mean([m[k] for m in per_image_metrics if m[k] is not None])
            for k in keys}
    class_keys = DAMAGE_NAMES
    agg["per_class_f1"] = {
        cls: np.mean([m["per_class_f1"][cls] for m in per_image_metrics
                      if "per_class_f1" in m])
        for cls in class_keys
    }
    return agg
