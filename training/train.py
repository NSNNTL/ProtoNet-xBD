"""
train.py
Main training script for ProtoNet on xBD.

Usage:
    python training/train.py --config configs/train_5shot.yaml \\
        --data_root /data/xbd_processed/ \\
        --output_dir ./checkpoints/protonet_5shot/

All hyperparameters are set via the YAML config file.
CLI flags override config values when provided.
"""

import os
import sys
import yaml
import argparse
import logging
from pathlib import Path
from datetime import datetime

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.xbd_dataset    import XBDPatchDataset
from data.episode_sampler import BalancedEpisodeSampler, EpisodeCollator
from data.augmentations   import get_train_transform, get_val_transform
from models.protonet      import ProtoNet
from training.losses      import PrototypicalLoss
from evaluation.metrics   import compute_episode_metrics


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def build_dataloaders(cfg: dict):
    train_ds = XBDPatchDataset(
        data_root=cfg["data_root"],
        split="train",
        patch_size=cfg.get("patch_size", 128),
        transform=get_train_transform(cfg.get("patch_size", 128)),
    )
    val_ds = XBDPatchDataset(
        data_root=cfg["data_root"],
        split="test",
        patch_size=cfg.get("patch_size", 128),
        transform=get_val_transform(cfg.get("patch_size", 128)),
    )

    log.info(f"Train set: {len(train_ds):,} buildings")
    log.info(f"Val set:   {len(val_ds):,} buildings")
    for cls, count in train_ds.get_class_counts().items():
        log.info(f"  Class {cls}: {count:,}")

    class_indices = train_ds.get_class_indices()
    # Remap original labels (1-4) to 0-indexed
    class_indices_0 = {k-1: v for k, v in class_indices.items() if k > 0}

    n_way  = cfg.get("n_way",  4)
    k_shot = cfg.get("k_shot", 5)
    n_query= cfg.get("n_query", 15)
    n_ep   = cfg.get("episodes_per_epoch", 64)

    sampler = BalancedEpisodeSampler(
        class_indices=class_indices_0,
        n_way=n_way, k_shot=k_shot,
        n_query=n_query, n_episodes=n_ep,
    )
    collator = EpisodeCollator(n_way=n_way, k_shot=k_shot, n_query=n_query)

    train_loader = DataLoader(
        train_ds,
        batch_sampler=sampler,
        collate_fn=collator,
        num_workers=cfg.get("num_workers", 4),
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=64, shuffle=False,
        num_workers=cfg.get("num_workers", 4), pin_memory=True,
    )
    return train_loader, val_loader, n_way


def build_model(cfg: dict) -> ProtoNet:
    return ProtoNet(
        backbone=cfg.get("encoder", "resnet34"),
        pretrained=cfg.get("pretrained", True),
        embedding_dim=cfg.get("embedding_dim", 512),
        dropout=cfg.get("dropout", 0.3),
        distance=cfg.get("distance", "euclidean"),
        use_diff=cfg.get("use_diff", True),
    )


def build_optimizer(model: ProtoNet, cfg: dict):
    lr = cfg.get("lr", 1e-3)
    wd = cfg.get("weight_decay", 1e-4)
    factor = cfg.get("backbone_lr_factor", 0.1)
    param_groups = model.get_param_groups(lr=lr, backbone_lr_factor=factor)
    return optim.Adam(param_groups, weight_decay=wd)


def train_epoch(model, loader, optimizer, criterion, device, n_way):
    model.train()
    total_loss, total_acc, n = 0.0, 0.0, 0
    for batch in loader:
        sup_pre, sup_post, sup_lbl, q_pre, q_post, q_lbl = [b.to(device) for b in batch]
        logits, _ = model(sup_pre, sup_post, sup_lbl, q_pre, q_post, n_way)
        loss, acc  = criterion(logits, q_lbl)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        total_loss += loss.item(); total_acc += acc.item(); n += 1
    return total_loss / n, total_acc / n


@torch.no_grad()
def val_epoch(model, loader, criterion, device, n_way, k_shot):
    model.eval()
    # Build reference prototypes from first k_shot samples per class
    all_pre, all_post, all_lbl = [], [], []
    for pre, post, lbl in loader:
        all_pre.append(pre); all_post.append(post); all_lbl.append(lbl)
        if len(all_pre) * pre.shape[0] > 2000:
            break
    all_pre  = torch.cat(all_pre).to(device)
    all_post = torch.cat(all_post).to(device)
    all_lbl  = torch.cat(all_lbl).to(device)

    # Pick k_shot per class for prototypes
    support_pre, support_post, support_lbl = [], [], []
    for cls in range(n_way):
        mask = (all_lbl == cls)
        idxs = mask.nonzero(as_tuple=True)[0][:k_shot]
        support_pre.append(all_pre[idxs])
        support_post.append(all_post[idxs])
        support_lbl.append(torch.full((len(idxs),), cls, device=device))
    support_pre  = torch.cat(support_pre)
    support_post = torch.cat(support_post)
    support_lbl  = torch.cat(support_lbl)

    prototypes = model.compute_prototypes(support_pre, support_post, support_lbl, n_way)

    preds_all, labels_all = [], []
    for pre, post, lbl in DataLoader(
        list(zip(all_pre, all_post, all_lbl)), batch_size=64
    ):
        p = model.predict(pre, post, prototypes)
        preds_all.append(p.cpu()); labels_all.append(lbl.cpu())
    preds  = torch.cat(preds_all)
    labels = torch.cat(labels_all)
    return compute_episode_metrics(preds.numpy(), labels.numpy(), n_way)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",     required=True)
    parser.add_argument("--data_root",  default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--epochs",     type=int, default=None)
    parser.add_argument("--k_shot",     type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.data_root:  cfg["data_root"]  = args.data_root
    if args.output_dir: cfg["output_dir"] = args.output_dir
    if args.epochs:     cfg["epochs"]     = args.epochs
    if args.k_shot:     cfg["k_shot"]     = args.k_shot

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    writer = SummaryWriter(log_dir=out_dir / "tensorboard")
    train_loader, val_loader, n_way = build_dataloaders(cfg)
    model = build_model(cfg).to(device)
    optimizer = build_optimizer(model, cfg)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.get("epochs", 200)
    )
    criterion = PrototypicalLoss()

    best_f1 = 0.0
    for epoch in range(1, cfg.get("epochs", 200) + 1):
        tr_loss, tr_acc = train_epoch(model, train_loader, optimizer, criterion, device, n_way)
        metrics = val_epoch(model, val_loader, criterion, device, n_way, cfg.get("k_shot", 5))
        scheduler.step()

        log.info(
            f"Epoch {epoch:3d} | loss {tr_loss:.4f} | acc {tr_acc:.4f} | "
            f"F1-cls {metrics['f1_cls']:.4f} | F1-total {metrics['f1_total']:.4f}"
        )
        writer.add_scalars("loss",    {"train": tr_loss}, epoch)
        writer.add_scalars("f1_cls",  {"val": metrics["f1_cls"]},   epoch)
        writer.add_scalars("f1_total",{"val": metrics["f1_total"]}, epoch)

        if metrics["f1_cls"] > best_f1:
            best_f1 = metrics["f1_cls"]
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "metrics": metrics,
                "config": cfg,
            }, out_dir / "best.pth")
            log.info(f"  ✓ Saved best checkpoint (F1-cls={best_f1:.4f})")

    writer.close()
    log.info(f"Training complete. Best F1-cls: {best_f1:.4f}")


if __name__ == "__main__":
    main()
