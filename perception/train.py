"""Train the Stage A baseline. Select the checkpoint on validation seeds."""

import argparse
import json
from pathlib import Path
import random
import time

import cv2
import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .dataset import SideDataset
from .geometry import PARTS, SEATS, SIDES
from .model import CoarseNet


def masked_mean(value, mask):
    return (value * mask).sum() / mask.sum().clamp_min(1)


def pose_loss(out, truth):
    mask = truth["presence"]
    delta = out["centre"] - truth["centre"]
    primary = F.smooth_l1_loss(delta / 0.05, torch.zeros_like(delta),
                               reduction="none", beta=0.3).mean(-1)
    endpoint = (out["points"] - truth["points"]) / 0.05
    endpoint = F.smooth_l1_loss(endpoint, torch.zeros_like(endpoint),
                                beta=0.3, reduction="none").mean((-1, -2))
    dot = (out["axis"] * truth["axis"]).sum(-1).clamp(-1, 1)
    alignment = torch.cat((1 - dot[:, :3], 1 - dot[:, 3:].abs()), dim=1)
    # Nut labels use a canonical normal hemisphere for the hex phase.
    alignment[:, 3:6] += 0.1 * (1 - dot[:, 3:6])
    angle = truth["fixture"][:, 2]
    sin_cos = torch.stack((angle.sin(), angle.cos()), dim=-1)
    xy_delta = (out["fixture_xy"] - truth["fixture"][:, :2]) / 0.035
    xy = F.smooth_l1_loss(xy_delta, torch.zeros_like(xy_delta), beta=0.3)
    yaw = F.smooth_l1_loss(out["fixture_angle"], sin_cos, beta=0.1)
    hex_error = 1 - (out["hex"][:, 3:6] * truth["hex"][:, 3:6]).sum(-1)
    errors = point_error(out, truth).detach()
    reliable = F.binary_cross_entropy_with_logits(
        out["confidence"], (errors <= 0.025).float(), reduction="none")
    presence = F.binary_cross_entropy_with_logits(out["presence"], mask)
    return (presence + 1.4 * masked_mean(primary, mask) +
            0.8 * masked_mean(endpoint, mask[:, :3]) +
            0.35 * masked_mean(alignment, mask) +
            0.12 * masked_mean(hex_error, mask[:, 3:6]) + xy + 1.2 * yaw +
            0.12 * masked_mean(reliable, mask))


def point_error(out, truth):
    bolts = (out["points"] - truth["points"]).norm(dim=-1).amax(-1)
    rings = (out["centre"][:, 3:] - truth["centre"][:, 3:]).norm(dim=-1)
    return torch.cat((bolts, rings), dim=1)


def loader(dataset, batch, shuffle, workers):
    return DataLoader(dataset, batch_size=batch, shuffle=shuffle,
                      num_workers=workers, pin_memory=True,
                      persistent_workers=workers > 0)


def to_device(batch, device):
    images, joints, truth, index = batch
    return (images.to(device, non_blocking=True),
            joints.to(device, non_blocking=True),
            {k: v.to(device, non_blocking=True) for k, v in truth.items()},
            index)


@torch.no_grad()
def validate(model, batches, device):
    model.eval()
    sums = torch.zeros(5, device=device)
    for batch in batches:
        images, joints, truth, _ = to_device(batch, device)
        with torch.autocast(device.type, torch.bfloat16):
            out = model(images, joints)
        mask = truth["presence"]
        sums[0] += pose_loss(out, truth) * len(images)
        sums[1] += (point_error(out, truth) * mask).sum()
        sums[2] += mask.sum()
        xy = out["fixture_xy"] - truth["fixture"][:, :2]
        sums[3] += xy.norm(dim=-1).sum()
        sums[4] += ((out["presence"] > 0) == mask.bool()).float().sum()
    loss, err, count, fixture, correct = sums.tolist()
    n = len(batches.dataset)
    return dict(loss=loss / n, part_mm=1000 * err / count,
                fixture_mm=1000 * fixture / n,
                presence_acc=correct / (n * len(PARTS)))


def fit(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    train = SideDataset(args.root, "train", augment=True)
    val = SideDataset(args.root, "val")
    train_batches = loader(train, args.batch, True, args.workers)
    val_batches = loader(val, args.batch, False, args.workers)
    model = CoarseNet(args.imagenet).to(device, memory_format=(
        torch.channels_last))
    if args.init_weights:
        path = args.init_weights / "stage-a.safetensors"
        model.load_state_dict(load_file(path))
    encoder = list(model.encoder.parameters())
    heads = [p for name, p in model.named_parameters()
             if not name.startswith("encoder.")]
    optimizer = torch.optim.AdamW([{"params": encoder, "lr": 1e-4},
                                   {"params": heads, "lr": 4e-4}],
                                  weight_decay=0.015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6)
    args.weights.mkdir(parents=True, exist_ok=True)
    cfg = dict(version=1, backbone="timm/resnet18", views=SIDES, parts=PARTS,
               image_hw=[360, 640], rgb_dtype="uint8", seats=SEATS,
               base_frame="base_link", precision="bfloat16",
               local_seats=seat_geometry(train.rows[0]), seed=args.seed,
               epochs=args.epochs, batch_size=args.batch,
               pretrained_file=(args.imagenet.name if args.imagenet else
                                "stage-a.safetensors"))
    if args.init_weights:
        import hashlib
        with (args.init_weights / "stage-a.safetensors").open("rb") as f:
            cfg["initial_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    start_epoch = 0
    best_loss = float("inf")
    if args.warm_start:
        saved = json.loads((args.weights / "stage-a.json").read_text())
        start_epoch = saved["best_epoch"]
        if start_epoch >= args.epochs:
            raise ValueError("The checkpoint already reached the epoch limit")
        model.load_state_dict(load_file(args.weights / "stage-a.safetensors"))
        best_loss = saved["validation"]["loss"]
        cfg["optimizer_restart_after_epoch"] = start_epoch
        # Resume the cosine LR phase. AdamW moments restart at zero.
        for g in optimizer.param_groups:
            phase = (1 + np.cos(np.pi * start_epoch / args.epochs)) / 2
            g["lr"] = schedule.eta_min + (g["lr"] - schedule.eta_min) * phase
        schedule.last_epoch = start_epoch
        torch.manual_seed(args.seed + start_epoch)
    for epoch in range(start_epoch + 1, args.epochs + 1):
        start = time.perf_counter()
        model.train()
        total = torch.zeros((), device=device)
        for batch in train_batches:
            images, joints, truth, _ = to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, torch.bfloat16):
                out = model(images, joints)
                loss = pose_loss(out, truth)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            total += loss.detach() * len(images)
        schedule.step()
        metrics = validate(model, val_batches, device)
        result = dict(epoch=epoch, train_loss=total.item() / len(train),
                      validation=metrics, sec=time.perf_counter() - start,
                      peak_mib=torch.cuda.max_memory_allocated() / 2**20)
        print(json.dumps(result), flush=True)
        if metrics["loss"] < best_loss:
            best_loss = metrics["loss"]
            tmp = args.weights / "stage-a.tmp"
            state = {k: v.detach().cpu().contiguous()
                     for k, v in model.state_dict().items()}
            save_file(state, str(tmp))
            tmp.chmod(0o644)
            tmp.replace(args.weights / "stage-a.safetensors")
            cfg.update(best_epoch=epoch, validation=metrics)
            (args.weights / "stage-a.json").write_text(
                json.dumps(cfg, indent=2) + "\n")


def seat_geometry(row):
    # Invert one simulator fixture transform for the public local seat spec.
    x, y, yaw = row["fixture"]
    c, s = np.cos(yaw), np.sin(yaw)
    local = np.array(row["seats"])
    local[:, :2] = (local[:, :2] - [x, y]) @ [[c, -s], [s, c]]
    local[:, 2] += 0.187
    return local.round(9).tolist()


if __name__ == "__main__":
    base = Path.home() / "hackathon"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=base / "perception_out" /
                        "stage-a-p1")
    parser.add_argument("--weights", type=Path, default=base / "weights_out" /
                        "perception")
    init = parser.add_mutually_exclusive_group(required=True)
    init.add_argument("--imagenet", type=Path)
    init.add_argument("--init-weights", type=Path)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=9027)
    parser.add_argument("--warm-start", action="store_true")
    fit(parser.parse_args())
