"""Fit the wrist estimator and select the checkpoint on validation seeds."""

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import pyarrow.parquet as pq
from safetensors.torch import save_file
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from . import SEED_RANGES
from .dataset import jitter
from .fine import TARGETS, WristNet
from .geometry import axis_and_hex
from .train import loader, masked_mean


class WristDataset(Dataset):
    def __init__(self, root, split, augment=False):
        folder = Path(root) / split
        self.images = folder / "images"
        columns = ("seed", "target", "start", "room", "tier", "radius_m",
                   "height_m", "pos", "rot", "camera_pos", "camera_rot",
                   "ee_pos", "ee_quat", "intrinsics", "image", "witnesses")
        self.rows = []
        for shard in sorted(folder.glob("*.parquet")):
            table = pq.read_table(shard, columns=list(columns))
            self.rows.extend(table.to_pylist())
        self.augment = augment
        keys = {(r["seed"], r["target"]) for r in self.rows}
        first, stop = SEED_RANGES[split]
        if (not keys or len(keys) != len(self.rows) or
                any(not first <= s < stop for s, _ in keys)):
            raise ValueError(f"Empty, duplicated or out-of-range {split} data")
        self.labels = []
        for r in self.rows:
            k = np.array(r["intrinsics"])
            cam = np.array(r["camera_rot"]).reshape(3, 3)
            centre = (np.array(r["pos"]) - r["camera_pos"]) @ cam
            body = cam.T @ np.array(r["rot"]).reshape(3, 3)
            axis, phase = axis_and_hex(body)
            points = np.broadcast_to(centre, (2, 3))
            if r["target"].startswith("bolt"):
                axis = body[:, 0]
                points = (np.array(r["witnesses"]).reshape(2, 3)
                          - r["camera_pos"]) @ cam
            uv = centre[:2] / centre[2] * k[:2] + k[2:]
            label = dict(centre=centre, axis=axis, hex=phase, intrinsics=k,
                         points=points, uv=uv)
            self.labels.append({k: np.array(v, np.float32)
                                for k, v in label.items()})

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = cv2.imread(str(self.images / row["image"]))
        if image is None:
            raise OSError(row["image"])
        if self.augment:
            image = jitter(image, None)
        rgb = image[:, :, ::-1].transpose(2, 0, 1).copy()
        return rgb, TARGETS.index(row["target"]), self.labels[index], index


def transfer(batch, device):
    image, target, truth, index = batch
    labels = {k: v.to(device, non_blocking=True) for k, v in truth.items()}
    return image.to(device, non_blocking=True), target.to(device), labels, index


def objective(model, out, truth, target):
    d = model.grid[None] - truth["uv"][:, None]
    ideal = (-d.square().sum(-1) / (2 * 9.**2)).softmax(-1)
    ce = -(ideal * out["logits"].log_softmax(-1)).sum(-1).mean()
    distance = F.smooth_l1_loss(out["centre"] / .02, truth["centre"] / .02,
                                beta=.15)
    dot = (out["axis"] * truth["axis"]).sum(-1).clamp(-1, 1)
    bolts = target < 3
    align = (1 - torch.where(bolts, dot, dot.abs())).mean()
    delta = (out["points"] - truth["points"]) / .03
    ep = F.smooth_l1_loss(delta, torch.zeros_like(delta), reduction="none",
                          beta=.2).mean((-1, -2))
    hexes = ((target >= 3) & (target < 6)) | (target >= 11)
    hexloss = 1 - (out["hex"] * truth["hex"]).sum(-1)
    return (.5 * ce + distance + .5 * masked_mean(ep, bolts)
            + .6 * align + .25 * masked_mean(hexloss, hexes))


def errors(out, truth, target):
    centre = (out["centre"] - truth["centre"]).norm(dim=-1)
    end = (out["points"] - truth["points"]).norm(dim=-1).amax(1)
    return torch.where(target < 3, end, centre)


def fit(args):
    torch.manual_seed(2811)
    np.random.seed(2811)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    train = WristDataset(args.root, "train", True)
    val = WristDataset(args.root, "val")
    if set(r["seed"] for r in train.rows) & set(r["seed"] for r in val.rows):
        raise ValueError("Overlapping seeds")
    train_batches = loader(train, args.batch, True, args.workers)
    val_batches = loader(val, args.batch, False, args.workers)
    device = torch.device("cuda")
    model = WristNet(args.imagenet)
    model.to(device, memory_format=torch.channels_last)
    backbone, heads = [], []
    for name, param in model.named_parameters():
        group = backbone if name.startswith(("early.", "deep.")) else heads
        group.append(param)
    opt = torch.optim.AdamW([dict(params=backbone, lr=2e-4),
                             dict(params=heads, lr=8e-4)], weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, args.epochs, 3e-6)
    args.weights.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        model.train()
        total = torch.zeros((), device=device)
        for batch in train_batches:
            image, target, truth, _ = transfer(batch, device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16):
                out = model(image, target, truth["intrinsics"])
            loss = objective(model, out, truth, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            opt.step()
            total += loss.detach() * len(image)
        schedule.step()
        model.eval()
        err = []
        with torch.inference_mode():
            for batch in val_batches:
                image, target, truth, _ = transfer(batch, device)
                with torch.autocast("cuda", torch.bfloat16):
                    out = model(image, target, truth["intrinsics"])
                err.extend((1000 * errors(out, truth, target)).cpu().tolist())
        mean = float(np.mean(err))
        result = dict(epoch=epoch, train_loss=total.item() / len(train),
                      val_mean_mm=mean, val_p50_mm=float(np.median(err)),
                      val_p90_mm=float(np.percentile(err, 90)),
                      sec=time.perf_counter()-start,
                      peak_mib=torch.cuda.max_memory_allocated() / 2**20)
        print(json.dumps(result), flush=True)
        if mean < best:
            best = mean
            cfg = dict(version=1, targets=TARGETS, best_epoch=epoch,
                       validation=result, train_n=len(train), val_n=len(val),
                       intrinsics=train.rows[0]["intrinsics"],
                       imagenet=args.imagenet.name, batch=args.batch,
                       height_m=[.2, .3], radius_max_m=.1)
            state = {k: v.detach().cpu().contiguous()
                     for k, v in model.state_dict().items()}
            checkpoint = args.weights / "stage-b.safetensors"
            save_file(state, checkpoint)
            checkpoint.chmod(0o644)
            config = args.weights / "stage-b.json"
            config.write_text(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--imagenet", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    fit(parser.parse_args())
