"""Fit a crop corrector on coarse predictions and select on validation."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from safetensors.torch import save_file
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .side_crop import BOLT_OFFSETS, SIZE, CropNet


class Crops(Dataset):
    def __init__(self, folder):
        self.rgb = np.load(folder / 'rgb.npy', mmap_mode='r')
        self.context = np.load(folder / 'global.npy', mmap_mode='r')
        with np.load(folder / 'labels.npz') as data:
            self.labels = {k: data[k] for k in data.files if k != 'seed'}
            self.seeds = set(map(int, data['seed']))

    def __len__(self):
        return 7 * len(self.rgb)

    def __getitem__(self, index):
        scene, kind = divmod(index, 7)
        return (self.rgb[scene, kind].copy(), self.context[scene].copy(), kind,
                {k: v[scene, kind] for k, v in self.labels.items()})


def projection_uv(p, matrices):
    optical = torch.einsum('vij,bj->bvi', matrices[:, :, :3], p)
    optical += matrices[:, :, 3]
    return optical[:, :, :2] / optical[:, :, 2:]


def augment(chips, prior, truth, matrices):
    b = len(chips)
    noise = torch.randn_like(prior[:, :3]).clamp(-2, 2) * .014
    noise[:, 2] *= .55
    uv = projection_uv(prior[:, :3] + noise, matrices)
    duv = (uv - projection_uv(prior[:, :3], matrices)).round()
    prior[:, :3] += noise
    pixels = torch.arange(SIZE, device=chips.device)
    y = (pixels + duv[..., 1, None]).long()
    x = (pixels + duv[..., 0, None]).long()
    valid = ((y >= 0) & (y < SIZE))[..., None] & (
        (x >= 0) & (x < SIZE))[:, :, None]
    scene = torch.arange(b, device=chips.device)[:, None, None, None]
    view = torch.arange(2, device=chips.device)[None, :, None, None]
    rgb = chips[scene, view, y.clamp(0, SIZE-1)[..., None],
                x.clamp(0, SIZE-1)[:, :, None]].float()
    gain = torch.rand(b, 2, 1, 1, 3, device=chips.device) * .25 + .88
    shift = torch.randn(b, 2, 1, 1, 1, device=chips.device) * 5
    chips = ((rgb * gain + shift) * valid[..., None]).clamp(0, 255).byte()
    truth['uv'] -= duv[:, :, None]
    truth['visible'] &= ((truth['uv'] >= 0) & (truth['uv'] < SIZE)).all(-1)
    return chips


def errors(out, truth, kinds, offsets):
    centre = out['centre'] - truth['centre']
    axis = out['axis'] - truth['axis']
    endpoints = centre[:, None] + axis[:, None] * offsets[kinds, :, None]
    return endpoints.norm(dim=-1).amax(-1)


def objective(out, t, kinds, xy, offsets):
    present = t['present'].bool()
    dot = (out['axis'] * t['axis']).sum(-1)
    count = present.sum().clamp_min(1)
    xyz = F.smooth_l1_loss(out['centre'] / .03, t['centre'] / .03,
                           beta=.17, reduction='none').mean(-1)
    mm = errors(out, t, kinds, offsets)
    angular = torch.where(kinds < 3, 1-dot, 1-dot.abs() + .12*(1-dot))
    nut = present & (kinds >= 3) & (kinds < 6)
    phase_error = 1 - (out['hex'] * t['hex']).sum(-1)
    phase = phase_error[nut].sum() / nut.sum().clamp_min(1)
    d2 = (t['uv'][..., None, :] - xy).square().sum(-1)
    heat = (-d2 / 18).softmax(-1)
    ce = -(heat * out['maps'].log_softmax(-1)).sum(-1)
    valid = t['visible']
    map_loss = (ce * valid).sum() / valid.sum().clamp_min(1)
    reliability = F.binary_cross_entropy_with_logits(
        out['confidence'], (mm <= .010).float(), reduction='none')
    classification = F.binary_cross_entropy_with_logits(
        out['logits'], t['present'])
    calibration = F.smooth_l1_loss(out['shift'], t['shift'] / 32, beta=.12)
    pose_loss = 1.8 * xyz + .35 * mm / .03 + .75 * angular + .09 * reliability
    return ((pose_loss * present).sum() / count + .16 * phase
            + .40 * map_loss + .45 * calibration + .40 * classification)


def run_epoch(model, batches, matrices, offsets, optimizer=None):
    model.train(optimizer is not None)
    outputs, losses = [], []
    for chips, context, kinds, truth in batches:
        chips, context, kinds = (x.cuda(non_blocking=True)
                                 for x in (chips, context, kinds))
        t = {k: v.cuda(non_blocking=True) for k, v in truth.items()}
        prior = t['prior'].clone()
        if optimizer:
            chips = augment(chips, prior, t, matrices)
        with torch.set_grad_enabled(optimizer is not None):
            with torch.autocast('cuda', torch.bfloat16):
                out = model(chips, prior, context, kinds)
            if optimizer:
                loss = objective(out, t, kinds, model.xy, offsets)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
                optimizer.step()
                losses.append(loss.detach())
            else:
                mm = 1000 * errors(out, t, kinds, offsets)
                outputs.append(torch.stack((mm, t['present'], prior[:, 8],
                                            out['logits']), dim=1).cpu())
    if optimizer:
        return float(torch.stack(losses).mean())
    values = torch.cat(outputs).numpy()
    mm, positive, coarse, logits = values.T
    pos = positive.astype(bool)
    median, p90 = np.percentile(mm[pos], [50, 90])
    p = np.clip(coarse, 1e-6, 1-1e-6)
    base = np.log(p / (1-p))
    choices = []
    for mix in (0., .25, .5, .75, 1.):
        guess = (mix * logits + (1-mix) * base) >= 0
        tp = (guess & pos).sum()
        fp = (guess & ~pos).sum()
        if tp >= ((base >= 0) & pos).sum():
            choices.append((2 * tp / (pos.sum() + tp + fp), -mix))
    return float(median), float(p90), float(-max(choices)[1])


def main(args):
    torch.set_num_threads(1)
    torch.manual_seed(928)
    rng = np.random.default_rng(928)
    torch.set_float32_matmul_precision('high')
    config = json.loads((args.cache / 'train/cache.json').read_text())
    val_config = json.loads((args.cache / 'val/cache.json').read_text())
    if config['coarse_sha256'] != val_config['coarse_sha256']:
        raise ValueError('Train and validation use different coarse models')
    matrices = torch.tensor(config['projections'], device='cuda',
                            dtype=torch.float32)
    train, val = (Crops(args.cache / split) for split in ('train', 'val'))
    if train.seeds & val.seeds:
        raise ValueError('Seed leakage')
    opts = dict(batch_size=args.batch, num_workers=3, pin_memory=True)
    validation = DataLoader(val, **opts, persistent_workers=True)
    mask = train.labels['present'].ravel().astype(bool)
    positive, negative = np.flatnonzero(mask), np.flatnonzero(~mask)
    # The mutable sampler runs in the parent process before worker dispatch.
    sampler = []
    batches = DataLoader(train, sampler=sampler, persistent_workers=True,
                         **opts)
    model = CropNet(args.imagenet).cuda().to(memory_format=torch.channels_last)
    offsets = torch.tensor([*BOLT_OFFSETS, *((0., 0.),)*4], device='cuda')
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.epochs, eta_min=3e-5)
    args.weights.mkdir(parents=True, exist_ok=True)
    best = np.inf
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        selection = np.r_[positive, rng.choice(negative, len(positive),
                                               replace=False)]
        rng.shuffle(selection)
        sampler[:] = selection.tolist()
        loss = run_epoch(model, batches, matrices, offsets, optimizer)
        median, p90, mix = run_epoch(model, validation, matrices, offsets)
        score = median + .5 * p90
        if score < best:
            best = score
            save_file({k: v.cpu().contiguous()
                       for k, v in model.state_dict().items()},
                      args.weights / 'side-crop.safetensors')
            cfg = dict(projections=config['projections'],
                       coarse_sha256=config['coarse_sha256'], epoch=epoch,
                       presence_mix=mix, validation_mm=[median, p90],
                       precision_threshold_mm=10, crop_pixels=SIZE)
            (args.weights / 'side-crop.json').write_text(json.dumps(
                cfg, indent=2))
        schedule.step()
        print(json.dumps(dict(epoch=epoch, loss=loss, median=median, p90=p90,
                              mix=mix, seconds=time.perf_counter()-start)),
              flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--imagenet', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=28)
    parser.add_argument('--batch', type=int, default=96)
    main(parser.parse_args())
