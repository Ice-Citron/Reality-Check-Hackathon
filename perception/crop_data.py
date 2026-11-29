"""Cache native-resolution RGB crops around frozen, policy-only predictions."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from .coarse import CoarseEstimator
from .dataset import SideDataset, targets
from .geometry import SIDES
from .side_crop import (SIZE, crop_inputs, nominal_projections, project,
                        projection)


def prepare(root, split, output, weights):
    dataset = SideDataset(root, split)
    output.mkdir(parents=True, exist_ok=True)
    model = CoarseEstimator(weights)
    cell = (Path(os.environ['RC_PACK']) / 'engine/rc_engine/assets/cell'
            / 'cell.json')
    matrices = nominal_projections(json.loads(cell.read_text())['cameras'])
    with (weights / 'stage-a.safetensors').open('rb') as handle:
        digest = hashlib.file_digest(handle, 'sha256').hexdigest()
    config = dict(projections=matrices.tolist(), coarse_sha256=digest,
                  root=str(root.resolve()), split=split)
    if (output / 'cache.json').exists():
        if json.loads((output / 'cache.json').read_text()) != config:
            raise ValueError('Cache source or prior changed')
        return
    n = len(dataset)
    crops = np.lib.format.open_memmap(output / 'rgb.npy', 'w+', np.uint8,
                                      (n, 7, 2, SIZE, SIZE, 3))
    globals_ = np.empty((n, 2, 54, 96), np.uint8)
    rows = []
    batches = DataLoader(dataset, batch_size=12, num_workers=3)
    cv2.setNumThreads(1)
    with torch.inference_mode():
        for rgb, joints, _, indices in batches:
            with torch.autocast('cuda', torch.bfloat16):
                out = model.model(rgb.cuda(), joints.cuda())
            out = {k: v.cpu().numpy() for k, v in out.items()}
            for j, idx in enumerate(indices.tolist()):
                pred = model.decode({k: v[j] for k, v in out.items()})
                images = rgb[j].permute(0, 2, 3, 1).numpy()
                chips, prior, origin, global_pair = crop_inputs(
                    images, pred, matrices)
                crops[idx], globals_[idx] = chips, global_pair
                row = dataset.rows[idx]
                cams = {cam['name']: cam for cam in row['cameras']}
                actual = np.stack([projection(cams[s]['pos'], cams[s]['rot'],
                                              cams[s]['intrinsics'])
                                   for s in SIDES])
                label = targets(row)
                points = np.repeat(label['centre'][:, None], 3, axis=1)
                points[:3, 1:] = label['points']
                uv = project(points, actual).transpose(0, 2, 1, 3)
                in_image = ((uv >= 0) & (uv < [640, 360])).all(-1)
                uv -= origin[:, :, None]
                visible = in_image & ((uv >= 0) & (uv < SIZE)).all(-1)
                visible[3:, :, 1:] = False
                visible &= label['presence'][:, None, None].astype(bool)
                shift = (project(prior[:, :3], actual) -
                         project(prior[:, :3], matrices))
                rows.append(dict(seed=row['seed'], prior=prior,
                                 centre=label['centre'], axis=label['axis'],
                                 hex=label['hex'], present=label['presence'],
                                 uv=uv.astype('f'), visible=visible,
                                 shift=shift.astype('f')))
    crops.flush()
    np.save(output / 'global.npy', globals_)
    np.savez(output / 'labels.npz', **{k: np.stack([row[k] for row in rows])
                                       for k in rows[0]})
    (output / 'cache.json').write_text(json.dumps(config, indent=2))
    print(f'{split}: {n} scenes, {int(sum(r["present"].sum() for r in rows))}'
          ' positive pairs', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--splits', nargs='+', default=['train', 'val', 'test'])
    args = parser.parse_args()
    for split in args.splits:
        prepare(args.root, split, args.output / split, args.weights)
