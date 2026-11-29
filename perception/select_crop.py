"""Choose a frozen crop network and stereo weight exclusively on validation."""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from torch.utils.data import DataLoader

from .side_crop import BOLT_OFFSETS, SideRefiner, stereo_correction
from .train_crop import Crops


@torch.inference_mode()
def errors(folder, coarse, cache):
    data = Crops(cache)
    refiner = SideRefiner(folder, coarse, 'cuda')
    deltas, residuals = [], []
    offsets = np.array([*BOLT_OFFSETS, *((0., 0.),)*4])
    for chips, context, kinds, truth in DataLoader(data, batch_size=96):
        prior = truth['prior']
        with torch.autocast('cuda', torch.bfloat16):
            out = refiner.model(chips.cuda(), prior.cuda(), context.cuda(),
                                kinds.cuda())
        out = {k: v.cpu().float().numpy() for k, v in out.items()
               if k != 'maps'}
        mask = truth['present'].numpy().astype(bool)
        delta = stereo_correction(out, prior.numpy(), refiner.matrices)
        err = (out['centre'] - truth['centre'].numpy())[:, None]
        axis = (out['axis'] - truth['axis'].numpy())[:, None]
        residuals.append((err + offsets[kinds.numpy(), :, None] * axis)[mask])
        deltas.append(delta[mask])
    base = np.concatenate(residuals)
    adjustment = np.concatenate(deltas)[:, None]
    scores = {}
    for mix in (0., .5, 1.):
        mm = np.linalg.norm(base + mix * adjustment, axis=2).max(1)*1000
        scores[mix] = np.percentile(mm, [50, 90]).tolist()
    return scores


def combined_score(value):
    return value[0] + .5 * value[1]


def main(args):
    report = []
    for model in args.candidate:
        original = errors(model, args.coarse, args.original)
        mixed = errors(model, args.coarse, args.mixed)
        for mix in original:
            # Mixed validation includes the original seeds. Give the original
            # public pad distribution explicit weight for the judged skills.
            score = (combined_score(original[mix]) + combined_score(mixed[mix]))
            report.append(dict(weights=str(model), stereo_mix=mix, score=score,
                               original=original[mix], mixed=mixed[mix]))
    winner = min(report, key=lambda r: r['score'])
    selected = Path(winner['weights'])
    args.output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(selected / 'side-crop.safetensors',
                    args.output / 'side-crop.safetensors')
    cfg = json.loads((selected / 'side-crop.json').read_text())
    cfg['stereo_mix'] = winner['stereo_mix']
    (args.output / 'side-crop.json').write_text(json.dumps(cfg, indent=2))
    args.report.write_text(json.dumps(dict(winner=winner, trials=report),
                                      indent=2))
    print(json.dumps(winner))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ('coarse', 'original', 'mixed', 'output', 'report'):
        parser.add_argument('--' + opt, required=True, type=Path)
    parser.add_argument('--candidate', required=True, type=Path, nargs='+')
    main(parser.parse_args())
