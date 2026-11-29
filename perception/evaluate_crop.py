"""Score side refinement from policy JPEGs, including missed detections."""

import argparse
import base64
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch

from .camera_poses import CameraPoses
from .dataset import read_rows
from .evaluate import csv_file, scene_records, summary
from .geometry import PARTS, SIDES


def planar_error(est, part):
    if part['kind'] == 'washer_m33' or np.linalg.norm(part['axis'][:2]) < .5:
        return None
    axis = est['axis']
    # Directed bolt yaw; unsigned on-edge nut-axis azimuth.
    period = 360 if part['kind'].startswith('bolt') else 180
    if np.linalg.norm(axis[:2]) < 1e-6:
        return period / 2
    azimuth = np.arctan2(axis[1], axis[0])
    truth = np.arctan2(part['axis'][1], part['axis'][0])
    return abs((np.rad2deg(azimuth - truth) + period / 2) % period - period / 2)


def score(root, split, weights, side, folder, timed):
    folder.mkdir(parents=True, exist_ok=True)
    source = CameraPoses(weights, side_weights=side)
    base_rows, crop_rows, observations = [], [], []
    rows = read_rows(root, split)
    for row in rows:
        obs = dict(images={s: base64.b64encode((
            root / split / 'images' / f'{row["seed"]}_{s}.jpg').read_bytes()
            ).decode('ascii') for s in SIDES},
                   proprio={'joint_pos': row['joint_pos']})
        if timed and len(observations) < 48:
            observations.append(obs)
        base = source.coarse.predict(obs)
        crop = source.side.apply(obs, copy.deepcopy(base))
        labels = {p['kind']: p for p in row['parts'] if p['kind'] in PARTS}
        for scene, records in ((base, base_rows), (crop, crop_rows)):
            result = scene_records(row, scene)
            for r in result:
                if r['target'] in labels:
                    est = scene['parts'][r['target']]
                    azimuth = planar_error(est, labels[r['target']])
                    if azimuth is not None:
                        r['table_axis_yaw_deg'] = azimuth
            records.extend(result)
    for name, records in [('coarse', base_rows), ('crop', crop_rows)]:
        csv_file(folder / f'{name}-details.csv', records)
        csv_file(folder / f'{name}-summary.csv', summary(records))
        extra = []
        for key in ('all_parts', *PARTS):
            samples = [r for r in records if r['target'] in PARTS and
                       (key == 'all_parts' or r['target'] == key)
                       and r['present']]
            yaw = [r['table_axis_yaw_deg'] for r in samples
                   if 'table_axis_yaw_deg' in r]
            errors = [r['position_mm'] if r['predicted'] else np.inf
                      for r in samples]
            extra.append(dict(target=key, present=len(samples), yaw_n=len(yaw),
                              yaw_p50=np.median(yaw) if yaw else None,
                              yaw_p90=np.percentile(yaw, 90) if yaw else None,
                              usable_5mm=sum(e <= 5 for e in errors),
                              usable_10mm=sum(e <= 10 for e in errors),
                              usable_p90=np.quantile(errors, .9,
                                                     method='inverted_cdf')))
        csv_file(folder / f'{name}-usability.csv', extra)
    if timed:
        timings = []
        for i, obs in enumerate(observations):
            if i == 8:
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            source.coarse.predict(obs)
            middle = time.perf_counter()
            source.update(obs)
            source.get(PARTS[0])
            end = time.perf_counter()
            timings.append([(middle-start)*1000, (end-middle)*1000])
        ms = np.asarray(timings[8:])
        times = dict(calls=len(ms), coarse_ms=np.percentile(
            ms[:, 0], [50, 90]).tolist(), combined_ms=np.percentile(
                ms[:, 1], [50, 90]).tolist(),
            peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
        (folder / 'latency.json').write_text(json.dumps(times, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'weights', 'side', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--split', default='test', choices=('val', 'test'))
    parser.add_argument('--timing', action='store_true')
    args = parser.parse_args()
    score(args.root, args.split, args.weights, args.side, args.output,
          args.timing)
