"""Show representative held-out crop and coarse errors in both side views."""

import argparse
import base64
import csv
from pathlib import Path

import cv2
import numpy as np

from .camera_poses import CameraPoses
from .dataset import read_rows
from .geometry import SIDES
from .side_crop import project, projection


def sheet(source, root, scores, output):
    rows = {r['seed']: r for r in read_rows(root, 'test')}
    with (scores / 'crop-details.csv').open() as f:
        metrics = list(csv.DictReader(f))
    blocks = []
    for name in ('bolt_m16x50', 'nut_m24', 'nut_m30'):
        matches = [r for r in metrics if r['target'] == name
                   and r['seated'] == 'False']
        errors = np.array([float(r['position_mm']) for r in matches])
        for pct in (50, 90):
            idx = np.argmin(np.abs(errors - np.percentile(errors, pct)))
            seed = int(matches[idx]['seed'])
            row = rows[seed]
            truth = next(p for p in row['parts'] if p['kind'] == name)
            data = [(root/'test/images'/f'{seed}_{s}.jpg').read_bytes()
                    for s in SIDES]
            obs = dict(images={s: base64.b64encode(d).decode('ascii')
                               for s, d in zip(SIDES, data)},
                       proprio={'joint_pos': row['joint_pos']})
            source.update(obs)
            before = source.coarse.predict(obs)['parts'][name]
            after = source._scene()['parts'][name]
            cameras = {c['name']: c for c in row['cameras']}
            views = []
            for view, data_view in zip(SIDES, data):
                c = cameras[view]
                cam = projection(c['pos'], c['rot'], c['intrinsics'])[None]
                rgb = cv2.imdecode(np.frombuffer(data_view, np.uint8),
                                   cv2.IMREAD_COLOR)
                centre = project(np.array(truth['pos']), cam)[0]
                for estimate, colour in ((before, (55, 130, 255)),
                                         (after, (250, 80, 225)),
                                         (truth, (62, 236, 100))):
                    if name.startswith('bolt'):
                        points = (estimate['points'] if 'points' in estimate
                                  else [estimate['head'], estimate['tip']])
                    else:
                        pt = (estimate['pos'] if 'pos' in estimate
                              else estimate['centre'])
                        points = [pt]
                    pixels = np.rint(project(np.array(points), cam)[:, 0])
                    xy = pixels.astype(int)
                    if len(xy) == 2:
                        cv2.line(rgb, xy[0], xy[1], colour, 1, cv2.LINE_AA)
                    cv2.drawMarker(rgb, xy[0], colour, cv2.MARKER_CROSS, 9, 1)
                # Ground truth only centres this diagnostic display.
                x, y = np.rint(centre).astype(int)
                x, y = np.clip(x, 80, 560), np.clip(y, 54, 306)
                piece = cv2.resize(rgb[y-54:y+54, x-80:x+80], (320, 216))
                cv2.putText(piece, view, (6, 18), 0, .5, (245, 245, 245), 1)
                views.append(piece)
            label = np.full((29, 640, 3), 28, np.uint8)
            title = (f'{name}   seed {seed}   P{pct} example   '
                     f'{errors[idx]:.1f} mm')
            cv2.putText(label, title, (6, 20), 0, .55, (245, 245, 245), 1)
            blocks.append(np.vstack((label, np.hstack(views))))
    header = np.full((34, 1280, 3), 28, np.uint8)
    for x, label, colour in ((10, 'Reference', (62, 236, 100)),
                             (145, 'Stage A', (55, 130, 255)),
                             (270, 'Side crops', (250, 80, 225))):
        cv2.putText(header, label, (x, 23), 0, .62, colour, 2)
    grid = np.vstack([header, *(np.hstack(blocks[i:i+2])
                                for i in range(0, len(blocks), 2))])
    if not cv2.imwrite(str(output), grid):
        raise OSError(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'scores', 'weights', 'side', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args()
    source = CameraPoses(args.weights, side_weights=args.side)
    sheet(source, args.root, args.scores, args.output)
