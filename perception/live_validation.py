"""Validate a frozen side-camera model on fresh MuJoCo scenes."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import cv2
import mujoco
import numpy as np
import pyarrow.parquet as pq

from . import generate as gen
from .coarse import CoarseEstimator
from .evaluate import csv_file, scene_records, summary
from .geometry import PARTS, SIDES
from .skill_check import check
from rc_engine.schema import encode_policy_images


FIRST = 30600
SCENES = 150
SKILLS = ('nut_m24_to_hex_m24', 'bolt_m16x50_to_bore_m16',
          'nut_m30_to_hex_m30')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def validate_inputs(args):
    manifest = json.loads(args.manifest.read_text())
    for name, sha in manifest['files'].items():
        if digest(args.snapshot / name) != sha:
            raise ValueError(f'Release mismatch for {name}')
    release = args.snapshot / 'perception'
    # The local helpers may share the package name with the public snapshot.
    # Verify the actual imported inference sources as well as the snapshot.
    for name in ('coarse', 'geometry', 'model', 'camera_poses', 'side_crop'):
        module = __import__(f'perception.{name}', fromlist=[name])
        if digest(Path(module.__file__)) != digest(release / f'{name}.py'):
            raise ValueError(f'Imported source differs for {name}')
    seeds = set(range(FIRST, FIRST + SCENES + 6))
    old = set()
    shards = sorted(args.archive.rglob('*.parquet'))
    for shard in shards:
        old.update(pq.read_table(shard, columns=['seed'])['seed'].to_pylist())
    if not shards or old & seeds:
        raise ValueError(f'Seed audit failed: {sorted(old & seeds)}')
    panel = [(FIRST+i, gen.TASKS[(i+1) % len(gen.TASKS)])
             for i in range(SCENES)]
    grasps = [(FIRST+SCENES+i, SKILLS[i % len(SKILLS)]) for i in range(6)]
    protocol = dict(revision=manifest['sha'], engine=mujoco.__version__,
                    python=sys.version.split()[0], weights={
                        k: v for k, v in manifest['files'].items()
                        if k.endswith('.safetensors')},
                    old_shards=len(shards), old_distinct_seeds=len(old),
                    overlap=len(seeds & old), scene_panel=panel, grasps=grasps,
                    offset_m=[.04, .04], cutoff=.5, split='validation')
    (args.output / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    return panel, grasps


def archived_pairs(archive):
    pairs = set()
    for split in ('train', 'val'):
        source = archive / 'next-stage/uniform-data' / split
        for left in (source / 'images').glob('*_left.jpg'):
            right = left.with_name(left.name.replace('_left.jpg', '_right.jpg'))
            pairs.add((digest(left), digest(right)))
    if not pairs:
        raise ValueError('Missing archived Stage A images')
    return pairs


def image_hashes(raw, encoded):
    archive_format, policy_format = [], []
    for name in SIDES:
        rgb = raw.images[name]
        ok, buf = cv2.imencode('.jpg', rgb[:, :, ::-1],
                               [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise ValueError('JPEG encoding failed')
        archive_format.append(hashlib.sha256(buf).hexdigest())
        jpeg = base64.b64decode(encoded[name])
        policy_format.append(hashlib.sha256(jpeg).hexdigest())
    return tuple(archive_format), policy_format


def run_scenes(args, panel, estimator, known_pairs):
    profiles = {'public': gen.variation.PUBLIC, 'wide': gen.wide_profile()}
    for layout, offset in [('original', 0.), ('diagonal', .04)]:
        records = []
        seen = set()
        with (args.output / f'{layout}-scenes.jsonl').open('x') as trace:
            for task in gen.TASKS:
                doc = json.loads((gen.TASK_DIR / f'{task}.json').read_text())
                for variant in doc.get('variants', [doc]):
                    for part in variant['parts']:
                        pad = part['spawn']['xy']
                        pad[:] = [round(value + offset, 6) for value in pad]
                env = gen.CaptureEnv(gen.TableTask.from_json(doc))
                env.configure_episode('three_view', None)
                try:
                    for seed, name in panel:
                        if name != task:
                            continue
                        tier, moved, seated = gen.prepare_scene(env, seed,
                                                               profiles)
                        env.render = True
                        raw = env._obs()
                        encoded = encode_policy_images(raw.images, 90)
                        obs = dict(images=encoded,
                                   proprio={'joint_pos': raw.joint_pos})
                        prediction = estimator.predict(obs)
                        row = gen.scene_labels(env, raw, seed, tier, moved,
                                               seated)
                        pair, policy_pair = image_hashes(raw, encoded)
                        if pair in known_pairs or pair in seen:
                            raise ValueError(f'Repeated side views at {seed}')
                        seen.add(pair)
                        details = scene_records(row, prediction)
                        truth = {p['kind']: p for p in row['parts']
                                 if p['kind'] in PARTS}
                        for r in details:
                            if r['target'] in PARTS:
                                p = truth.get(r['target'])
                                r['role'] = p['role'] if p else ''
                        records.extend(details)
                        line = dict(seed=seed, task=task, row=row,
                                    prediction=prediction, policy=policy_pair)
                        trace.write(json.dumps(line, default=lambda a:
                                               np.asarray(a).tolist()) + '\n')
                        if seed == FIRST:
                            for view, jpeg in encoded.items():
                                (args.output / f'{layout}-{view}.jpg'
                                 ).write_bytes(base64.b64decode(jpeg))
                finally:
                    env.close()
            if len(seen) != SCENES:
                raise ValueError(f'Incomplete {layout} panel')
        csv_file(args.output / f'{layout}-details.csv', records)
        csv_file(args.output / f'{layout}-summary.csv', summary(records))
        print(layout, len(seen), 'unique live side-image pairs', flush=True)


def run_grasps(args, grasps):
    weights = args.snapshot / 'perception'
    with (args.output / 'grasps.jsonl').open('x') as log:
        for i, (seed, skill) in enumerate(grasps):
            video = None
            if i == 0:
                video = subprocess.Popen([
                    'ffmpeg', '-loglevel', 'error', '-nostdin', '-n',
                    '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '960x212',
                    '-r', '20', '-i', 'pipe:0', '-c:v', 'libx264',
                    '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                    str(args.output / f'grasp-{seed}.mp4')],
                    stdin=subprocess.PIPE)

            def frame(step, phase, images):
                canvas = np.zeros((212, 960, 3), np.uint8)
                for j, view in enumerate(('left', 'right', 'wrist')):
                    rgb = cv2.resize(images[view], (320, 180))
                    canvas[:180, j*320:(j+1)*320] = rgb[:, :, ::-1]
                    cv2.putText(canvas, view, (j*320+6, 16), 0, .5,
                                (255, 255, 255), 1, cv2.LINE_AA)
                text = f'MuJoCo  |  {skill}  |  seed {seed}  |  {step}  {phase}'
                cv2.putText(canvas, text, (8, 202), 0, .52,
                            (245, 245, 245), 1, cv2.LINE_AA)
                video.stdin.write(canvas.tobytes())

            try:
                camera = check(weights, skill, seed, split='val',
                               on_frame=frame if video else None)
            finally:
                if video is not None:
                    video.stdin.close()
                    if video.wait():
                        raise RuntimeError('Video encode failed')
            oracle = check(weights, skill, seed, split='val', oracle=True)
            if camera['states'] != oracle['states']:
                raise ValueError('Different initial states for matched seed')
            print(json.dumps(dict(camera=camera, oracle=oracle)), file=log,
                  flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ('snapshot', 'manifest', 'archive', 'output'):
        parser.add_argument('--'+opt, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    panel, grasps = validate_inputs(args)
    estimator = CoarseEstimator(args.snapshot / 'perception')
    if estimator.refiner is None:
        raise ValueError('The released crop refiner must be enabled')
    known_pairs = archived_pairs(args.archive)
    run_scenes(args, panel, estimator, known_pairs)
    run_grasps(args, grasps)
    print(f'{len(known_pairs)} archived pairs checked, '
          f'{time.perf_counter()-start:.1f} s', flush=True)


if __name__ == '__main__':
    main()
