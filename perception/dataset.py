"""Stage A data loading and side-camera augmentations. Training only."""

from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from torch.utils.data import Dataset

from . import SEED_RANGES
from .geometry import PARTS, SIDES


def read_rows(root, split):
    shards = sorted((Path(root) / split).glob("*.parquet"))
    rows = [r for shard in shards for r in pq.read_table(shard).to_pylist()]
    seeds = [r["seed"] for r in rows]
    first, stop = SEED_RANGES[split]
    if not seeds or min(seeds) < first or max(seeds) >= stop:
        raise ValueError(f"Empty or out-of-range {split} data")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"Repeated {split} seed")
    return rows


def targets(row):
    presence = np.zeros(7)
    centre = np.zeros((7, 3))
    axis = np.zeros((7, 3))
    hex_pair = np.zeros((7, 2))
    points = np.zeros((3, 2, 3))
    for part in row["parts"]:
        if part["kind"] not in PARTS:
            continue
        i = PARTS.index(part["kind"])
        if presence[i]:
            raise ValueError(f"Two instances of {part['kind']} in one scene")
        presence[i] = 1
        centre[i], axis[i], hex_pair[i] = part["pos"], part["axis"], part["hex"]
        if i < 3:
            points[i] = part["points"]
    output = dict(presence=presence, centre=centre, axis=axis, hex=hex_pair,
                  points=points, fixture=row["fixture"])
    return {k: np.asarray(v, np.float32) for k, v in output.items()}


def jitter(image, donor):
    rng = np.random
    if rng.rand() < 0.6:
        gain = rng.uniform(0.84, 1.17) * rng.uniform(0.92, 1.08, (1, 3))
        lut = np.arange(256)[:, None] * gain + rng.uniform(-8, 8)
        lut = np.uint8(np.clip(lut, 0, 255)).reshape(256, 1, 3)
        image = cv2.LUT(image, lut)
    if rng.rand() < 0.12:
        image = cv2.GaussianBlur(image, (3, 3), rng.uniform(0.4, 1.1))
    if rng.rand() < 0.15:
        ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY,
                                                rng.randint(55, 90)])
        if ok:
            image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if rng.rand() < 0.15:
        noise = np.empty(image.shape, dtype=np.int16)
        cv2.randn(noise, (0, 0, 0), (3, 3, 3))
        image = cv2.add(image, noise, dtype=cv2.CV_8U)
    if rng.rand() < 0.12:
        y, x = rng.randint(0, 322), rng.randint(0, 570)
        image[y:y + rng.randint(8, 38), x:x + rng.randint(10, 68)] = (
            rng.randint(40, 190, 3))
    if donor is not None:
        # Use the upper background band of the two side views.
        y, x = rng.randint(0, 18), rng.randint(0, 510)
        h, w = rng.randint(18, 52), rng.randint(40, 125)
        sx = rng.randint(0, 510)
        image[y:y + h, x:x + w] = donor[:h, sx:sx + w]
    return image


class SideDataset(Dataset):
    def __init__(self, root, split, augment=False):
        self.rows = read_rows(root, split)
        self.images = Path(root) / split / "images"
        self.augment = augment
        self.labels = [targets(row) for row in self.rows]

    def __len__(self):
        return len(self.rows)

    def read(self, seed, name):
        path = self.images / f"{seed}_{name}.jpg"
        image = cv2.imread(str(path))
        if image is None:
            raise OSError(f"Cannot read {path}")
        return image

    def __getitem__(self, index):
        row = self.rows[index]
        views = []
        for name in SIDES:
            view = self.read(row["seed"], name)
            if self.augment:
                donor = None
                if np.random.rand() < 0.2:
                    other = self.rows[np.random.randint(len(self.rows))]
                    donor = self.read(other["seed"], name)
                view = jitter(view, donor)
            views.append(view[:, :, ::-1].transpose(2, 0, 1))
        return (np.stack(views), np.array(row["joint_pos"], np.float32),
                self.labels[index], index)
