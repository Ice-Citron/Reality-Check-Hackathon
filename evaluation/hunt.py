"""Select hunt-pool seeds that cover feasible pairs of public conditions."""

from collections import defaultdict
from itertools import combinations, product
import math
from pathlib import Path
import random
import shutil

import pyarrow.parquet as pq

from common import SETS, save_json
from seed_table import TABLE


FACTORS = ("task", "room", "offset_bucket", "yaw_bucket", "main_state",
           "clutter_count", "lighting_bucket")
DEST = Path(__file__).with_name("hunt_seeds.json")


def row_pairs(row):
    return {(a, row[a], b, row[b]) for a, b in combinations(FACTORS, 2)}


def cover(seed_masks, universe, lower_bound):
    rng = random.Random(19001)
    order = sorted(seed_masks)
    best = []
    for attempt in range(160):
        if attempt:
            rng.shuffle(order)
        missing = universe
        chosen = []
        while missing:
            def gain(seed):
                return (seed_masks[seed] & missing).bit_count()
            seed = max(order, key=gain)
            chosen.append(seed)
            missing &= ~seed_masks[seed]
        for seed in reversed(chosen.copy()):
            mask = 0
            for other in chosen:
                if other != seed:
                    mask |= seed_masks[other]
            if mask == universe:
                chosen.remove(seed)
        if not best or len(chosen) < len(best):
            best = chosen
        if len(best) == lower_bound:
            break
    return sorted(best)


def design():
    table = pq.read_table(TABLE, columns=["seed", *FACTORS],
                          filters=[("seed", ">=", SETS["hunt_pool"].start),
                                   ("seed", "<", SETS["hunt_pool"].stop)])
    rows = table.to_pylist()
    levels = {k: sorted({r[k] for r in rows}) for k in FACTORS}
    all_pairs = {(a, x, b, y) for a, b in combinations(FACTORS, 2)
                 for x, y in product(levels[a], levels[b])}
    by_seed = defaultdict(set)
    for row in rows:
        by_seed[row["seed"]].update(row_pairs(row))
    feasible = set.union(*by_seed.values())
    bits = {p: 1 << i for i, p in enumerate(sorted(feasible))}
    masks = {s: sum(bits[p] for p in pairs) for s, pairs in by_seed.items()}
    universe = (1 << len(bits)) - 1
    lower_bound = 1
    for a, b in combinations(FACTORS, 2):
        group = {p for p in feasible if (p[0], p[2]) == (a, b)}
        mask = sum(bits[p] for p in group)
        capacity = max((m & mask).bit_count() for m in masks.values())
        lower_bound = max(lower_bound, math.ceil(len(group) / capacity))
    chosen = cover(masks, universe, lower_bound)
    witnessed = set.union(*(by_seed[s] for s in chosen))
    if witnessed != feasible:
        raise ValueError("The selected seeds miss feasible pairs.")
    selected = set(chosen)
    data = {
        "purpose": "chosen failure-hunting seeds; no score estimate",
        "seeds": chosen, "levels": levels, "lower_bound": lower_bound,
        "minimum_proved": len(chosen) == lower_bound,
        "possible_level_pairs": len(all_pairs),
        "covered_feasible_pairs": len(witnessed),
        "unreachable_pairs": sorted(all_pairs - feasible),
        "draws": [r for r in rows if r["seed"] in selected],
        "pack_source": table.schema.metadata[b"published_from"].decode(),
        "release_sha256": table.schema.metadata[b"release_sha256"].decode(),
    }
    return data


def main():
    data = design()
    save_json(DEST, data)
    print(f"{len(data['seeds'])} seeds, {data['covered_feasible_pairs']} "
          f"feasible pairs covered; lower bound {data['lower_bound']}.")
    for pair in data["unreachable_pairs"]:
        print("Pool cannot cover:", *pair)
    if not (DEST.parent / "evalkit.py").is_file():
        print("Team evalkit missing. Its coverage and Lean checks are pending.")
    if not shutil.which("lean"):
        print("Lean is not installed.")


if __name__ == "__main__":
    main()
