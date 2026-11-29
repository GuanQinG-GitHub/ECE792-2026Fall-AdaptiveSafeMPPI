"""Stage 3 / step 3: start-goal tasks in the forest (saved for reuse in Stages 4-5).

Task 0 is the world's own start (3, 3) -> goal (47, 47). The others are random pairs with both ends at least
`--min-clear` from obstacles, at least `--min-dist` apart, and connected for the disc robot (clearance r + 5 cm).
Each task starts facing its goal.

    python scripts/s3_make_tasks.py --n 5 --seed 0
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from simenv.world import World, path_exists  # noqa: E402

ROBOT_RADIUS = 0.25


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default=os.path.join(ROOT, "worlds", "forest_seed0.json"))
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-dist", type=float, default=30.0)
    ap.add_argument("--min-clear", type=float, default=0.6)
    ap.add_argument("--margin", type=float, default=2.0, help="keep ends this far from the map border")
    args = ap.parse_args()

    world = World.load(args.world)
    sdf, ax = world.global_sdf(0.05)
    rng = np.random.default_rng(args.seed)

    def heading(a, b):
        return float(np.arctan2(b[1] - a[1], b[0] - a[0]))

    s, g = world.start, world.goal
    tasks = [dict(id=0, start=[*s, heading(s, g)], goal=[*g, 0.0], kind="world start/goal")]
    tries = 0
    while len(tasks) < args.n:
        tries += 1
        a, b = rng.uniform(args.margin, world.size - args.margin, size=(2, 2))
        if np.hypot(*(b - a)) < args.min_dist:
            continue
        if min(world.sdf(a[None])[0], world.sdf(b[None])[0]) < args.min_clear:
            continue
        if not path_exists(sdf, ax, a, b, ROBOT_RADIUS + 0.05):
            continue
        tasks.append(dict(id=len(tasks), start=[*a, heading(a, b)], goal=[*b, 0.0], kind="random"))
    for t in tasks:
        t["straight_line_m"] = float(np.hypot(t["goal"][0] - t["start"][0], t["goal"][1] - t["start"][1]))
        print(t)
    out = os.path.splitext(args.world)[0] + "_tasks.json"
    json.dump(dict(world=os.path.basename(args.world), seed=args.seed, min_dist=args.min_dist,
                   min_clear=args.min_clear, tries=tries, tasks=tasks), open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
