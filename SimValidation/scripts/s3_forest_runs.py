"""Stage 3 / step 3: run a controller on forest tasks, with or without a bounded disturbance.

    python scripts/s3_forest_runs.py --controller log_mppi --disturbance none --tasks 0,1,2,3,4
    python scripts/s3_forest_runs.py --controller log_mppi --disturbance adversarial --tasks 0
    python scripts/s3_forest_runs.py --controller nominal  --disturbance none --tasks 0

Writes results/stage3/step3/runs/<controller>_<disturbance>_task<id>.json (summary) and logs/<same>.pkl
(trajectory + sparse frames for the videos; not committed).
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mppi.configs import CONFIGS, make_controller  # noqa: E402
from mppi.sim import Disturbance, RasterSensor, run_episode  # noqa: E402
from mppi.route import Route, global_sdf_cached  # noqa: E402
from simenv.world import World  # noqa: E402

OUT = os.path.join(ROOT, "results", "stage3", "step3")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--controller", choices=sorted(CONFIGS), default="log_mppi")
    ap.add_argument("--disturbance", choices=["none", "random", "adversarial"], default="none")
    ap.add_argument("--tasks", default="0,1,2,3,4")
    ap.add_argument("--world", default=os.path.join(ROOT, "worlds", "forest_seed0.json"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="", help="suffix for output names (tuning variants)")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. brake_fraction=0.1")
    ap.add_argument("--exact-sensing", action="store_true", help="exact crop instead of the 1 cm raster")
    ap.add_argument("--no-route", action="store_true", help="aim at the goal directly instead of a global route")
    ap.add_argument("--los-check", action="store_true", help="carrot: line-of-sight check (off by default)")
    ap.add_argument("--lookahead", type=float, default=2.0, help="carrot lookahead along the route [m]")
    args = ap.parse_args()
    overrides = {}
    for kv in args.set:
        k, v = kv.split("=")
        typ = type(getattr(CONFIGS[args.controller], k))
        overrides[k] = v if typ is str else typ(float(v))

    world = World.load(args.world)
    tasks = json.load(open(os.path.splitext(args.world)[0] + "_tasks.json"))["tasks"]
    os.makedirs(os.path.join(OUT, "runs"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    ctrl, robot, cfg = make_controller(CONFIGS[args.controller], seed=args.seed, **overrides)
    sensor = None if args.exact_sensing else RasterSensor(world, args.world)
    use_route = not args.no_route and cfg.obstacles          # nominal MPPI ignores obstacles: straight to the goal
    gsdf, gax = global_sdf_cached(world, args.world) if use_route else (None, None)
    for tid in [int(t) for t in args.tasks.split(",")]:
        task = tasks[tid]
        dist = Disturbance(args.disturbance, seed=100 + tid)
        name = f"{args.controller}{args.tag}_{args.disturbance}_task{tid}"
        t0 = time.time()
        route = Route(gsdf, gax, task["start"], task["goal"], los_check=args.los_check, lookahead=args.lookahead) if use_route else None
        log, summ = run_episode(ctrl, robot, cfg, task["start"], task["goal"], world=world, disturbance=dist,
                                verbose=False, sensor=sensor, route=route)
        summ.update(task=tid, wall_s=time.time() - t0, los_check=args.los_check, lookahead=args.lookahead, seed=args.seed, overrides=overrides, tag=args.tag, route=use_route,
                    collision_xy=log["states"][-1, :2].tolist() if summ["outcome"] == "collision" else None,
                    straight_line_m=task["straight_line_m"])
        print(f"{name}: {summ['outcome']}  t={summ['time_s']:.1f}s  path={summ['path_length_m']:.1f}m  "
              f"min clr={summ['min_clearance_m']:.3f}m  ctrl {summ['ms_ctrl_median']:.1f} ms (mppi {summ['ms_mppi_median']:.1f}, p95 {summ['ms_mppi_p95']:.1f}; carrot {summ['ms_carrot_median']:.2f})  "
              f"sense {summ['ms_sense_median']:.1f} ms  wall {summ['wall_s']:.0f}s", flush=True)
        json.dump(summ, open(os.path.join(OUT, "runs", name + ".json"), "w"), indent=1)
        with open(os.path.join(OUT, "logs", name + ".pkl"), "wb") as f:
            pickle.dump(dict(log=log, summary=summ, task=task, config=cfg.__dict__), f)


if __name__ == "__main__":
    main()
