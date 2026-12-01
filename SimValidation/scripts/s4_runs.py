"""Stage 4: forest runs with the value function in the loop (worst-case disturbance, LRSF).

    python scripts/s4_runs.py --controller log_mppi --disturbance worst_case --out step1
    python scripts/s4_runs.py --controller nominal  --disturbance worst_case --filter lrsf --out step3

Stage 4 settings (agreed 2026-11-28): simulated robot radius 0.24 m (V and the planner keep 0.25 m), disturbance
boxes along the robot axes, LRSF threshold -0.005 m, both controllers follow the global route (2 m carrot).
Writes results/stage4/<out>/runs/<name>.json and logs/<name>.pkl (logs are not committed).
With --save-branches, states where V enters the band |V| < --band are saved (with the MPPI control sequence and
the route progress) to results/stage4/<out>/branches/<name>.pkl for scripts/s4_worst_case.py.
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
from safety.value_fn import ValueFn  # noqa: E402
from safety.lrsf import LRSF  # noqa: E402

SIM_RADIUS = 0.25
THRESHOLD = 0.005


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--controller", choices=sorted(CONFIGS), default="log_mppi")
    ap.add_argument("--disturbance", choices=["none", "adversarial", "worst_case"], default="none")
    ap.add_argument("--filter", choices=["none", "lrsf"], default="none")
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    ap.add_argument("--tasks", default="0,1,2,3,4")
    ap.add_argument("--world", default=os.path.join(ROOT, "worlds", "forest_seed0.json"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="step1")
    ap.add_argument("--tag", default="")
    ap.add_argument("--save-branches", action="store_true")
    ap.add_argument("--band", type=float, default=0.01)
    ap.add_argument("--log-full", action="store_true", help="record every intermediate quantity at every step")
    ap.add_argument("--thicken", default="none", help='VAE margin: "none", "online", or metres (e.g. 0.04)')
    ap.add_argument("--max-time", type=float, default=0.0, help="time limit in s (0 = default 3 x distance + 10)")
    ap.add_argument("--log-every", type=int, default=5, help="steps between logged frames (videos)")
    ap.add_argument("--log-samples", type=int, default=40, help="sampled MPPI paths kept per frame")
    args = ap.parse_args()

    out = os.path.join(ROOT, "results", "stage4", args.out)
    for sub in ("runs", "logs", "branches"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    world = World.load(args.world)
    tasks = json.load(open(os.path.splitext(args.world)[0] + "_tasks.json"))["tasks"]
    ctrl, robot, cfg = make_controller(CONFIGS[args.controller], seed=args.seed)
    sensor = RasterSensor(world, args.world)
    gsdf, gax = global_sdf_cached(world, args.world)
    vf = ValueFn(thicken=None if args.thicken == "none" else ("online" if args.thicken == "online" else float(args.thicken)),
                 log_extras=args.log_full)
    filt = LRSF(args.threshold, cfg.u_min, cfg.u_max) if args.filter == "lrsf" else None
    fname = "" if filt is None else "_lrsf"
    for tid in [int(t) for t in args.tasks.split(",")]:
        task = tasks[tid]
        name = f"{args.controller}{fname}{args.tag}_{args.disturbance}_task{tid}"
        dist = Disturbance(args.disturbance, seed=100 + tid, frame="robot")
        route = Route(gsdf, gax, task["start"], task["goal"])
        branches, last = [], [-1e9, 1.0]                      # [time of last saved branch, previous V]

        def on_step(k, state, vinfo, ctrl_, route_):
            V = vinfo["V"]
            if abs(V) < args.band and last[1] >= args.band and k * 0.02 - last[0] >= 1.0:
                branches.append(dict(k=k, t=k * 0.02, state=state.copy(), U=ctrl_.U.copy(), V=V,
                                     grad=vinfo["grad"].copy(), progress=route_._progress, task=tid))
                last[0] = k * 0.02
            last[1] = V

        t0 = time.time()
        log, summ = run_episode(ctrl, robot, cfg, task["start"], task["goal"], world=world, disturbance=dist,
                                sensor=sensor, route=route, valuefn=vf, safety_filter=filt, robot_radius=SIM_RADIUS,
                                log_every=args.log_every, n_log_samples=args.log_samples, max_time=args.max_time or None,
                                log_full=args.log_full,
                                on_step=on_step if args.save_branches else None)
        summ.update(max_drop_V_one_step=float(-np.diff(log["V"]).min()) if len(log["V"]) > 1 else 0.0,
                    n_steps=len(log["V"]), route_length_m=route.length, straight_line_m=task["straight_line_m"],
                    final_dist_to_goal=float(np.hypot(*(log["states"][-1, :2] - np.asarray(task["goal"][:2])))))
        summ.update(thicken=args.thicken)
        summ.update(task=tid, wall_s=time.time() - t0, seed=args.seed, name=name, lookahead=route.lookahead,
                    collision_xy=log["states"][-1, :2].tolist() if summ["outcome"] == "collision" else None)
        print(f"{name}: {summ['outcome']}  t={summ['time_s']:.1f}s  min clr={summ['min_clearance_m']:+.3f}m  "
              f"V_min={summ['V_min']:+.3f}  V<=0 {100 * summ['frac_V_below_0']:.1f}%  "
              f"filter on {100 * summ['filter_on_frac']:.1f}%  ms: sense {summ['ms_sense_median']:.1f} "
              f"mppi {summ['ms_mppi_median']:.1f} enc {summ['ms_encode_median']:.1f} V {summ['ms_value_median']:.1f}  "
              f"branches {len(branches)}  wall {summ['wall_s']:.0f}s", flush=True)
        json.dump(summ, open(os.path.join(out, "runs", name + ".json"), "w"), indent=1)
        with open(os.path.join(out, "logs", name + ".pkl"), "wb") as f:
            pickle.dump(dict(log=log, summary=summ, task=task, config=cfg.__dict__, world=os.path.basename(args.world),
                             args=vars(args)), f)
        if args.save_branches:
            with open(os.path.join(out, "branches", name + ".pkl"), "wb") as f:
                pickle.dump(branches, f)


if __name__ == "__main__":
    main()
