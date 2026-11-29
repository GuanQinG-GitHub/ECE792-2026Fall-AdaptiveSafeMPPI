"""Stage 3 / step 3 summary: trajectory maps per disturbance and a results table (final configuration).

    python scripts/s3_summary.py
Writes results/stage3/step3/{summary.json, maps.png}
"""
import json
import os
import pickle
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from simenv.world import World  # noqa: E402

STEP3 = os.path.join(ROOT, "results", "stage3", "step3")
DISTS = ["none", "random", "adversarial"]
COLORS = plt.rcParams["axes.prop_cycle"].by_key()["color"]


def main():
    world = World.load(os.path.join(ROOT, "worlds", "forest_seed0.json"))
    occ, ax = world.rasterize(0.05)
    ext = [ax[0] - 0.025, ax[-1] + 0.025, ax[0] - 0.025, ax[-1] + 0.025]
    rows = []
    fig, axs = plt.subplots(1, 3, figsize=(19, 6.6))
    for a, dist in zip(axs, DISTS):
        a.imshow(occ.T, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=1.4, interpolation="nearest")
        n_goal = n_col = 0
        for tid in range(5):
            f = os.path.join(STEP3, "logs", f"log_mppi_{dist}_task{tid}.pkl")
            d = pickle.load(open(f, "rb"))
            L, s, t = d["log"], d["summary"], d["task"]
            c = COLORS[tid]
            a.plot(L["route"][:, 0], L["route"][:, 1], ":", color=c, lw=1)
            a.plot(L["states"][:, 0], L["states"][:, 1], "-", color=c, lw=1.8, label=f"task {tid}: {s['outcome']}")
            a.plot(*t["start"][:2], "s", color=c, ms=6); a.plot(*t["goal"][:2], "*", color=c, ms=13, mec="k")
            if s["outcome"] == "collision":
                a.plot(*L["states"][-1, :2], "rx", ms=13, mew=3)
            n_goal += s["outcome"] == "goal"; n_col += s["outcome"] == "collision"
            rows.append(dict(disturbance=dist, task=tid, outcome=s["outcome"], time_s=round(s["time_s"], 1),
                             path_m=round(s["path_length_m"], 1), route_m=round(s["route_length_m"], 1),
                             straight_m=round(s["straight_line_m"], 1), mean_speed=round(s["mean_speed"], 2),
                             min_clearance_m=round(s["min_clearance_m"], 3), ms_ctrl=round(s["ms_ctrl_median"], 1),
                             ms_ctrl_p95=round(s["ms_ctrl_p95"], 1)))
        a.set_xlim(0, 50); a.set_ylim(0, 50); a.set_aspect("equal")
        a.set_title(f"log-MPPI, disturbance: {dist}  ->  {n_goal}/5 goal, {n_col}/5 collision", fontsize=11)
        a.legend(loc="lower right", fontsize=8)
    fig.suptitle("Stage 3: log-MPPI in forest_seed0 (dotted = global route, x = collision)", fontsize=13)
    fig.tight_layout(); fig.savefig(os.path.join(STEP3, "maps.png"), dpi=100); plt.close(fig)
    nom = pickle.load(open(os.path.join(STEP3, "logs", "nominal_none_task0.pkl"), "rb"))["summary"]
    json.dump(dict(log_mppi=rows, nominal_task0=nom), open(os.path.join(STEP3, "summary.json"), "w"), indent=1)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
