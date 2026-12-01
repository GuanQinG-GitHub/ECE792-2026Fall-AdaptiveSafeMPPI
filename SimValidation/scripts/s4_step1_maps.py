"""Stage 4 / step 1: trajectory maps of log-MPPI alone with no disturbance and with the worst-case disturbance d*.

    python scripts/s4_step1_maps.py      -> results/stage4/step1/maps.png
"""
import os
import pickle
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from simenv.world import World  # noqa: E402

O = os.path.join(ROOT, "results", "stage4", "step1")
T = {"none": "no disturbance", "worst_case": "worst case d* (from V)"}

world = World.load(os.path.join(ROOT, "worlds", "forest_seed0.json"))
occ, ax = world.rasterize(0.05)
ext = [ax[0] - .025, ax[-1] + .025] * 2
C = plt.rcParams["axes.prop_cycle"].by_key()["color"]
import json  # noqa: E402
REC = json.load(open(os.path.join(O, "recount_r025.json")))["full"]
fig, axs = plt.subplots(1, 2, figsize=(14, 7.2))
for a, d in zip(axs, T):
    a.imshow(occ.T, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=1.4, interpolation="nearest")
    nc = ng = 0
    for t in range(5):
        D = pickle.load(open(os.path.join(O, "logs", f"log_mppi_{d}_task{t}.pkl"), "rb"))
        L, s, k = D["log"], dict(D["summary"]), D["task"]
        rc = REC[f"{d}|{t}"]                                  # recount with collision radius 0.25 m
        n = int(round(rc["time_s"] / 0.02)); s["outcome"] = rc["outcome"]
        L = dict(L, states=L["states"][:n], V=L["V"][:n])
        a.plot(L["route"][:, 0], L["route"][:, 1], ":", color=C[t], lw=1)
        a.plot(L["states"][:, 0], L["states"][:, 1], "-", color=C[t], lw=1.8, label=f"task {t}: {s['outcome']}")
        neg = L["V"] <= 0
        a.plot(L["states"][neg, 0], L["states"][neg, 1], ".", color="purple", ms=3)
        a.plot(*k["start"][:2], "s", color=C[t], ms=6); a.plot(*k["goal"][:2], "*", color=C[t], ms=13, mec="k")
        if s["outcome"] == "collision":
            a.plot(*L["states"][-1, :2], "rx", ms=13, mew=3); nc += 1
        ng += s["outcome"] == "goal"
    a.plot([], [], ".", color="purple", label="V <= 0 at the robot")
    a.set_xlim(0, 50); a.set_ylim(0, 50); a.set_aspect("equal"); a.legend(loc="lower right", fontsize=8)
    a.set_title(f"log-MPPI alone, {T[d]}: {ng}/5 goal, {nc}/5 collision", fontsize=11)
fig.suptitle("Stage 4 step 1: log-MPPI alone, collision at true SDF <= 0.25 m (dotted = route, x = collision)", fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(O, "maps.png"), dpi=100)
print("wrote maps.png")
