"""Stage 4 / step 1: recount every stored run with the collision radius 0.25 m (decision of 2026-11-29).

The runs were simulated with radius 0.24 m. The motion does not depend on the collision radius, so a run counted
with 0.25 m is the same path stopped at the first step where the true SDF at the robot is <= 0.25 m.
Writes results/stage4/step1/recount_r025.json.
"""
import glob
import json
import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from simenv.world import World  # noqa: E402

OUT = os.path.join(ROOT, "results", "stage4", "step1")
world = World.load(os.path.join(ROOT, "worlds", "forest_seed0.json"))
R, DT = 0.25, 0.02


def sdf_along(S):
    return np.array([float(world.sdf(q[None, :2], cull_center=q[:2], cull_radius=3.0)[0]) for q in S])


def recount(states, old_outcome, old_time):
    """states: poses after each step. Returns (outcome, time_s, n_steps, min SDF - 0.25)."""
    sd = sdf_along(states)
    hit = np.nonzero(sd <= R)[0]
    if len(hit):
        n = int(hit[0]) + 1
        return "collision", n * DT, n, float(sd[:n].min() - R), sd
    return old_outcome, old_time, len(states), float(sd.min() - R), sd


res = dict(full={}, last={}, spread={})
for d in ("none", "worst_case"):
    for t in range(5):
        D = pickle.load(open(os.path.join(OUT, "logs", f"log_mppi_{d}_task{t}.pkl"), "rb"))
        L, s = D["log"], D["summary"]
        o, tm, n, mn, sd = recount(L["states"], s["outcome"], s["time_s"])
        V = L["V"][:n]
        res["full"][f"{d}|{t}"] = dict(outcome=o, time_s=tm, min_g=mn, V_min=float(V.min()), frac_V_le_0=float((V <= 0).mean()),
                                       old_outcome=s["outcome"], old_time_s=s["time_s"])
        print("full", d, t, s["outcome"], round(s["time_s"], 2), "->", o, round(tm, 2), "min g", round(mn, 3))
dec = json.load(open(os.path.join(OUT, "decoded_collisions.json")))
for name, key, keep in (("boundary_last", "last", lambda p: "worst_case" in p["source"]),
                        ("boundary_test", "spread", lambda p: "adversarial" not in p["source"])):
    paths = [p for p in pickle.load(open(os.path.join(OUT, name + ".pkl"), "rb")) if keep(p)]
    drow = {(q["i"], q["variant"]): q for q in dec[name]["rows"]}
    rows = []
    for p in paths:
        for v in ("log_mppi|none", "log_mppi|worst_case", "u_safe|worst_case"):
            r = p["runs"][v]
            o, tm, n, mn, sd = recount(r["states"], r["outcome"], r["time_s"])
            q = drow[(p["i"], v)]
            td = q["t_dec_025"]
            dec_hit = td is not None and td <= (n - 1) * DT + 1e-9          # decoded contact before the run stops
            rows.append(dict(i=p["i"], task=p["task"], t=p["t"], source=p["source"], variant=v, outcome=o, time_s=tm, min_g=mn,
                             old_outcome=r["outcome"], old_time_s=r["time_s"], decoded_collision=bool(dec_hit),
                             t_decoded=td if dec_hit else None, dec_sdf_min=q["dec_sdf_min"], dec_sdf_start=q["dec_sdf_start"]))
    stat = {}
    for v in ("log_mppi|none", "log_mppi|worst_case", "u_safe|worst_case"):
        Rw = [q for q in rows if q["variant"] == v]
        col = [q for q in Rw if q["outcome"] == "collision"]
        stat[v] = dict(n=len(Rw), true_collisions=len(col), times=sorted(round(q["time_s"], 2) for q in col),
                       t_median=float(np.median([q["time_s"] for q in col])) if col else None,
                       decoded_collisions=sum(q["decoded_collision"] for q in Rw),
                       decoded_at_start=sum(q["dec_sdf_start"] <= R for q in Rw),
                       true_also_decoded=sum(q["decoded_collision"] for q in col),
                       no_decoded=[(q["i"], round(q["dec_sdf_min"], 3)) for q in Rw if not q["decoded_collision"]],
                       true_ids=[q["i"] for q in col])
        print(key, v, stat[v])
    res[key] = dict(stats=stat, rows=rows)
# branch points must lie before the (earlier) collision
for f in sorted(glob.glob(os.path.join(OUT, "branches", "log_mppi_worst_case_task*.pkl"))):
    t = int(f[-5]); B = pickle.load(open(f, "rb"))
    tc = res["full"][f"worst_case|{t}"]["time_s"]
    print("branches task", t, "collision at", round(tc, 2), "last branch", round(B[-1]["t"], 2), "branches after the collision:", sum(b["t"] >= tc for b in B))
json.dump(res, open(os.path.join(OUT, "recount_r025.json"), "w"), indent=1)
