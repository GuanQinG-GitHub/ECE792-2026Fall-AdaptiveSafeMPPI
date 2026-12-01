"""Stage 4 / step 3: tables and maps of the forest comparison.

    python scripts/s4_step3_summary.py      -> results/stage4/step3/{summary.json, maps_eps005.png, maps_eps05.png}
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

O = os.path.join(ROOT, "results", "stage4", "step3")
VARIANTS = [("nominal", "nominal MPPI alone"), ("nominal_lrsf", "nominal MPPI + LRSF (+0.005 m)"),
            ("log_mppi", "log-MPPI alone"), ("log_mppi_lrsf", "log-MPPI + LRSF (+0.005 m)"),
            ("nominal_lrsf_eps05", "nominal MPPI + LRSF (+0.05 m)"), ("log_mppi_lrsf_eps05", "log-MPPI + LRSF (+0.05 m)")]
DIST = [("none", "no disturbance"), ("worst_case", "worst case d*")]


def load(v, d, t):
    return json.load(open(os.path.join(O, "runs", f"{v}_{d}_task{t}.json")))


def main():
    out = {}
    for v, vn in VARIANTS:
        for d, dn in DIST:
            R = [load(v, d, t) for t in range(5)]
            goal = [r for r in R if r["outcome"] == "goal"]
            med = lambda k: float(np.median([r[k] for r in R]))
            out[f"{v}|{d}"] = dict(
                name=vn, disturbance=dn, goals=len(goal), collisions=sum(r["outcome"] == "collision" for r in R),
                timeouts=sum(r["outcome"] == "timeout" for r in R), outcomes=[r["outcome"] for r in R],
                times=[round(r["time_s"], 1) for r in R], min_clearance=[round(r["min_clearance_m"], 3) for r in R],
                min_clearance_all=float(min(r["min_clearance_m"] for r in R)), V_min=[round(r["V_min"], 3) for r in R],
                filter_on_pct=[round(100 * r["filter_on_frac"], 1) for r in R], filter_on_mean=float(np.mean([100 * r["filter_on_frac"] for r in R])),
                switches=[r["filter_switches"] for r in R], time_goal_mean=float(np.mean([r["time_s"] for r in goal])) if goal else None,
                path_goal_mean=float(np.mean([r["path_length_m"] for r in goal])) if goal else None,
                speed_mean=float(np.mean([r["mean_speed"] for r in R])), final_dist=[round(r["final_dist_to_goal"], 1) for r in R],
                max_drop_V=float(max(r["max_drop_V_one_step"] for r in R)),
                ms=dict(sense=med("ms_sense_median"), ctrl=med("ms_mppi_median"), encode=med("ms_encode_median"), value=med("ms_value_median"),
                        ctrl_p95=med("ms_mppi_p95"), encode_p95=med("ms_encode_p95"), value_p95=med("ms_value_p95")),
                collision_xy=[r.get("collision_xy") for r in R])
            q = out[f"{v}|{d}"]
            q["ms"]["total"] = q["ms"]["sense"] + q["ms"]["ctrl"] + q["ms"]["encode"] + q["ms"]["value"]
            print(f"{vn:34s} {dn:15s} goal {q['goals']} coll {q['collisions']} timeout {q['timeouts']}  min clr {q['min_clearance_all']:+.3f}  "
                  f"filter {q['filter_on_mean']:5.1f}%  t_goal {q['time_goal_mean']}  ms {q['ms']['total']:.1f}")
    json.dump(out, open(os.path.join(O, "summary.json"), "w"), indent=1)

    world = World.load(os.path.join(ROOT, "worlds", "forest_seed0.json"))
    occ, ax = world.rasterize(0.05)
    ext = [ax[0] - .025, ax[-1] + .025] * 2
    C = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for fname, vs in (("maps_eps005.png", VARIANTS[:4]), ("maps_eps05.png", VARIANTS[4:])):
        fig, axs = plt.subplots(2, len(vs), figsize=(6.6 * len(vs), 13.6))
        for i, (d, dn) in enumerate(DIST):
            for j, (v, vn) in enumerate(vs):
                a = axs[i, j]
                a.imshow(occ.T, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=1.4, interpolation="nearest")
                q = out[f"{v}|{d}"]
                for t in range(5):
                    D = pickle.load(open(os.path.join(O, "logs", f"{v}_{d}_task{t}.pkl"), "rb"))
                    L, s, k = D["log"], D["summary"], D["task"]
                    S = L["states"]
                    a.plot(L["route"][:, 0], L["route"][:, 1], ":", color=C[t], lw=0.8)
                    a.plot(S[:, 0], S[:, 1], "-", color=C[t], lw=1.6, label=f"task {t}: {s['outcome']}")
                    on = L["filter_on"].astype(bool)
                    if on.any():
                        a.plot(S[on, 0], S[on, 1], ".", color="limegreen", ms=2.5)
                    a.plot(*k["start"][:2], "s", color=C[t], ms=5); a.plot(*k["goal"][:2], "*", color=C[t], ms=12, mec="k")
                    if s["outcome"] == "collision":
                        a.plot(*S[-1, :2], "rx", ms=12, mew=3)
                    elif s["outcome"] == "timeout":
                        a.plot(*S[-1, :2], "o", color=C[t], ms=9, mfc="none", mew=2)
                a.plot([], [], ".", color="limegreen", label="LRSF on")
                a.set_xlim(0, 50); a.set_ylim(0, 50); a.set_aspect("equal"); a.legend(loc="lower right", fontsize=7)
                a.set_title(f"{vn}\n{dn}: {q['goals']} goal, {q['collisions']} collision, {q['timeouts']} not arrived", fontsize=10)
        fig.suptitle("Stage 4 step 3: forest, 5 tasks (dotted = route, x = collision, o = stopped without arriving, green dots = LRSF on)", fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.975]); fig.savefig(os.path.join(O, fname), dpi=80); plt.close(fig)
        print("wrote", fname)


if __name__ == "__main__":
    main()
