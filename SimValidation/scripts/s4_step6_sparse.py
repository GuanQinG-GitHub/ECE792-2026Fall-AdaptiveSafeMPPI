"""Stage 4 / step 6: results on the sparse forest (both margins kept: online obstacle thickening, threshold 0.08 m).

    python scripts/s4_step6_sparse.py    -> results/stage4/step6/{summary.json, maps.png, signals.png}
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

O = os.path.join(ROOT, "results", "stage4", "step6")
VARS = [("nominal_worst_case", "nominal MPPI alone, worst case d*"), ("nominal_lrsf_m_worst_case", "nominal MPPI + LRSF with margins, worst case d*"),
        ("log_mppi_worst_case", "log-MPPI alone, worst case d*"), ("log_mppi_lrsf_m_worst_case", "log-MPPI + LRSF with margins, worst case d*"),
        ("nominal_none", "nominal MPPI alone, no disturbance"), ("log_mppi_lrsf_m_none", "log-MPPI + LRSF with margins, no disturbance")]
TASKS = [0, 1, 2]


def main():
    world = World.load(os.path.join(ROOT, "worlds", "forest_sparse_seed0.json"))
    occ, ax = world.rasterize(0.05)
    ext = [ax[0] - .025, ax[-1] + .025] * 2
    C = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    out = {}
    fig, axs = plt.subplots(3, 2, figsize=(17, 26))
    fig2, axs2 = plt.subplots(len(VARS), len(TASKS), figsize=(7 * len(TASKS), 3.5 * len(VARS)))
    for a, (v, vn), row2 in zip(axs.ravel(), VARS, axs2):
        a.imshow(occ.T, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=1.4, interpolation="nearest")
        rows = []
        for t, b in zip(TASKS, row2):
            D = pickle.load(open(os.path.join(O, "logs", f"{v}_task{t}.pkl"), "rb")); L, s, k = D["log"], D["summary"], D["task"]
            S = L["states"]; on = L["filter_on"].astype(bool)
            a.plot(L["route"][:, 0], L["route"][:, 1], ":", color=C[t], lw=0.9)
            a.plot(S[:, 0], S[:, 1], "-", color=C[t], lw=1.8, label=f"task {t}: {s['outcome']} at {s['time_s']:.0f} s")
            if on.any():
                a.plot(S[on, 0], S[on, 1], ".", color="limegreen", ms=3)
            a.plot(*k["start"][:2], "s", color=C[t], ms=6); a.plot(*k["goal"][:2], "*", color=C[t], ms=14, mec="k")
            if s["outcome"] == "collision":
                a.plot(*S[-1, :2], "rx", ms=14, mew=3)
            elif s["outcome"] == "timeout":
                a.plot(*S[-1, :2], "o", color=C[t], ms=11, mfc="none", mew=2.5)
            tt = np.arange(len(L["V"])) * 0.02
            b.plot(tt, L["V"], "-", color="purple", lw=1.1, label="V at the robot")
            b.plot(tt + 0.02, L["clearance"], "-", color="magenta", lw=1.1, label="true SDF - 0.25 m")
            b.fill_between(tt, -1, 3, where=on, color="limegreen", alpha=0.25, step="mid", label="LRSF on")
            if s.get("filter"):
                b.axhline(0.08, color="g", lw=0.9, ls=":", label="threshold +0.08 m")
            b.axhline(0, color="k", lw=0.8); b.set_ylim(-0.15, 1.6); b.grid(alpha=0.3); b.set_xlabel("time [s]")
            b.set_title(f"{vn}, task {t}: {s['outcome']} at {s['time_s']:.0f} s; smallest SDF - 0.25 = {s['min_clearance_m']:+.3f} m", fontsize=8.5)
            if t == TASKS[0]:
                b.legend(fontsize=7, loc="upper right")
            ds = L.get("delta_S", np.zeros(1))
            rows.append(dict(task=t, outcome=s["outcome"], time_s=s["time_s"], min_clearance=s["min_clearance_m"], V_min=s["V_min"],
                             filter_on_pct=100 * s["filter_on_frac"], switches=s["filter_switches"], path_m=s["path_length_m"],
                             route_m=s["route_length_m"], mean_speed=s["mean_speed"], final_dist=s["final_dist_to_goal"],
                             delta_S_median_cm=100 * float(np.median(ds)), frac_V_below_thr=float((L["V"] <= 0.08).mean()),
                             frac_V_le_0=float((L["V"] <= 0).mean()),
                             ms=dict(sense=s["ms_sense_median"], mppi=s["ms_mppi_median"], encode=s["ms_encode_median"], value=s["ms_value_median"])))
        a.plot([], [], ".", color="limegreen", label="LRSF on")
        a.set_xlim(0, 50); a.set_ylim(0, 50); a.set_aspect("equal"); a.legend(loc="lower right", fontsize=9)
        ng = sum(r["outcome"] == "goal" for r in rows); nc = sum(r["outcome"] == "collision" for r in rows)
        a.set_title(f"{vn}\n{ng} goal, {nc} collision, {len(rows) - ng - nc} not arrived", fontsize=11)
        out[v] = dict(name=vn, goals=ng, collisions=nc, not_arrived=len(rows) - ng - nc, runs=rows)
        print(vn, [(r["outcome"], round(r["time_s"], 1), round(r["min_clearance"], 3), round(r["filter_on_pct"], 1), r["switches"]) for r in rows])
    fig.suptitle("Stage 4 step 6: sparse forest, 3 tasks (dotted = route, x = collision, o = not arrived, green dots = LRSF on)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.975]); fig.savefig(os.path.join(O, "maps.png"), dpi=75); plt.close(fig)
    fig2.suptitle("Stage 4 step 6: V and true clearance along every run", fontsize=12)
    fig2.tight_layout(rect=[0, 0, 1, 0.975]); fig2.savefig(os.path.join(O, "signals.png"), dpi=75); plt.close(fig2)
    json.dump(out, open(os.path.join(O, "summary.json"), "w"), indent=1)
    print("wrote maps.png, signals.png")


if __name__ == "__main__":
    main()
