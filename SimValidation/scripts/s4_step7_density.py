"""Stage 4 / step 7: density scan and the check of why log-MPPI + d* does not collide on the sparse forest.

    python scripts/s4_step7_density.py   -> results/stage4/step7/{summary.json, maps.png, why_no_collision.png}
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

S4 = os.path.join(ROOT, "results", "stage4")
OUT = os.path.join(S4, "step7"); os.makedirs(OUT, exist_ok=True)
WORLDS = [("gap075", "forest_gap075_seed0", "step7_gap075", 0.75), ("gap10", "forest_gap10_seed0", "step7_gap10", 1.0),
          ("gap15", "forest_gap15_seed0", "step7_gap15", 1.5), ("gap20", "forest_sparse_seed0", "step6", 2.0)]
VARS = [("nominal_none", "nominal MPPI alone, no disturbance"), ("nominal_worst_case", "nominal MPPI alone, d*"),
        ("log_mppi_worst_case", "log-MPPI alone, d*"), ("nominal_lrsf_m_worst_case", "nominal MPPI + LRSF, d*"),
        ("log_mppi_lrsf_m_worst_case", "log-MPPI + LRSF, d*")]
SHOW = ["nominal_worst_case", "log_mppi_worst_case", "nominal_lrsf_m_worst_case", "log_mppi_lrsf_m_worst_case"]


def main():
    out = {}
    C = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, axs = plt.subplots(len(WORLDS), len(SHOW), figsize=(6.2 * len(SHOW), 6.4 * len(WORLDS)))
    for r, (key, wname, step, gap) in enumerate(WORLDS):
        world = World.load(os.path.join(ROOT, "worlds", wname + ".json"))
        occ, ax = world.rasterize(0.05)
        ext = [ax[0] - .025, ax[-1] + .025] * 2
        sdf, _ = world.global_sdf(0.05)
        out[key] = dict(gap=gap, n_obstacles=len(world.shapes), occupied=float((sdf <= 0).mean()),
                        free_clear_ge_05=float(((sdf[sdf > 0] - 0.25) >= 0.5).mean()), variants={})
        for v, vn in VARS:
            rows = []
            for t in range(3):
                f = os.path.join(S4, step, "logs", f"{v}_task{t}.pkl")
                if not os.path.exists(f):
                    continue
                D = pickle.load(open(f, "rb")); L, s = D["log"], D["summary"]
                rows.append(dict(task=t, outcome=s["outcome"], time_s=s["time_s"], min_clearance=s["min_clearance_m"], V_min=s["V_min"],
                                 filter_on_pct=100 * s["filter_on_frac"], switches=s["filter_switches"], share_V_le_0=float((L["V"] <= 0).mean()),
                                 final_dist=s["final_dist_to_goal"], route_min_clear=float(np.min(world.sdf(L["route"], cull_center=np.array([25., 25.]), cull_radius=60.)) - 0.25),
                                 median_clear=float(np.median(L["clearance"]))))
                if v in SHOW:
                    a = axs[r, SHOW.index(v)]
                    if t == 0:
                        a.imshow(occ.T, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=1.4, interpolation="nearest")
                    S = L["states"]; on = L["filter_on"].astype(bool)
                    a.plot(L["route"][:, 0], L["route"][:, 1], ":", color=C[t], lw=0.8)
                    a.plot(S[:, 0], S[:, 1], "-", color=C[t], lw=1.6, label=f"task {t}: {s['outcome']} at {s['time_s']:.0f} s")
                    if on.any():
                        a.plot(S[on, 0], S[on, 1], ".", color="limegreen", ms=2.5)
                    a.plot(*D["task"]["start"][:2], "s", color=C[t], ms=5); a.plot(*D["task"]["goal"][:2], "*", color=C[t], ms=12, mec="k")
                    if s["outcome"] == "collision":
                        a.plot(*S[-1, :2], "rx", ms=12, mew=3)
                    elif s["outcome"] == "timeout":
                        a.plot(*S[-1, :2], "o", color=C[t], ms=10, mfc="none", mew=2.5)
            ng = sum(q["outcome"] == "goal" for q in rows); nc = sum(q["outcome"] == "collision" for q in rows)
            out[key]["variants"][v] = dict(name=vn, goals=ng, collisions=nc, not_arrived=len(rows) - ng - nc, runs=rows)
            if v in SHOW:
                a = axs[r, SHOW.index(v)]
                a.set_xlim(0, 50); a.set_ylim(0, 50); a.set_aspect("equal"); a.legend(loc="lower right", fontsize=7.5)
                a.set_title(f"minimum gap {gap} m ({len(world.shapes)} obstacles)\n{vn}: {ng} goal, {nc} collision, {len(rows) - ng - nc} not arrived", fontsize=10)
        print(key, {v: (q["goals"], q["collisions"], q["not_arrived"]) for v, q in out[key]["variants"].items()})
    fig.suptitle("Stage 4 step 7: density scan under the worst-case disturbance, 3 tasks per forest (x = collision, o = not arrived, green dots = LRSF on)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.98]); fig.savefig(os.path.join(OUT, "maps.png"), dpi=62); plt.close(fig)
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)

    # why log-MPPI + d* does not collide on the sparse forest
    fig, axs = plt.subplots(1, 3, figsize=(21, 6.2))
    sets = [("dense forest (minimum gap 0.15 m), 5 tasks", "step3", "log_mppi_worst_case", range(5), "tab:red"),
            ("sparse forest (minimum gap 2.0 m), 3 tasks", "step6", "log_mppi_worst_case", range(3), "tab:blue")]
    xs = np.linspace(-0.2, 1.0, 400)
    for name, step, v, tasks, col in sets:
        V = np.concatenate([pickle.load(open(os.path.join(S4, step, "logs", f"{v}_task{t}.pkl"), "rb"))["log"]["V"] for t in tasks])
        g = np.concatenate([pickle.load(open(os.path.join(S4, step, "logs", f"{v}_task{t}.pkl"), "rb"))["log"]["clearance"] for t in tasks])
        axs[0].plot(xs, [100 * (V <= x).mean() for x in xs], "-", color=col, lw=2.2, label=f"{name}: V <= 0 in {100 * (V <= 0).mean():.2f} % of the steps")
        axs[1].plot(xs, [100 * (g <= x).mean() for x in xs], "-", color=col, lw=2.2, label=f"{name}: median {np.median(g):.2f} m")
    axs[0].axvline(0, color="k", lw=0.8); axs[0].set_xlim(-0.2, 0.6); axs[0].set_ylim(0, 60); axs[0].grid(alpha=0.3); axs[0].legend(fontsize=9)
    axs[0].set_xlabel("V at the robot [m]"); axs[0].set_ylabel("share of steps at or below [%]"); axs[0].set_title("log-MPPI alone under d*: how often is the robot in the unsafe set?", fontsize=10)
    axs[1].axvline(0, color="k", lw=0.8); axs[1].set_xlim(-0.05, 1.0); axs[1].set_ylim(0, 100); axs[1].grid(alpha=0.3); axs[1].legend(fontsize=9)
    axs[1].set_xlabel("true SDF - 0.25 m at the robot [m]"); axs[1].set_ylabel("share of steps at or below [%]"); axs[1].set_title("same runs: clearance the robot drives with", fontsize=10)
    lab, a0, a1 = [], [], []
    for name, pairs in (("dense", [("step3", "log_mppi_none", "log_mppi_worst_case", t) for t in range(5)]),
                        ("sparse", [("step6", "log_mppi_lrsf_m_none", "log_mppi_worst_case", t) for t in range(3)])):
        for step, vn, vd, t in pairs:
            a0.append(json.load(open(os.path.join(S4, step, "runs", f"{vn}_task{t}.json")))["min_clearance_m"])
            a1.append(json.load(open(os.path.join(S4, step, "runs", f"{vd}_task{t}.json")))["min_clearance_m"]); lab.append(f"{name}\ntask {t}")
    x = np.arange(len(lab))
    axs[2].bar(x - 0.2, a0, 0.4, color="0.6", label="log-MPPI, no disturbance"); axs[2].bar(x + 0.2, np.maximum(a1, 0), 0.4, color="tab:orange", label="log-MPPI + d*")
    for i, v in enumerate(a1):
        if v <= 0:
            axs[2].plot(i + 0.2, 0.012, "rx", ms=12, mew=3)
    axs[2].set_xticks(x); axs[2].set_xticklabels(lab, fontsize=8); axs[2].set_ylabel("closest approach: smallest true SDF - 0.25 m [m]"); axs[2].grid(alpha=0.3, axis="y")
    axs[2].legend(fontsize=9); axs[2].set_title("closest approach per run (x = collision)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "why_no_collision.png"), dpi=85); plt.close(fig)
    json.dump(dict(labels=lab, closest_none=a0, closest_dstar=a1), open(os.path.join(OUT, "why_no_collision.json"), "w"), indent=1)
    print("wrote maps.png, why_no_collision.png")


if __name__ == "__main__":
    main()
