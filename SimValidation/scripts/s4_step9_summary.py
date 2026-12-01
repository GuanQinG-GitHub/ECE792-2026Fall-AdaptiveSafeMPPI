"""Stage 4 / step 9: density sweep summary (minimum gap 0.75 ... 0.2 m, 3 tasks, 4 variants).

    python scripts/s4_step9_summary.py   -> results/stage4/step9/{summary.json, curves.png, maps.png, closest_case.png}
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
OUT = os.path.join(S4, "step9")
LEVELS = [(0.75, "forest_gap075_seed0", "step8/seed0"), (0.6, "forest_gap06_seed0", "step9/gap06"), (0.5, "forest_gap05_seed0", "step9/gap05"),
          (0.4, "forest_gap04_seed0", "step9/gap04"), (0.3, "forest_gap03_seed0", "step9/gap03"), (0.2, "forest_gap02_seed0", "step9/gap02")]
VARS = [("log_mppi_none", "log-MPPI, no disturbance"), ("log_mppi_worst_case", "log-MPPI, d*"),
        ("nominal_lrsf_m_worst_case", "nominal MPPI + LRSF, d*"), ("log_mppi_lrsf_m_worst_case", "log-MPPI + LRSF, d*")]
SHOW = VARS[1:]
COL = {"log_mppi_none": "0.5", "log_mppi_worst_case": "tab:orange", "nominal_lrsf_m_worst_case": "tab:red", "log_mppi_lrsf_m_worst_case": "tab:blue"}


def main():
    C = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    out = {}
    fig, axs = plt.subplots(len(LEVELS), 3, figsize=(18.6, 6.3 * len(LEVELS)))
    for r, (gap, wname, step) in enumerate(LEVELS):
        world = World.load(os.path.join(ROOT, "worlds", wname + ".json"))
        occ, ax = world.rasterize(0.05); ext = [ax[0] - .025, ax[-1] + .025] * 2
        sdf, _ = world.global_sdf(0.05)
        key = f"{gap:g}"
        out[key] = dict(gap=gap, n_obstacles=len(world.shapes), occupied=float((sdf <= 0).mean()),
                        free_but_too_narrow=float(((sdf > 0) & (sdf <= 0.25)).sum() / (sdf > 0).sum()), variants={})
        for v, vn in VARS:
            rows = []
            for t in range(3):
                D = pickle.load(open(os.path.join(S4, step, "logs", f"{v}_task{t}.pkl"), "rb")); L, s = D["log"], D["summary"]
                S = L["states"]; n = len(L["V"]); on = np.asarray(L["filter_on"]).astype(bool); V = np.asarray(L["V"]); clr = np.asarray(L["clearance"])[:n]
                rp = np.asarray(L["route_progress"], float); frac = float(rp.max() / (len(L["route"]) - 1))
                d = np.diff(np.r_[0, on.astype(int), 0]); st, en = np.where(d == 1)[0], np.where(d == -1)[0]
                dS = np.asarray(L["delta_S"]) if L.get("delta_S") is not None else np.zeros(1)
                sp = np.asarray(L["controls"])[:, 0]
                row = dict(task=t, outcome=s["outcome"], time_s=s["time_s"], route_length_m=s["route_length_m"], min_clearance=s["min_clearance_m"], V_min=s["V_min"],
                           share_V_le_0=float((V <= 0).mean()), filter_on_pct=100 * float(on.mean()), route_covered=frac, final_dist=s["final_dist_to_goal"],
                           on_longest_s=float((en - st).max() * L["dt"]) if len(st) else 0.0, delta_S_median=float(np.median(dS)), delta_S_p95=float(np.percentile(dS, 95)),
                           delta_S_at_cap_pct=100 * float((dS >= 0.0999).mean()), standing_pct=100 * float((sp < 0.05).mean()),
                           last_xy=[float(S[-1, 0]), float(S[-1, 1])], t_min_clearance=float(np.argmin(clr) * L["dt"]),
                           last_progress_t=float(np.argmax(rp) * L["dt"]))
                rows.append(row)
                if v in dict(SHOW):
                    a = axs[r, [x[0] for x in SHOW].index(v)]
                    if t == 0:
                        a.imshow(occ.T, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=1.4, interpolation="nearest")
                    a.plot(L["route"][:, 0], L["route"][:, 1], ":", color=C[t], lw=0.8)
                    lab = {"goal": "goal", "collision": "collision", "timeout": "not arrived"}[s["outcome"]]
                    a.plot(S[:, 0], S[:, 1], "-", color=C[t], lw=1.5, label=f"task {t}: {lab} at {s['time_s']:.0f} s" + ("" if s["outcome"] == "goal" else f", {100 * frac:.0f} % of route"))
                    if on.any():
                        a.plot(S[:n][on, 0], S[:n][on, 1], ".", color="limegreen", ms=2.5)
                    a.plot(*D["task"]["start"][:2], "s", color=C[t], ms=5); a.plot(*D["task"]["goal"][:2], "*", color=C[t], ms=12, mec="k")
                    if s["outcome"] == "collision":
                        a.plot(*S[-1, :2], "rx", ms=12, mew=3)
                    elif s["outcome"] != "goal":
                        a.plot(*S[-1, :2], "o", color=C[t], ms=11, mfc="none", mew=2.5)
            ng = sum(q["outcome"] == "goal" for q in rows); nc = sum(q["outcome"] == "collision" for q in rows)
            out[key]["variants"][v] = dict(name=vn, goals=ng, collisions=nc, not_arrived=3 - ng - nc, runs=rows)
            if v in dict(SHOW):
                a = axs[r, [x[0] for x in SHOW].index(v)]
                a.set_xlim(0, 50); a.set_ylim(0, 50); a.set_aspect("equal"); a.legend(loc="lower right", fontsize=7.5)
                a.set_title(f"gap {gap:g} m ({len(world.shapes)} obstacles) · {vn}: {ng} goal, {nc} collision, {3 - ng - nc} not arrived", fontsize=10)
        print(key, out[key]["n_obstacles"], "occ %.3f" % out[key]["occupied"], {v: (q["goals"], q["collisions"], q["not_arrived"]) for v, q in out[key]["variants"].items()})
    fig.suptitle("Density sweep under d*, 3 tasks per forest (x = collision, o = stopped at the time limit, green dots = LRSF on, dotted = global route)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.985]); fig.savefig(os.path.join(OUT, "maps.png"), dpi=55); plt.close(fig)
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)

    # curves against the gap
    gaps = [g for g, _, _ in LEVELS]; x = np.arange(len(gaps))
    fig, axs = plt.subplots(2, 3, figsize=(20, 10.5))
    w = 0.2
    for i, (v, vn) in enumerate(VARS):
        Q = [out[f"{g:g}"]["variants"][v] for g in gaps]; c = COL[v]; off = (i - 1.5) * w
        axs[0, 0].bar(x + off, [q["goals"] for q in Q], w, color=c, label=vn)
        axs[0, 1].bar(x + off, [q["collisions"] for q in Q], w, color=c, label=vn)
        for k, q in enumerate(Q):
            R = q["runs"]
            axs[0, 2].scatter(k + off + np.zeros(3), [u["min_clearance"] for u in R], color=c, s=40, edgecolor="k", lw=0.4, label=vn if k == 0 else None,
                              marker="o")
            axs[1, 0].scatter(k + off + np.zeros(3), [100 * u["route_covered"] for u in R], color=c, s=40, edgecolor="k", lw=0.4, label=vn if k == 0 else None)
            if "lrsf" in v:
                axs[1, 1].scatter(k + off + np.zeros(3), [u["filter_on_pct"] for u in R], color=c, s=40, edgecolor="k", lw=0.4, label=vn if k == 0 else None)
                axs[1, 2].scatter(k + off + np.zeros(3), [100 * u["delta_S_median"] for u in R], color=c, s=40, edgecolor="k", lw=0.4, label=vn + ": median" if k == 0 else None)
                axs[1, 2].scatter(k + off + np.zeros(3), [100 * u["delta_S_p95"] for u in R], color=c, s=40, marker="^", edgecolor="k", lw=0.4, label=vn + ": 95th percentile" if k == 0 else None)
        if "lrsf" in v:
            axs[1, 1].plot(x + off, [np.mean([u["filter_on_pct"] for u in q["runs"]]) for q in Q], "-", color=c, lw=1.5)
    tit = ["runs that reach the goal (of 3)", "runs that end in a collision (of 3)", "closest approach per run: smallest true SDF - 0.25 m [m]",
           "share of the global route covered per run [%]", "share of steps with the filter on per run [%] (line = mean)", "obstacle thickening read online per run [cm]"]
    for a, t in zip(axs.ravel(), tit):
        a.set_xticks(x); a.set_xticklabels([f"{g:g} m\n{out[f'{g:g}']['n_obstacles']} obst." for g in gaps]); a.set_xlabel("minimum gap between obstacles (denser to the right)")
        a.set_title(t, fontsize=10.5); a.grid(alpha=0.3, axis="y"); a.legend(fontsize=8)
    axs[0, 2].axhline(0, color="k", lw=1); axs[0, 0].set_ylim(0, 3.6); axs[0, 1].set_ylim(0, 3.6)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "curves.png"), dpi=80); plt.close(fig)
    print("wrote summary.json, maps.png, curves.png")


if __name__ == "__main__":
    main()
