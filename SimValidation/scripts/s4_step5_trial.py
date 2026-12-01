"""Stage 4 / step 5: first trial of the two margins (online obstacle thickening delta_S, threshold eps = delta_V + delta_T).

Three runs, each compared with the same task run in step 3 (thresholds +0.005 m and +0.05 m, no thickening).
    python scripts/s4_step5_trial.py    -> results/stage4/step5/{trial.png, trial.json}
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
RUNS = [("log_mppi", "worst_case", 3), ("nominal", "worst_case", 1), ("log_mppi", "none", 1)]
NAME = {"log_mppi": "log-MPPI + LRSF", "nominal": "nominal MPPI + LRSF"}
DN = {"worst_case": "worst case d*", "none": "no disturbance"}


def load(step, name):
    return pickle.load(open(os.path.join(S4, step, "logs", name + ".pkl"), "rb"))


def main():
    world = World.load(os.path.join(ROOT, "worlds", "forest_seed0.json"))
    occ, ax = world.rasterize(0.05)
    ext = [ax[0] - .025, ax[-1] + .025] * 2
    fig, axs = plt.subplots(3, 3, figsize=(21, 17), gridspec_kw=dict(width_ratios=[1, 1.25, 1.25]))
    out = []
    for row, (c, d, t) in zip(axs, RUNS):
        new = load("step5", f"{c}_lrsf_m_{d}_task{t}")
        old = {"0.005": load("step3", f"{c}_lrsf_{d}_task{t}"), "0.05": load("step3", f"{c}_lrsf_eps05_{d}_task{t}")}
        L, s, task = new["log"], new["summary"], new["task"]
        a = row[0]
        a.imshow(occ.T, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=1.4, interpolation="nearest")
        a.plot(L["route"][:, 0], L["route"][:, 1], ":", color="orange", lw=1)
        for k, col in (("0.005", "0.45"), ("0.05", "tab:brown")):
            So = old[k]["log"]["states"]; so = old[k]["summary"]
            a.plot(So[:, 0], So[:, 1], "-", color=col, lw=1.2, label=f"step 3, threshold +{k} m, no thickening: {so['outcome']} at {so['time_s']:.0f} s")
            if so["outcome"] == "collision":
                a.plot(*So[-1, :2], "x", color=col, ms=11, mew=2.5)
        S = L["states"]; on = L["filter_on"].astype(bool)
        a.plot(S[:, 0], S[:, 1], "-", color="tab:blue", lw=2, label=f"now, both margins: {s['outcome']} at {s['time_s']:.0f} s")
        a.plot(S[on, 0], S[on, 1], ".", color="limegreen", ms=3, label="LRSF on (now)")
        if s["outcome"] == "collision":
            a.plot(*S[-1, :2], "rx", ms=14, mew=3)
        elif s["outcome"] == "timeout":
            a.plot(*S[-1, :2], "o", color="tab:blue", ms=11, mfc="none", mew=2.5)
        a.plot(*task["start"][:2], "ks", ms=7); a.plot(*task["goal"][:2], "r*", ms=15)
        P = np.vstack([S[:, :2]] + [old[k]["log"]["states"][:, :2] for k in old] + [np.array(task["start"][:2])[None]])
        c0 = 0.5 * (P.min(0) + P.max(0)); h = 0.5 * np.ptp(P, axis=0).max() + 1.5
        a.set_xlim(c0[0] - h, c0[0] + h); a.set_ylim(c0[1] - h, c0[1] + h); a.set_aspect("equal"); a.legend(fontsize=7.5, loc="best")
        a.set_title(f"{NAME[c]}, {DN[d]}, task {t}", fontsize=11)
        tt = np.arange(len(L["V"])) * 0.02
        b = row[1]
        b.plot(tt, L["V"], "-", color="purple", lw=1.3, label="V at the robot (after thickening)")
        b.plot(tt + 0.02, L["clearance"], "-", color="magenta", lw=1.3, label="true SDF - 0.25 m")
        b.fill_between(tt, -1, 3, where=on, color="limegreen", alpha=0.2, step="mid", label="LRSF on")
        b.axhline(0.08, color="g", lw=1, ls=":", label="threshold +0.08 m"); b.axhline(0, color="k", lw=0.8)
        b.set_ylim(-0.15, 0.9); b.set_xlabel("time [s]"); b.set_ylabel("[m]"); b.grid(alpha=0.3); b.legend(fontsize=8, loc="upper right")
        b.set_title(f"smallest true SDF - 0.25 = {s['min_clearance_m']:+.3f} m; LRSF on {100 * s['filter_on_frac']:.0f} % of the steps, {s['filter_switches']} switches", fontsize=9.5)
        cc = row[2]
        cc.plot(tt, 100 * L["delta_S"], "-", color="darkorange", lw=1.1, label="obstacle thickening delta_S read online [cm]")
        cc.set_ylim(0, 11); cc.set_ylabel("delta_S [cm]"); cc.set_xlabel("time [s]"); cc.grid(alpha=0.3)
        c2 = cc.twinx()
        c2.plot(tt, L["controls"][:, 0], "-", color="k", lw=0.8, label="v applied [m/s]")
        c2.set_ylim(-0.05, 2.2); c2.set_yticks([0, 0.5, 1]); c2.set_ylabel("v [m/s]")
        h1, l1 = cc.get_legend_handles_labels(); h2, l2 = c2.get_legend_handles_labels(); cc.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
        cc.set_title(f"delta_S: median {100 * s['delta_S_median']:.1f} cm, 90 % below {100 * s['delta_S_p90']:.1f} cm, at the 10 cm cap in {100 * float((L['delta_S'] >= 0.0999).mean()):.0f} % of the steps", fontsize=9.5)
        m = min(len(S), 1500)
        out.append(dict(controller=c, disturbance=d, task=t, outcome=s["outcome"], time_s=s["time_s"], min_clearance=s["min_clearance_m"],
                        V_min=s["V_min"], filter_on_pct=100 * s["filter_on_frac"], switches=s["filter_switches"],
                        final_dist_to_goal=s["final_dist_to_goal"], path_m=s["path_length_m"],
                        delta_S_median_cm=100 * s["delta_S_median"], delta_S_p90_cm=100 * s["delta_S_p90"],
                        delta_S_cap_frac=float((L["delta_S"] >= 0.0999).mean()),
                        moved_last_30s=float(np.hypot(*(S[-1, :2] - S[-m, :2]))), on_last_30s=float(on[-m:].mean()),
                        t_first_filter=float(np.argmax(on) * 0.02) if on.any() else None,
                        frac_V_below_thr=float((L["V"] <= 0.08).mean()),
                        ms=dict(sense=s["ms_sense_median"], mppi=s["ms_mppi_median"], encode=s["ms_encode_median"], value=s["ms_value_median"]),
                        old={k: dict(outcome=old[k]["summary"]["outcome"], time_s=old[k]["summary"]["time_s"], min_clearance=old[k]["summary"]["min_clearance_m"],
                                     filter_on_pct=100 * old[k]["summary"]["filter_on_frac"], final_dist=old[k]["summary"]["final_dist_to_goal"]) for k in old}))
        print(json.dumps(out[-1])[:900])
    fig.suptitle("Stage 4 step 5: three trial runs with both margins (obstacle thickening read online; threshold 0.03 + 0.05 = 0.08 m)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97]); fig.savefig(os.path.join(S4, "step5", "trial.png"), dpi=80); plt.close(fig)
    json.dump(out, open(os.path.join(S4, "step5", "trial.json"), "w"), indent=1)
    print("wrote trial.png")


if __name__ == "__main__":
    main()
