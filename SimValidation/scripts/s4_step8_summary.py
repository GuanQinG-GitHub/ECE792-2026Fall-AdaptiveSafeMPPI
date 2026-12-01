"""Stage 4 / step 8: summary of the 90-run full set (3 forests x 5 tasks x 6 variants).

    python scripts/s4_step8_summary.py   -> results/stage4/step8/{summary.json, maps_seed*.png, compare.png, timing.png, signals.png}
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

OUT = os.path.join(ROOT, "results", "stage4", "step8")
SEEDS = [0, 1, 2]
TASKS = range(5)
VARS = [("nominal_none", "nominal MPPI, no disturbance"), ("nominal_worst_case", "nominal MPPI, d*"),
        ("nominal_lrsf_m_worst_case", "nominal MPPI + LRSF, d*"),
        ("log_mppi_none", "log-MPPI, no disturbance"), ("log_mppi_worst_case", "log-MPPI, d*"),
        ("log_mppi_lrsf_m_worst_case", "log-MPPI + LRSF, d*")]
FILT = ["nominal_lrsf_m_worst_case", "log_mppi_lrsf_m_worst_case"]


def load(sd, v, t):
    return pickle.load(open(os.path.join(OUT, f"seed{sd}", "logs", f"{v}_task{t}.pkl"), "rb"))


def main():
    C = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    out = dict(variants={v: dict(name=n, per_seed={}, runs=[]) for v, n in VARS}, worlds={})
    pooled = {v: dict(V=[], clr=[], on=[], t_mppi=[], t_enc=[], t_val=[], t_sense=[], dS=[], unom=[], u=[], thin=[]) for v, _ in VARS}
    for sd in SEEDS:
        world = World.load(os.path.join(ROOT, "worlds", f"forest_gap075_seed{sd}.json"))
        occ, ax = world.rasterize(0.05)
        ext = [ax[0] - .025, ax[-1] + .025] * 2
        sdf, _ = world.global_sdf(0.05)
        out["worlds"][sd] = dict(n_obstacles=len(world.shapes), occupied=float((sdf <= 0).mean()))
        fig, axs = plt.subplots(2, 3, figsize=(19.5, 13.4))
        for i, (v, vn) in enumerate(VARS):
            a = axs[i // 3, i % 3]
            a.imshow(occ.T, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=1.4, interpolation="nearest")
            ng = nc = 0
            for t in TASKS:
                D = load(sd, v, t); L, s = D["log"], D["summary"]
                S = L["states"]; n = len(L["V"]); on = np.asarray(L["filter_on"]).astype(bool)
                ex = L.get("extras", {}) or {}
                row = dict(seed=sd, task=t, outcome=s["outcome"], time_s=s["time_s"], path_length_m=s["path_length_m"], route_length_m=s["route_length_m"],
                           mean_speed=s["mean_speed"], min_clearance=s["min_clearance_m"], V_min=s["V_min"],
                           share_V_le_0=float((np.asarray(L["V"]) <= 0).mean()), filter_on_pct=100 * float(on.mean()) if n else 0.0,
                           switches=int(np.abs(np.diff(on.astype(int))).sum()), final_dist=s["final_dist_to_goal"],
                           delta_S_median=s.get("delta_S_median"), delta_S_max=s.get("delta_S_max"),
                           ms_sense=float(np.median(L["t_sense"]) * 1e3), ms_mppi=float(np.median(L["t_mppi"]) * 1e3),
                           ms_encode=float(np.median(L["t_encode"]) * 1e3), ms_value=float(np.median(L["t_value"]) * 1e3),
                           ms_total_median=float(np.median(np.asarray(L["t_sense"]) + L["t_carrot"] + L["t_mppi"] + L["t_encode"] + L["t_value"]) * 1e3),
                           ms_total_p95=float(np.percentile(np.asarray(L["t_sense"]) + L["t_carrot"] + L["t_mppi"] + L["t_encode"] + L["t_value"], 95) * 1e3))
                un = np.asarray(L["u_nom"]); u = np.asarray(L["controls"])
                m = min(len(un), len(u), len(on))
                if on.any():
                    row["du_v_when_on"] = float(np.mean(np.abs(u[:m, 0] - un[:m, 0])[on[:m]])); row["du_w_when_on"] = float(np.mean(np.abs(u[:m, 1] - un[:m, 1])[on[:m]]))
                    # lengths of the filter-on episodes
                    d = np.diff(np.r_[0, on.astype(int), 0]); st, en = np.where(d == 1)[0], np.where(d == -1)[0]
                    row["on_episode_median_s"] = float(np.median(en - st) * L["dt"]); row["on_episode_max_s"] = float(np.max(en - st) * L["dt"]); row["on_episodes"] = int(len(st))
                out["variants"][v]["runs"].append(row)
                P = pooled[v]
                P["V"].append(np.asarray(L["V"])); P["clr"].append(np.asarray(L["clearance"])); P["on"].append(on)
                P["t_mppi"].append(np.asarray(L["t_mppi"])); P["t_enc"].append(np.asarray(L["t_encode"])); P["t_val"].append(np.asarray(L["t_value"])); P["t_sense"].append(np.asarray(L["t_sense"]))
                if "thin_worst" in ex:
                    P["thin"].append(np.asarray(ex["thin_worst"]))
                if L.get("delta_S") is not None:
                    P["dS"].append(np.asarray(L["delta_S"]))
                ng += s["outcome"] == "goal"; nc += s["outcome"] == "collision"
                a.plot(L["route"][:, 0], L["route"][:, 1], ":", color=C[t], lw=0.8)
                a.plot(S[:, 0], S[:, 1], "-", color=C[t], lw=1.6, label=f"task {t}: {s['outcome']} at {s['time_s']:.0f} s")
                if on.any():
                    a.plot(S[:n][on, 0], S[:n][on, 1], ".", color="limegreen", ms=2.5)
                a.plot(*D["task"]["start"][:2], "s", color=C[t], ms=5); a.plot(*D["task"]["goal"][:2], "*", color=C[t], ms=12, mec="k")
                if s["outcome"] == "collision":
                    a.plot(*S[-1, :2], "rx", ms=12, mew=3)
                elif s["outcome"] != "goal":
                    a.plot(*S[-1, :2], "o", color=C[t], ms=10, mfc="none", mew=2.5)
            out["variants"][v]["per_seed"][sd] = dict(goals=int(ng), collisions=int(nc), not_arrived=int(5 - ng - nc))
            a.set_xlim(0, 50); a.set_ylim(0, 50); a.set_aspect("equal"); a.legend(loc="lower right", fontsize=7.5)
            a.set_title(f"{vn}: {ng} goal, {nc} collision, {5 - ng - nc} not arrived", fontsize=11)
        fig.suptitle(f"Forest seed {sd} (minimum gap 0.75 m, {len(world.shapes)} obstacles): 5 tasks x 6 variants   (x = collision, green dots = LRSF on, dotted = global route)", fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 0.975]); fig.savefig(os.path.join(OUT, f"maps_seed{sd}.png"), dpi=60); plt.close(fig)
        print("seed", sd, {v: tuple(out["variants"][v]["per_seed"][sd].values()) for v, _ in VARS})

    # totals and pooled statistics
    for v, _ in VARS:
        R = out["variants"][v]["runs"]; P = {k: (np.concatenate(x) if len(x) else np.array([])) for k, x in pooled[v].items()}
        G = [r for r in R if r["outcome"] == "goal"]
        tot = dict(goals=len(G), collisions=sum(r["outcome"] == "collision" for r in R), runs=len(R))
        tot["not_arrived"] = tot["runs"] - tot["goals"] - tot["collisions"]
        tot["min_clearance_min"] = float(min(r["min_clearance"] for r in R)); tot["min_clearance_median"] = float(np.median([r["min_clearance"] for r in R]))
        tot["V_min_min"] = float(min(r["V_min"] for r in R)); tot["share_V_le_0_pct"] = 100 * float((P["V"] <= 0).mean())
        tot["filter_on_pct"] = 100 * float(P["on"].mean()); tot["filter_on_pct_range"] = [float(min(r["filter_on_pct"] for r in R)), float(max(r["filter_on_pct"] for r in R))]
        if G:
            tot["time_goal_mean"] = float(np.mean([r["time_s"] for r in G])); tot["speed_goal_mean"] = float(np.mean([r["mean_speed"] for r in G]))
            tot["path_over_route_mean"] = float(np.mean([r["path_length_m"] / r["route_length_m"] for r in G]))
        for k, key in (("ms_sense", "t_sense"), ("ms_mppi", "t_mppi"), ("ms_encode", "t_enc"), ("ms_value", "t_val")):
            tot[k + "_median"] = float(np.median(P[key]) * 1e3); tot[k + "_p95"] = float(np.percentile(P[key], 95) * 1e3)
        tt = P["t_sense"] + P["t_mppi"] + P["t_enc"] + P["t_val"]
        tot["ms_total_median"] = float(np.median(tt) * 1e3); tot["ms_total_p95"] = float(np.percentile(tt, 95) * 1e3); tot["ms_total_max"] = float(tt.max() * 1e3)
        if len(P["dS"]) and v in FILT:
            tot["delta_S_median"] = float(np.median(P["dS"])); tot["delta_S_p95"] = float(np.percentile(P["dS"], 95)); tot["delta_S_max"] = float(P["dS"].max())
            tot["delta_S_at_cap_pct"] = 100 * float((P["dS"] >= 0.0999).mean())
        if v in FILT:
            for k in ("du_v_when_on", "du_w_when_on", "on_episode_median_s", "on_episode_max_s", "switches"):
                tot[k + "_mean"] = float(np.mean([r[k] for r in R if k in r]))
            tot["on_episode_max_s"] = float(max(r["on_episode_max_s"] for r in R if "on_episode_max_s" in r))
        out["variants"][v]["total"] = tot
        print(v, tot["goals"], tot["collisions"], tot["not_arrived"], "minclr %.3f" % tot["min_clearance_min"], "total ms %.1f / %.1f" % (tot["ms_total_median"], tot["ms_total_p95"]))

    # same-task pairs: the two filtered variants, and each filtered variant against its controller without disturbance
    key = lambda r: (r["seed"], r["task"])
    idx = {v: {key(r): r for r in out["variants"][v]["runs"]} for v, _ in VARS}
    pairs = {}
    both = [k for k in idx[FILT[0]] if idx[FILT[0]][k]["outcome"] == "goal" and idx[FILT[1]][k]["outcome"] == "goal"]
    dt = np.array([idx[FILT[0]][k]["time_s"] - idx[FILT[1]][k]["time_s"] for k in both])
    pairs["nominal_minus_log_time_s"] = dict(n=len(both), mean=float(dt.mean()), median=float(np.median(dt)), min=float(dt.min()), max=float(dt.max()), nominal_faster=int((dt < 0).sum()))
    for f, base in ((FILT[0], "nominal_none"), (FILT[1], "log_mppi_none")):
        ks = [k for k in idx[f] if idx[f][k]["outcome"] == "goal" and idx[base][k]["outcome"] == "goal"]
        d = np.array([idx[f][k]["time_s"] / idx[base][k]["time_s"] for k in ks])
        pairs[f + "_time_ratio_vs_undisturbed"] = dict(n=len(ks), mean=float(d.mean()), min=float(d.min()), max=float(d.max()))
    out["pairs"] = pairs
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)

    # Figure: outcome bars + closest approach + time to goal
    fig, axs = plt.subplots(1, 3, figsize=(21, 6.0))
    names = ["nominal\nno dist.", "nominal\nd*", "nominal\n+ LRSF, d*", "log-MPPI\nno dist.", "log-MPPI\nd*", "log-MPPI\n+ LRSF, d*"]
    x = np.arange(6); T = [out["variants"][v]["total"] for v, _ in VARS]
    g = np.array([t["goals"] for t in T]); c = np.array([t["collisions"] for t in T]); na = np.array([t["not_arrived"] for t in T])
    axs[0].bar(x, g, color="tab:green", label="goal"); axs[0].bar(x, c, bottom=g, color="tab:red", label="collision"); axs[0].bar(x, na, bottom=g + c, color="0.6", label="not arrived")
    for i in range(6):
        axs[0].text(i, 15.25, f"{g[i]}/{c[i]}/{na[i]}", ha="center", fontsize=10)
    axs[0].set_xticks(x); axs[0].set_xticklabels(names, fontsize=9); axs[0].set_ylim(0, 17); axs[0].set_ylabel("runs (of 15)"); axs[0].legend(loc="lower left", fontsize=9)
    axs[0].set_title("outcomes over 3 forests x 5 tasks (goal / collision / not arrived)", fontsize=10)
    rng = np.random.default_rng(0)
    for i, (v, _) in enumerate(VARS):
        R = out["variants"][v]["runs"]
        mc = np.array([r["min_clearance"] for r in R]); col = ["tab:red" if r["outcome"] == "collision" else "tab:green" for r in R]
        axs[1].scatter(i + rng.uniform(-0.18, 0.18, len(R)), mc, c=col, s=34, edgecolor="k", lw=0.4)
        tg = [r["time_s"] / r["route_length_m"] for r in R if r["outcome"] == "goal"]
        if tg:
            axs[2].scatter(i + rng.uniform(-0.18, 0.18, len(tg)), tg, color="tab:green", s=34, edgecolor="k", lw=0.4)
            axs[2].plot([i - 0.28, i + 0.28], [np.mean(tg)] * 2, "k-", lw=2)
    axs[1].axhline(0, color="k", lw=1); axs[1].set_xticks(x); axs[1].set_xticklabels(names, fontsize=9); axs[1].grid(alpha=0.3, axis="y")
    axs[1].set_ylabel("closest approach: smallest true SDF - 0.25 m [m]"); axs[1].set_title("closest approach per run (red = run ended in collision)", fontsize=10)
    axs[2].set_xticks(x); axs[2].set_xticklabels(names, fontsize=9); axs[2].grid(alpha=0.3, axis="y"); axs[2].set_xlim(-0.5, 5.5)
    axs[2].set_ylabel("time to goal per metre of global route [s/m]"); axs[2].set_title("travel time of the runs that arrive (bar = mean)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "compare.png"), dpi=85); plt.close(fig)

    # Figure: timing
    fig, ax = plt.subplots(1, 1, figsize=(11, 5.2))
    parts = [("ms_sense", "sense", "0.6"), ("ms_mppi", "MPPI", "tab:blue"), ("ms_encode", "encode (VAE, with online check when filtered)", "tab:orange"), ("ms_value", "value + gradient", "tab:green")]
    bot = np.zeros(6)
    for k, lab, col in parts:
        h = np.array([t[k + "_median"] for t in T]); ax.bar(x, h, bottom=bot, color=col, label=lab); bot += h
    ax.plot(x, [t["ms_total_p95"] for t in T], "kv", ms=9, label="95th percentile of the step total")
    ax.axhline(50, color="r", ls="--", lw=1); ax.text(5.45, 50.8, "50 ms = one control period at 20 Hz", ha="right", color="r", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=9); ax.set_ylabel("time per control step [ms]"); ax.set_ylim(0, 56); ax.legend(fontsize=9, loc="upper left"); ax.grid(alpha=0.3, axis="y")
    ax.set_title("median time of each piece per control step, pooled over 15 runs per variant", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "timing.png"), dpi=85); plt.close(fig)

    # Figure: distributions of V and clearance, filter-on share per run
    fig, axs = plt.subplots(1, 3, figsize=(21, 5.8))
    cols = {"nominal_worst_case": ("tab:red", "--"), "nominal_lrsf_m_worst_case": ("tab:red", "-"), "log_mppi_worst_case": ("tab:blue", "--"), "log_mppi_lrsf_m_worst_case": ("tab:blue", "-")}
    xs = np.linspace(-0.15, 1.0, 500)
    for v, vn in VARS:
        if v not in cols:
            continue
        V = np.concatenate(pooled[v]["V"]); cl = np.concatenate(pooled[v]["clr"]); col, ls = cols[v]
        axs[0].plot(xs, [100 * (V <= q).mean() for q in xs], ls, color=col, lw=2, label=f"{vn}: V <= 0 in {100 * (V <= 0).mean():.2f} % of steps")
        axs[1].plot(xs, [100 * (cl <= q).mean() for q in xs], ls, color=col, lw=2, label=f"{vn}: median {np.median(cl):.2f} m")
    axs[0].axvline(0, color="k", lw=0.8); axs[0].axvline(0.08, color="g", lw=0.8, ls=":"); axs[0].set_xlim(-0.15, 0.6); axs[0].set_ylim(0, 40); axs[0].grid(alpha=0.3); axs[0].legend(fontsize=8.5)
    axs[0].set_xlabel("V at the robot [m] (thickened V in the filtered runs; green dotted = threshold 0.08)"); axs[0].set_ylabel("share of steps at or below [%]"); axs[0].set_title("how low does V get under d*?", fontsize=10)
    axs[1].axvline(0, color="k", lw=0.8); axs[1].set_xlim(-0.02, 1.0); axs[1].set_ylim(0, 100); axs[1].grid(alpha=0.3); axs[1].legend(fontsize=8.5)
    axs[1].set_xlabel("true SDF - 0.25 m at the robot [m]"); axs[1].set_ylabel("share of steps at or below [%]"); axs[1].set_title("clearance the robot drives with under d*", fontsize=10)
    for i, v in enumerate(FILT):
        R = out["variants"][v]["runs"]
        for sd in SEEDS:
            y = [r["filter_on_pct"] for r in R if r["seed"] == sd]
            axs[2].scatter(i + (sd - 1) * 0.18 + np.zeros(len(y)), y, s=44, color=C[sd], edgecolor="k", lw=0.4, label=f"forest seed {sd}" if i == 0 else None)
        axs[2].plot([i - 0.32, i + 0.32], [np.mean([r["filter_on_pct"] for r in R])] * 2, "k-", lw=2)
    axs[2].set_xticks([0, 1]); axs[2].set_xticklabels(["nominal MPPI + LRSF, d*", "log-MPPI + LRSF, d*"]); axs[2].set_xlim(-0.6, 1.6); axs[2].set_ylim(0, None); axs[2].grid(alpha=0.3, axis="y"); axs[2].legend(fontsize=9)
    axs[2].set_ylabel("share of steps with the filter on [%]"); axs[2].set_title("how much the filter intervenes, per run (bar = mean of 15)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "signals.png"), dpi=85); plt.close(fig)
    print(json.dumps(pairs, indent=1))
    print("wrote summary.json, maps_seed*.png, compare.png, timing.png, signals.png")


if __name__ == "__main__":
    main()
