"""Stage 4 / step 1: empirical check of the worst-case disturbance d* = -d_max * sign(grad V) on boundary states.

Boundary states (|V| < 1 cm, saved by s4_runs.py --save-branches while log-MPPI drives the forest) are re-started
with the saved MPPI control sequence and run for the 6 s horizon of the value function under four variants:
    log-MPPI + no disturbance | log-MPPI + empirical adversarial | log-MPPI + d* | u_safe + d*
Expected: with a non-optimal controller, d* pushes V below 0 and a collision follows within the horizon; with the
optimal (safe) control the robot survives d*.

    python scripts/s4_worst_case.py run  [--n 30]     # branch runs -> results/stage4/step1/boundary_test.{json,pkl}
    python scripts/s4_worst_case.py plot              # boundary_cases.png, boundary_stats.png
"""
import argparse
import glob
import json
import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results", "stage4", "step1")
WORLD = os.path.join(ROOT, "worlds", "forest_seed0.json")
VARIANTS = [("log_mppi", "none"), ("log_mppi", "adversarial"), ("log_mppi", "worst_case"), ("u_safe", "worst_case")]
LABEL = {("log_mppi", "none"): "log-MPPI, no disturbance", ("log_mppi", "adversarial"): "log-MPPI + empirical adversarial",
         ("log_mppi", "worst_case"): "log-MPPI + worst case d*", ("u_safe", "worst_case"): "safe control u_safe + worst case d*"}
COL = {("log_mppi", "none"): "tab:blue", ("log_mppi", "adversarial"): "tab:orange",
       ("log_mppi", "worst_case"): "tab:red", ("u_safe", "worst_case"): "tab:green"}
SIM_RADIUS, HORIZON = 0.25, 6.0


def run(n, select="spread"):
    from mppi.configs import CONFIGS, make_controller
    from mppi.sim import Disturbance, RasterSensor, run_episode
    from mppi.route import Route, global_sdf_cached
    from simenv.world import World
    from simenv.sensing import am
    from safety.value_fn import ValueFn
    from safety.lrsf import LRSF

    world = World.load(WORLD)
    tasks = json.load(open(os.path.splitext(WORLD)[0] + "_tasks.json"))["tasks"]
    B = []
    for f in sorted(glob.glob(os.path.join(OUT, "branches", "log_mppi_*.pkl"))):
        src = os.path.basename(f)[:-4]
        B += [dict(b, source=src) for b in pickle.load(open(f, "rb"))]
    B.sort(key=lambda b: (b["task"], b["source"], b["k"]))
    if select == "last":                                     # the last boundary state before each real collision
        keep = []
        for src in sorted({b["source"] for b in B}):
            summ = json.load(open(os.path.join(OUT, "runs", src + ".json")))
            if summ["outcome"] == "collision":
                last = [b for b in B if b["source"] == src][-1]
                keep.append(dict(last, t_collision_orig=summ["time_s"]))
        B = keep
        print(f"{len(B)} boundary states that preceded a collision in the full runs")
    else:
        print(f"{len(B)} boundary states saved; using {min(n, len(B))}")
        if len(B) > n:                                       # spread evenly over tasks / sources / time
            B = [B[i] for i in np.linspace(0, len(B) - 1, n).round().astype(int)]
    stem = "boundary_last" if select == "last" else "boundary_test"
    ctrl, robot, cfg = make_controller(CONFIGS["log_mppi"], seed=0)
    sensor = RasterSensor(world, WORLD)
    gsdf, gax = global_sdf_cached(world, WORLD)
    vf = ValueFn()
    always = LRSF(mode="always", u_min=cfg.u_min, u_max=cfg.u_max)
    routes = {t["id"]: Route(gsdf, gax, t["start"], t["goal"]) for t in tasks}
    rows, paths = [], []
    for i, b in enumerate(B):
        task = tasks[b["task"]]
        # V = 0 level set of the heading slice in the window sensed at the boundary state (for the plot)
        z = vf.encode(sensor(world, b["state"]))
        Vslice = am.value_on_grid(vf.net, z, n_theta=36)[:, :, 18]          # theta = 0 = robot heading
        entry = dict(i=i, task=b["task"], source=b["source"], t=b["t"], state=b["state"], V0=b["V"],
                     t_collision_orig=b.get("t_collision_orig"),
                     grad0=b["grad"], Vslice=Vslice.astype(np.float32), runs={})
        for ctl, dk in VARIANTS:
            route = routes[b["task"]]
            route._progress = b["progress"]
            log, s = run_episode(ctrl, robot, cfg, b["state"], task["goal"], world=world,
                                 disturbance=Disturbance(dk, seed=7, frame="robot"), sensor=sensor, route=route,
                                 valuefn=vf, safety_filter=always if ctl == "u_safe" else None,
                                 robot_radius=SIM_RADIUS, init_U=b["U"], max_time=HORIZON, log_every=10 ** 9)
            V = log["V"]
            u0, d0, th = log["controls"][0], log["disturbance"][0], b["state"][2]
            vel_u = np.array([u0[0] * np.cos(th), u0[0] * np.sin(th)])
            rows.append(dict(i=i, task=b["task"], controller=ctl, disturbance=dk, outcome=s["outcome"],
                             time_s=s["time_s"], min_clearance_m=s["min_clearance_m"], V0=float(V[0]),
                             V1=float(V[1]) if len(V) > 1 else None, V_min=float(V.min()),
                             V_after_1s=float(V[min(50, len(V) - 1)])))
            entry["runs"][f"{ctl}|{dk}"] = dict(states=log["states"].astype(np.float32), V=V.astype(np.float32),
                                                outcome=s["outcome"], time_s=s["time_s"], u0=u0, d0=d0,
                                                vel_u=vel_u, vel_net=vel_u + d0[:2])
        paths.append(entry)
        r = {(q["controller"], q["disturbance"]): q for q in rows[-4:]}
        print(f"[{i:2d}] task {b['task']} t={b['t']:5.1f}s V0={b['V']:+.3f} | " + " | ".join(
            f"{c[:5]}+{d[:5]}: {r[(c, d)]['outcome'][:4]} {r[(c, d)]['time_s']:.1f}s V1={r[(c, d)]['V1']:+.3f}"
            for c, d in VARIANTS), flush=True)
    stats = {}
    for ctl, dk in VARIANTS:
        R = [q for q in rows if q["controller"] == ctl and q["disturbance"] == dk]
        col = [q for q in R if q["outcome"] == "collision"]
        stats[f"{ctl}|{dk}"] = dict(
            n=len(R), collisions=len(col), collision_rate=len(col) / max(len(R), 1),
            time_to_collision_median=float(np.median([q["time_s"] for q in col])) if col else None,
            V1_below_0=sum(q["V1"] is not None and q["V1"] < 0 for q in R),
            V1_minus_V0_median=float(np.median([q["V1"] - q["V0"] for q in R if q["V1"] is not None])),
            V_after_1s_median=float(np.median([q["V_after_1s"] for q in R])),
            V_min_median=float(np.median([q["V_min"] for q in R])))
        print(f"{LABEL[(ctl, dk)]:42s} {stats[f'{ctl}|{dk}']}")
    json.dump(dict(stats=stats, rows=rows, sim_radius=SIM_RADIUS, horizon_s=HORIZON), open(os.path.join(OUT, stem + ".json"), "w"), indent=1)
    pickle.dump(paths, open(os.path.join(OUT, stem + ".pkl"), "wb"))


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from simenv.world import World
    from simenv import sensing

    world = World.load(WORLD)
    occ, ax = world.rasterize(0.02)
    ext = [ax[0] - 0.01, ax[-1] + 0.01, ax[0] - 0.01, ax[-1] + 0.01]
    paths = pickle.load(open(os.path.join(OUT, "boundary_test.pkl"), "rb"))
    res = json.load(open(os.path.join(OUT, "boundary_test.json")))
    K = "log_mppi|worst_case"
    last = pickle.load(open(os.path.join(OUT, "boundary_last.pkl"), "rb"))
    # Collision radius 0.25 m (2026-11-29): the stored paths (simulated with 0.24 m) are cut at the first step with
    # true SDF <= 0.25 m. With 0.25 m the worst-case run of task 1 collides at 13.1 s, so its last boundary state
    # is the one at t = 13.0 s (state 14 of the spread set) instead of the one at 33.8 s.
    def cut(S):
        sd = world.sdf(S[:, :2], cull_center=S[:, :2].mean(0), cull_radius=6.0)
        hit = np.nonzero(sd[1:] <= SIM_RADIUS)[0]
        return (S[:hit[0] + 2], (hit[0] + 1) * 0.02) if len(hit) else (S, None)
    sel = [p for p in last if "worst_case" in p["source"] and p["task"] != 1]
    sel += [p for p in paths if p["i"] == 14]
    sel.sort(key=lambda p: p["task"])
    FIG2 = [v for v in VARIANTS if v[1] == "worst_case"]             # only the two runs against d* are drawn
    fig, axs = plt.subplots(2, 3, figsize=(18, 15.5))
    for a in axs.ravel()[len(sel):]:
        a.axis("off")
    for a, p in zip(axs.ravel(), sel):
        s0 = p["state"]
        a.imshow(occ.T, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=1.5, interpolation="nearest")
        X, Y = np.meshgrid(sensing.AX, sensing.AX, indexing="ij")
        Pw = sensing.ego_to_world(s0, np.stack([X, Y], -1))
        a.contour(Pw[..., 0], Pw[..., 1], p["Vslice"], levels=[0.0], colors="purple", linewidths=1.6, linestyles="--")
        for (c, d) in FIG2:
            r = p["runs"][f"{c}|{d}"]
            S, tc = cut(np.vstack([s0[None, :3], r["states"]]))
            a.plot(S[:, 0], S[:, 1], "-", color=COL[(c, d)], lw=2.2 if (c, d) == ("log_mppi", "worst_case") else 1.5,
                   label=f"{LABEL[(c, d)]}: collision at {tc:.2f} s" if tc is not None
                   else f"{LABEL[(c, d)]}: no collision in 6 s")
            if tc is not None:
                a.plot(*S[-1, :2], "x", color=COL[(c, d)], ms=13, mew=3)
                a.add_patch(plt.Circle(S[-1, :2], SIM_RADIUS, fill=False, color=COL[(c, d)], lw=1, ls=":"))
        a.add_patch(plt.Circle(s0[:2], SIM_RADIUS, color="0.25", alpha=0.55, zorder=5))
        r = p["runs"][K]
        a.plot([], [], "--", color="magenta", lw=1.6, label="true SDF = 0.25 m (collision when the robot centre reaches it)")
        a.plot([], [], "--", color="purple", lw=1.6, label="V = 0 at the robot's heading (window at this state)")
        S = np.vstack([s0[None, :3], r["states"]])
        c0 = S[:, :2].mean(0) * 0.5 + s0[:2] * 0.5; h = 1.25
        gx = np.linspace(c0[0] - h, c0[0] + h, 126); gy = np.linspace(c0[1] - h, c0[1] + h, 126)
        GX, GY = np.meshgrid(gx, gy, indexing="ij")
        sd = world.sdf(np.stack([GX.ravel(), GY.ravel()], 1), cull_center=c0, cull_radius=2 * h + 3.0).reshape(GX.shape)
        a.contour(GX, GY, sd, levels=[0.25], colors="magenta", linewidths=1.6, linestyles="--")
        a.set_xlim(c0[0] - h, c0[0] + h); a.set_ylim(c0[1] - h, c0[1] + h); a.set_aspect("equal")
        a.set_title(f"from the {'worst-case' if 'worst_case' in p['source'] else 'empirical adversarial'} run of task {p['task']}, t = {p['t']:.1f} s: V = {p['V0']:+.3f} m; "
                    f"\ngrad V = ({p['grad0'][0]:+.2f}, {p['grad0'][1]:+.2f}, {p['grad0'][2]:+.2f}) in the robot frame"
                    f"\nlog-MPPI command v = {r['u0'][0]:.2f} m/s, w = {r['u0'][1]:+.2f} rad/s", fontsize=9)
        a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), fontsize=8, framealpha=0.9)
    fig.suptitle("Stage 4 step 1: the last boundary state (|V| < 1 cm) before each collision of the worst-case runs, re-run for 6 s", fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "boundary_cases.png"), dpi=95); plt.close(fig)

    # Report figures leave the empirical adversarial disturbance out (2026-11-29): neither the variant nor the
    # boundary states recorded during empirical adversarial runs are shown.
    SHOW = [v for v in VARIANTS if v[1] != "adversarial"]
    paths = [p for p in paths if "adversarial" not in p["source"]]
    keep = {p["i"] for p in paths}
    rows = [q for q in res["rows"] if q["i"] in keep]
    stat = {}
    for (c, d) in SHOW:
        R = [q for q in rows if q["controller"] == c and q["disturbance"] == d]
        col = [q for q in R if q["outcome"] == "collision"]
        stat[(c, d)] = dict(n=len(R), collisions=len(col), V1_below_0=sum(q["V1"] is not None and q["V1"] < 0 for q in R),
                            dV1_mm=1e3 * float(np.median([q["V1"] - q["V0"] for q in R if q["V1"] is not None])),
                            t_col=[q["time_s"] for q in col])
    lastr = json.load(open(os.path.join(OUT, "boundary_last.json")))["rows"]
    keep_l = {p["i"] for p in last if "worst_case" in p["source"]}
    stat_last = {}
    for (c, d) in SHOW:
        R = [q for q in lastr if q["i"] in keep_l and q["controller"] == c and q["disturbance"] == d]
        col = [q["time_s"] for q in R if q["outcome"] == "collision"]
        stat_last[(c, d)] = dict(n=len(R), collisions=len(col), t_median=float(np.median(col)) if col else None, t_col=col)
    json.dump(dict(spread={f"{c}|{d}": v for (c, d), v in stat.items()}, last={f"{c}|{d}": v for (c, d), v in stat_last.items()}),
              open(os.path.join(OUT, "boundary_report_stats.json"), "w"), indent=1)
    print("report stats:", stat, stat_last)
    fig, axs = plt.subplots(1, 3, figsize=(18, 5.2))
    t = np.arange(int(HORIZON * 50)) * 0.02
    for (c, d) in SHOW:
        M = np.full((len(paths), len(t)), np.nan)
        for j, p in enumerate(paths):
            V = p["runs"][f"{c}|{d}"]["V"]; M[j, :len(V)] = V[:len(t)]
            axs[0].plot(t[:len(V)], V[:len(t)], "-", color=COL[(c, d)], lw=0.5, alpha=0.35)
        axs[0].plot(t, np.nanmedian(M, 0), "-", color=COL[(c, d)], lw=2.6, label=LABEL[(c, d)] + " (median)")
    axs[0].axhline(0, color="k", lw=0.8); axs[0].set_xlabel("time after the boundary state [s]"); axs[0].set_ylabel("V at the robot [m]")
    axs[0].set_ylim(-0.27, 0.45); axs[0].legend(fontsize=7.5); axs[0].set_title("V along the run (lines end at a collision)")
    names = [LABEL[v].replace(" + ", "\n+ ").replace(", ", ",\n") for v in SHOW]
    rate = [100 * stat[v]["collisions"] / max(stat[v]["n"], 1) for v in SHOW]
    b = axs[1].bar(range(len(SHOW)), rate, color=[COL[v] for v in SHOW])
    for x, v in enumerate(SHOW):
        axs[1].text(x, rate[x] + 1.5, f"{stat[v]['collisions']}/{stat[v]['n']}", ha="center", fontsize=11)
    axs[1].set_xticks(range(len(SHOW))); axs[1].set_xticklabels(names, fontsize=8); axs[1].set_ylim(0, 110)
    axs[1].set_ylabel("collisions within 6 s [%]"); axs[1].set_title(f"{len(paths)} boundary states, simulated radius {SIM_RADIUS} m")
    for (c, d) in SHOW:
        tc = stat[(c, d)]["t_col"]
        if tc:
            axs[2].hist(tc, bins=np.arange(0, 6.25, 0.5), histtype="step", lw=2, color=COL[(c, d)], label=LABEL[(c, d)])
    axs[2].set_xlabel("time from the boundary state to the collision [s]"); axs[2].set_ylabel("cases"); axs[2].legend(fontsize=7.5)
    axs[2].set_title("when the collision happens")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "boundary_stats.png"), dpi=95); plt.close(fig)
    print("wrote boundary_cases.png, boundary_stats.png")


def rates(grad, u, d_max=0.1):
    """At the window origin, with d* = -d_max sign(grad V):
    actual  dV/dt = V_x v + V_theta w - d_max * sum|grad V|      (control u = (v, w))
    bound   H     = max(V_x, 0) + |V_theta| - d_max * sum|grad V|  (best control, v in [0, 1], w in [-1, 1])"""
    pen = d_max * np.abs(grad).sum(1)
    return grad[:, 0] * u[:, 0] + grad[:, 2] * u[:, 1] - pen, np.maximum(grad[:, 0], 0) + np.abs(grad[:, 2]) - pen


def nocollision(n_cases=2):
    """Figure 3: boundary states from which log-MPPI + d* does NOT collide, re-run with full logging."""
    from mppi.configs import CONFIGS, make_controller
    from mppi.sim import Disturbance, RasterSensor, run_episode
    from mppi.route import Route, global_sdf_cached
    from simenv.world import World
    from safety.value_fn import ValueFn
    from safety.lrsf import LRSF

    world = World.load(WORLD)
    tasks = json.load(open(os.path.splitext(WORLD)[0] + "_tasks.json"))["tasks"]
    B = []
    for f in sorted(glob.glob(os.path.join(OUT, "branches", "log_mppi_*.pkl"))):
        src = os.path.basename(f)[:-4]
        B += [dict(b, source=src) for b in pickle.load(open(f, "rb"))]
    B.sort(key=lambda b: (b["task"], b["source"], b["k"]))
    B = [B[i] for i in np.linspace(0, len(B) - 1, 30).round().astype(int)]        # same 30 as `run`
    paths = pickle.load(open(os.path.join(OUT, "boundary_test.pkl"), "rb"))
    cand = [p for p in paths if "adversarial" not in p["source"]
            and p["runs"]["log_mppi|worst_case"]["outcome"] == "timeout"]
    cand.sort(key=lambda p: float(p["runs"]["log_mppi|worst_case"]["V"].min()))   # deepest dip of V first
    ctrl, robot, cfg = make_controller(CONFIGS["log_mppi"], seed=0)
    sensor = RasterSensor(world, WORLD)
    gsdf, gax = global_sdf_cached(world, WORLD)
    vf = ValueFn()
    always = LRSF(mode="always", u_min=cfg.u_min, u_max=cfg.u_max)
    out = []
    for p in cand:
        b = B[p["i"]]
        assert np.allclose(b["state"], p["state"])
        if any(np.hypot(*(o["state"][:2] - b["state"][:2])) < 5.0 for o in out):
            continue                                                   # a different place in the forest
        task = tasks[b["task"]]
        entry = dict(i=p["i"], task=b["task"], source=b["source"], t=b["t"], state=b["state"], V0=b["V"],
                     grad0=b["grad"], Vslice=p["Vslice"], runs={})
        for ctl in ("log_mppi", "u_safe"):
            route = Route(gsdf, gax, task["start"], task["goal"])
            route._progress = b["progress"]
            log, s = run_episode(ctrl, robot, cfg, b["state"], task["goal"], world=world,
                                 disturbance=Disturbance("worst_case", frame="robot"), sensor=sensor, route=route,
                                 valuefn=vf, safety_filter=always if ctl == "u_safe" else None,
                                 robot_radius=SIM_RADIUS, init_U=b["U"], max_time=HORIZON, log_every=10 ** 9)
            entry["runs"][ctl] = dict(states=log["states"], V=log["V"], grad=log["grad"], u=log["controls"],
                                      clearance=log["clearance"], outcome=s["outcome"], time_s=s["time_s"])
        r = entry["runs"]["log_mppi"]
        print(f"state {p['i']}: task {b['task']} from {b['source']} t={b['t']:.1f}s  log-MPPI + d*: {r['outcome']} "
              f"V_min={r['V'].min():+.3f}  min (SDF-0.25)={r['clearance'].min() - 0.01:+.3f}", flush=True)
        if r["outcome"] == "timeout":
            out.append(entry)
        if len(out) == n_cases:
            break
    pickle.dump(out, open(os.path.join(OUT, "boundary_nocollision.pkl"), "wb"))


def plot_nocollision():
    """Figure 4: signals of the two no-collision cases (the maps are in the videos, scripts/s4_step1_case_video.py)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cases = pickle.load(open(os.path.join(OUT, "boundary_nocollision.pkl"), "rb"))
    ana = {c["i"]: c for c in pickle.load(open(os.path.join(OUT, "case_analysis.pkl"), "rb"))}
    fig, axs = plt.subplots(len(cases), 2, figsize=(17, 6.4 * len(cases)))
    axs = np.atleast_2d(axs)
    stats = []
    for n_row, (row, p) in enumerate(zip(axs, cases)):
        r, c = p["runs"]["log_mppi"], ana[p["i"]]
        t = np.arange(len(r["V"])) * 0.02
        g = r["clearance"] - 0.01                                     # true SDF - 0.25 m after each step
        b = row[0]
        b.plot(t, r["V"], "-", color="purple", lw=2, label="V at the robot (log-MPPI + d*)")
        b.plot(t, c["g_dec"], "-", color="darkorange", lw=2, label="VAE-decoded SDF - 0.25 m at the robot (log-MPPI + d*)")
        b.plot(t + 0.02, g, "-", color="magenta", lw=2, label="true SDF - 0.25 m at the robot (log-MPPI + d*)")
        rs = p["runs"]["u_safe"]
        ts = np.arange(len(rs["V"])) * 0.02
        b.plot(ts, rs["V"], "--", color="purple", lw=1.4, label="V at the robot (u_safe + d*)")
        b.plot(ts + 0.02, rs["clearance"] - 0.01, "--", color="magenta", lw=1.4, label="true SDF - 0.25 m at the robot (u_safe + d*)")
        b.axhline(0, color="k", lw=0.8)
        b.set_xlabel("time after the boundary state [s]"); b.set_ylabel("[m]"); b.legend(fontsize=8); b.grid(alpha=0.3)
        b.set_title(f"row {n_row + 1} (task {p['task']}, t = {p['t']:.1f} s): value and SDF along the run", fontsize=10)
        act, H = rates(r["grad"], r["u"])
        cc = row[1]
        cc.plot(t, act, "-", color="tab:red", lw=1.3, label="grad V . f(u_logMPPI, d*), every step")
        cc.plot(t, H, "-", color="tab:blue", lw=1.3, label="H = max_u min_d grad V . f, every step")
        on_g = r["V"] >= c["g_dec"] - 0.03                              # V on the decoded obstacle branch (V = g)
        cc.fill_between(t, -1, 1, where=on_g, color="darkorange", alpha=0.15, step="mid",
                        label="V within 3 cm of the decoded SDF - 0.25 m (branch V = g)")
        cc.axhline(0, color="k", lw=0.8); cc.set_ylim(-0.75, 0.95)
        cc.set_xlabel("time after the boundary state [s]"); cc.set_ylabel("[m/s]"); cc.legend(fontsize=8); cc.grid(alpha=0.3)
        cc.set_title(f"row {n_row + 1}: rate of change of V under d*", fontsize=10)
        stats.append(dict(i=p["i"], task=p["task"], t=p["t"], V0=float(r["V"][0]), V_min=float(r["V"].min()),
                          t_V_min=float(t[r["V"].argmin()]), g0=float(g[0]), g_min=float(g.min()),
                          frac_H_pos=float((H > 0).mean()), frac_H_pos_on_g=float((H > 0)[on_g].mean()),
                          frac_H_pos_off_g=float((H > 0)[~on_g].mean()), H_median_on_g=float(np.median(H[on_g])),
                          H_median_off_g=float(np.median(H[~on_g])), frac_on_g=float(on_g.mean()),
                          H0=float(H[0]), act0=float(act[0])))
        print(stats[-1])
    fig.suptitle("Stage 4 step 1: the two no-collision cases, signals along the log-MPPI + d* run", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97], h_pad=2.5); fig.savefig(os.path.join(OUT, "boundary_nocollision.png"), dpi=95); plt.close(fig)
    json.dump(stats, open(os.path.join(OUT, "boundary_nocollision.json"), "w"), indent=1)
    print("wrote boundary_nocollision.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "plot", "nocollision", "plot_nocollision"])
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--select", choices=["spread", "last"], default="spread")
    a = ap.parse_args()
    {"run": lambda: run(a.n, a.select), "plot": plot, "nocollision": nocollision, "plot_nocollision": plot_nocollision}[a.cmd]()
