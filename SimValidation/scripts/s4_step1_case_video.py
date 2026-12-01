"""Stage 4 / step 1: look inside the boundary cases of Figure 3 (log-MPPI + d*, no collision).

For each case (results/stage4/step1/boundary_nocollision.pkl):
  analyse : along the logged run, re-sense the window at every step and split the change of V at the robot into
              A = motion of the robot inside the current window          V(x_{t+1} in window t) - V(origin, window t)
              B = replacing window t by the re-sensed window t+1         V(origin, window t+1) - V(x_{t+1} in window t)
            and evaluate the value function of the FIRST window (kept fixed) along the same path.
            Also runs a second experiment where the window stays fixed in the loop (V, grad V and d* all from the
            first window).
  video   : mp4 with the moving robot, the re-sensed window and its V = 0 line (left), the fixed first window and
            its V = 0 line at the robot's current heading (middle), and the signals over time (right).

    python scripts/s4_step1_case_video.py analyse
    python scripts/s4_step1_case_video.py video
"""
import json
import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results", "stage4", "step1")
WORLD = os.path.join(ROOT, "worlds", "forest_seed0.json")
DT, R_SIM, EVERY = 0.02, 0.25, 5      # R_SIM: collision radius (0.25 m since 2026-11-29)
R_LOG = 0.24                          # radius the stored step 1 runs were simulated and logged with


def rel_pose(a, b):
    """Pose b in the frame of pose a."""
    from simenv import sensing
    xy = sensing.world_to_ego(a, np.asarray(b[:2], float))
    th = b[2] - a[2]
    return np.array([xy[0], xy[1], np.arctan2(np.sin(th), np.cos(th))], np.float32)


def slice_states(theta):
    from simenv import sensing
    X, Y = np.meshgrid(sensing.AX, sensing.AX, indexing="ij")
    return np.stack([X.ravel(), Y.ravel(), np.full(X.size, theta)], 1).astype(np.float32)


LABEL = {"log_mppi": "log-MPPI + d*", "u_safe": "u_safe + d*"}
PCOL = {"log_mppi": "tab:red", "u_safe": "tab:green"}


def prepare_usafe():
    """Re-run (deterministic) the u_safe + d* runs of Table 4 that hit the decoded SDF, with full logging."""
    from mppi.configs import CONFIGS, make_controller
    from mppi.sim import Disturbance, RasterSensor, run_episode
    from mppi.route import Route, global_sdf_cached
    from simenv.world import World
    from safety.value_fn import ValueFn
    from safety.lrsf import LRSF
    import glob
    world = World.load(WORLD)
    tasks = json.load(open(os.path.splitext(WORLD)[0] + "_tasks.json"))["tasks"]
    rows = json.load(open(os.path.join(OUT, "decoded_collisions.json")))["boundary_test"]["rows"]
    hit = sorted(q["i"] for q in rows if q["variant"] == "u_safe|worst_case" and q["t_dec_024"] is not None)
    paths = {p["i"]: p for p in pickle.load(open(os.path.join(OUT, "boundary_test.pkl"), "rb"))}
    branches = {}
    for f in glob.glob(os.path.join(OUT, "branches", "log_mppi_*.pkl")):
        for b in pickle.load(open(f, "rb")):
            branches[(os.path.basename(f)[:-4], round(b["t"], 2))] = b
    ctrl, robot, cfg = make_controller(CONFIGS["log_mppi"], seed=0)
    sensor = RasterSensor(world, WORLD); gsdf, gax = global_sdf_cached(world, WORLD); vf = ValueFn()
    always = LRSF(mode="always", u_min=cfg.u_min, u_max=cfg.u_max)
    out = []
    for i in hit:
        p = paths[i]; b = branches[(p["source"], round(p["t"], 2))]; task = tasks[p["task"]]
        route = Route(gsdf, gax, task["start"], task["goal"]); route._progress = b["progress"]
        log, sm = run_episode(ctrl, robot, cfg, p["state"], task["goal"], world=world,
                              disturbance=Disturbance("worst_case", frame="robot"), sensor=sensor, route=route,
                              valuefn=vf, safety_filter=always, robot_radius=R_LOG, init_U=b["U"], max_time=6.0, log_every=10 ** 9)
        old = p["runs"]["u_safe|worst_case"]
        print(f"state {i}: task {p['task']} t={p['t']:.1f}s from {p['source']}: {sm['outcome']} "
              f"max |path difference to the stored run| = {np.abs(log['states'][:len(old['states'])] - old['states'][:len(log['states'])]).max():.4f} m")
        out.append(dict(i=i, task=p["task"], source=p["source"], t=p["t"], state=p["state"], V0=p["V0"],
                        runs={"u_safe": dict(states=log["states"], V=log["V"], grad=log["grad"], u=log["controls"],
                                             clearance=log["clearance"], outcome=sm["outcome"], time_s=sm["time_s"])}))
    pickle.dump(out, open(os.path.join(OUT, "boundary_usafe.pkl"), "wb"))


def prepare_survivors():
    """The stored log-MPPI + d* runs of Table 4 that never reach decoded SDF <= 0.24 m (log-MPPI is stochastic, so
    the stored paths are analysed as they are; controls and gradients are reconstructed in `analyse`)."""
    rows = json.load(open(os.path.join(OUT, "decoded_collisions.json")))["boundary_test"]["rows"]
    keep = sorted(q["i"] for q in rows if q["variant"] == "log_mppi|worst_case" and q["t_dec_024"] is None)
    paths = {p["i"]: p for p in pickle.load(open(os.path.join(OUT, "boundary_test.pkl"), "rb"))}
    out = []
    for i in keep:
        p = paths[i]; r = p["runs"]["log_mppi|worst_case"]
        out.append(dict(i=i, task=p["task"], source=p["source"], t=p["t"], state=p["state"], V0=p["V0"],
                        runs={"log_mppi": dict(states=r["states"].astype(float), V=r["V"].astype(float),
                                               outcome=r["outcome"], time_s=r["time_s"])}))
        print("state", i, "task", p["task"], "t", p["t"], p["source"], r["outcome"])
    pickle.dump(out, open(os.path.join(OUT, "boundary_survivors.pkl"), "wb"))


def analyse(src="boundary_nocollision", key="log_mppi", dst="case_analysis", exp2="1"):
    import torch
    from mppi.configs import CONFIGS, make_controller
    from mppi.sim import Disturbance, RasterSensor, run_episode
    from mppi.route import Route, global_sdf_cached
    from simenv.world import World
    from safety.value_fn import ValueFn, FrozenValueFn
    from simenv.sensing import am

    world = World.load(WORLD)
    tasks = json.load(open(os.path.splitext(WORLD)[0] + "_tasks.json"))["tasks"]
    sensor = RasterSensor(world, WORLD)
    vf = ValueFn()
    from safety.lrsf import LRSF
    cases = pickle.load(open(os.path.join(OUT, src + ".pkl"), "rb"))
    branches = {}
    import glob
    for f in glob.glob(os.path.join(OUT, "branches", "log_mppi_*.pkl")):
        for b in pickle.load(open(f, "rb")):
            branches[(os.path.basename(f)[:-4], b["k"])] = b
    ctrl, robot, cfg = make_controller(CONFIGS["log_mppi"], seed=0)
    gsdf, gax = global_sdf_cached(world, WORLD)
    out, summary = [], []
    for ci, p in enumerate(cases):
        r = p["runs"][key]
        S = np.vstack([p["state"][None, :3], r["states"]])            # S[t] = pose before step t
        n = len(r["V"])
        z0 = vf.encode(sensor(world, S[0]))
        Vre, A, B, Vfz, inside, frames = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n, bool), []
        G0 = np.zeros((n, 3))                                          # grad V at the robot, re-sensed window
        gdec = np.zeros(n)                                             # VAE-decoded SDF - 0.25 m at the robot
        dec0 = am.decode_latent(vf.vae, z0)[0].cpu().numpy()
        z_next = z0
        for t in range(n):
            z = z_next
            nxt = rel_pose(S[t], S[t + 1])
            v2, g2 = vf.query(z, np.stack([np.zeros(3, np.float32), nxt]))
            G0[t] = g2[0]
            z_next = vf.encode(sensor(world, S[t + 1]))
            v_new, _ = vf.query(z_next, np.zeros((1, 3), np.float32))
            Vre[t], A[t], B[t] = v2[0], v2[1] - v2[0], v_new[0] - v2[1]
            dec = am.decode_latent(vf.vae, z)[0].cpu().numpy()
            gdec[t] = dec[49:51, 49:51].mean() - 0.25
            rf = rel_pose(S[0], S[t])
            Vfz[t] = vf.query(z0, rf[None])[0][0]
            inside[t] = bool(np.all(np.abs(rf[:2]) < 2.5))
            if t % EVERY == 0:
                with torch.no_grad():
                    dev = next(vf.net.parameters()).device
                    cur = vf.net(torch.as_tensor(slice_states(0.0), device=dev), z.expand(10000, -1)).cpu().numpy().reshape(100, 100)
                    fz = vf.net(torch.as_tensor(slice_states(float(rf[2])), device=dev), z0.expand(10000, -1)).cpu().numpy().reshape(100, 100)
                frames.append(dict(t=t * DT, k=t, pose=S[t].copy(), V_cur=cur.astype(np.float32), V_frozen=fz.astype(np.float32),
                                   dec=dec.astype(np.float32)))
        assert np.abs(Vre - r["V"]).max() < 2e-3, np.abs(Vre - r["V"]).max()
        if "grad" not in r:                                            # stored run: rebuild what was not saved
            from safety.value_fn import robot_to_world, worst_case_d
            r["grad"] = G0
            U = np.zeros((n, 2))
            for t in range(n):
                d = robot_to_world(worst_case_d(G0[t], (0.1, 0.1, 0.1)), S[t, 2])
                vel = (S[t + 1, :2] - S[t, :2]) / DT - d[:2]
                dth = np.arctan2(np.sin(S[t + 1, 2] - S[t, 2]), np.cos(S[t + 1, 2] - S[t, 2]))
                U[t] = [vel[0] * np.cos(S[t, 2]) + vel[1] * np.sin(S[t, 2]), dth / DT - d[2]]
            r["u"] = U
            r["clearance"] = np.array([float(world.sdf(q[None, :2], cull_center=q[:2], cull_radius=3.0)[0]) - R_LOG for q in S[1:]])
        g = r["clearance"] - 0.01
        if exp2 == "1":
            # experiment 2: the window stays fixed in the loop (V, grad V and d* from the first window)
            b = branches[(p["source"], int(round(p["t"] / DT)))]
            task = tasks[p["task"]]
            route = Route(gsdf, gax, task["start"], task["goal"]); route._progress = b["progress"]
            fvf = FrozenValueFn(vf, sensor(world, S[0]), S[0])
            tr = []
            log2, s2 = run_episode(ctrl, robot, cfg, p["state"], task["goal"], world=world,
                                   disturbance=Disturbance("worst_case", frame="robot"), sensor=sensor, route=route,
                                   valuefn=fvf, robot_radius=R_LOG, init_U=b["U"], max_time=6.0, log_every=10 ** 9,
                                   safety_filter=LRSF(mode="always", u_min=cfg.u_min, u_max=cfg.u_max) if key == "u_safe" else None,
                                   on_step=lambda k, st, vi, c_, r_: tr.append((vi["inside"], vi["rel"].copy())))
            ins2 = np.array([q[0] for q in tr])
            n_in = int(np.argmin(ins2)) if not ins2.all() else len(ins2)       # steps before leaving the window
            V2 = log2["V"]
        else:
            class _N:                                                 # no fixed-window experiment for stored runs
                pass
            log2 = dict(states=S[1:2], V=Vre[:2], clearance=r["clearance"][:2], controls=r["u"][:2]); s2 = dict(outcome="not run", time_s=0.0)
            n_in, V2 = 2, Vre[:2]
        entry = dict(i=p["i"], task=p["task"], t=p["t"], source=p["source"], S=S, V=Vre, A=A, B=B, V_frozen=Vfz,
                     inside=inside, g=g, g_dec=gdec, dec0=dec0.astype(np.float32), frames=frames, key=key, u=r["u"], grad=r["grad"], pose0=S[0],
                     exp2=dict(states=np.vstack([p["state"][None, :3], log2["states"]]), V=V2, g=log2["clearance"] - 0.01,
                               n_inside=n_in, outcome=s2["outcome"], time_s=s2["time_s"], u=log2["controls"]))
        out.append(entry)
        gt = np.concatenate([[np.nan], g[:-1]])                        # true SDF - 0.25 at S[t]
        rising = np.gradient(np.convolve(Vre, np.ones(15) / 15, "same")) > 0
        hitk = int(np.argmax(gdec <= 0.0)) if (gdec <= 0.0).any() else None   # first decoded contact (r = 0.24 m)
        kmin = int(np.argmin(gdec))
        pen = 0.1 * np.abs(r["grad"]).sum(1)
        Hh = np.maximum(r["grad"][:, 0], 0) + np.abs(r["grad"][:, 2]) - pen
        act = r["grad"][:, 0] * r["u"][:, 0] + r["grad"][:, 2] * r["u"][:, 1] - pen
        k1 = int(np.argmin(Vre[:100]))                                 # the dip in the first 2 s
        k2 = min(n - 1, k1 + int(round(1.0 / DT)))
        inc2 = np.diff(V2[:n_in])
        summ = dict(case=ci + 1, i=p["i"], t_dip=k1 * DT, V_start=float(Vre[0]), V_dip=float(Vre[k1]),
                    drop=dict(dV=float(Vre[k1] - Vre[0]), A=float(A[:k1].sum()), B=float(B[:k1].sum())),
                    rise_1s=dict(t0=k1 * DT, t1=k2 * DT, dV=float(Vre[k2] - Vre[k1]), A=float(A[k1:k2].sum()), B=float(B[k1:k2].sum())),
                    whole=dict(dV=float(Vre[-1] - Vre[0]), A=float(A[:-1].sum()), B=float(B[:-1].sum()),
                               A_pos=float(A[A > 0].sum()), A_neg=float(A[A < 0].sum()), B_pos=float(B[B > 0].sum()), B_neg=float(B[B < 0].sum())),
                    dec_contact=None if hitk is None else dict(
                        t=hitk * DT, V=float(Vre[hitk]), g_dec=float(gdec[hitk]), g_true=float(gt[hitk]) if hitk > 0 else float(gdec[0] * 0 + (p["runs"][key]["clearance"][0] - 0.01)),
                        dV=float(Vre[hitk] - Vre[0]), A=float(A[:hitk].sum()), B=float(B[:hitk].sum()),
                        d_g_dec=float(gdec[hitk] - gdec[0]), d_g_true=float((gt[hitk] if hitk > 0 else np.nan) - (p["runs"][key]["clearance"][0] - 0.01)),
                        steps_below=int((gdec <= 0.0).sum()), t_below=float((gdec <= 0.0).sum() * DT)),
                    at_g_dec_min=dict(t=kmin * DT, g_dec=float(gdec[kmin]), V=float(Vre[kmin]), g_true=float(gt[kmin]) if kmin > 0 else None,
                                      u=[float(x) for x in r["u"][kmin]], grad=[float(x) for x in r["grad"][kmin]]),
                    control=dict(v_mean=float(r["u"][:, 0].mean()), frac_v_full=float((r["u"][:, 0] > 0.5).mean()),
                                 w_switches=int((np.diff(np.sign(r["u"][:, 1])) != 0).sum()),
                                 v_switches=int((np.diff((r["u"][:, 0] > 0.5).astype(int)) != 0).sum()),
                                 H_median=float(np.median(Hh)), frac_H_neg=float((Hh < -0.02).mean()),
                                 max_abs_act_minus_H=float(np.abs(act - Hh).max())),
                    run=dict(outcome=r["outcome"], time_s=r["time_s"]),
                    to_g_dec_min=dict(dV=float(Vre[kmin] - Vre[0]), A=float(A[:kmin].sum()), B=float(B[:kmin].sum())),
                    V_min=dict(t=float(np.argmin(Vre) * DT), V=float(Vre.min()), g_dec=float(gdec[np.argmin(Vre)]),
                               g_true=float(gt[np.argmin(Vre)]) if np.argmin(Vre) > 0 else None,
                               dV=float(Vre.min() - Vre[0]), A=float(A[:np.argmin(Vre)].sum()), B=float(B[:np.argmin(Vre)].sum()),
                               rise_next_1s=float(Vre[min(n - 1, np.argmin(Vre) + 50)] - Vre.min()),
                               A_next_1s=float(A[np.argmin(Vre):np.argmin(Vre) + 50].sum()), B_next_1s=float(B[np.argmin(Vre):np.argmin(Vre) + 50].sum())),
                    subopt=dict(mean_H_minus_act=float((Hh - act).mean()), mean_H_minus_act_first_1s=float((Hh - act)[:50].mean()),
                                frac_act_neg=float((act < -0.02).mean()), v_mean=float(r["u"][:, 0].mean())),
                    whole_AB=dict(dV=float(Vre[-1] - Vre[0]), A=float(A[:-1].sum()), B=float(B[:-1].sum())),
                    decoded=dict(g_dec_start=float(gdec[0]), g_true_start=float(p["runs"][key]["clearance"][0] - 0.01),
                                 g_dec_at_dip=float(gdec[k1]), g_true_at_dip=float(gt[k1]) if k1 > 0 else None,
                                 g_dec_min=float(gdec.min()), g_true_min=float(g.min()),
                                 mean_g_dec_minus_g_true=float(np.nanmean(gdec - gt)), min_g_dec_minus_g_true=float(np.nanmin(gdec - gt)),
                                 corr_V_g_dec=float(np.corrcoef(Vre, gdec)[0, 1]),
                                 rising_share=float(rising.mean()),
                                 rising_median_gdec_minus_V=float(np.median((gdec - Vre)[rising])),
                                 rising_share_V_within_3cm_of_gdec=float((Vre >= gdec - 0.03)[rising].mean()),
                                 falling_median_gdec_minus_V=float(np.median((gdec - Vre)[~rising]))),
                    frozen_same_path=dict(V_at_dip=float(Vfz[k1]), V_min=float(Vfz[inside].min()), V_max_after_dip=float(Vfz[k1:][inside[k1:]].max()),
                                          t_leave_window=float(np.argmin(inside) * DT) if not inside.all() else None,
                                          g_at_dip=float(g[k1])),
                    exp2_frozen_loop=dict(outcome=s2["outcome"], time_s=s2["time_s"], t_leave_window=n_in * DT,
                                          V_start=float(V2[0]), V_min_inside=float(V2[:n_in].min()), V_end_inside=float(V2[n_in - 1]),
                                          V_max_inside=float(V2[:n_in].max()), g_min=float((log2["clearance"] - 0.01)[:n_in].min()),
                                          frac_steps_V_rising=float((inc2 > 0).mean()), sum_rises=float(inc2[inc2 > 0].sum()),
                                          sum_drops=float(inc2[inc2 < 0].sum())))
        summary.append(summ)
        print(json.dumps(summ, indent=1), flush=True)
    pickle.dump(out, open(os.path.join(OUT, dst + ".pkl"), "wb"))
    json.dump(summary, open(os.path.join(OUT, dst + ".json"), "w"), indent=1)


def video(dst="case_analysis", prefix="boundary_nocollision", what="no collision", zoom=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from simenv.world import World
    from simenv import sensing

    world = World.load(WORLD)
    occ, ax = world.rasterize(0.02)
    ext = [ax[0] - 0.01, ax[-1] + 0.01, ax[0] - 0.01, ax[-1] + 0.01]
    cases = pickle.load(open(os.path.join(OUT, dst + ".pkl"), "rb"))
    X, Y = np.meshgrid(sensing.AX, sensing.AX, indexing="ij")
    E = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]]) * sensing.HALF
    os.makedirs(os.path.join(OUT, "videos"), exist_ok=True)
    for ci, c in enumerate(cases):
        S, n = c["S"], len(c["V"])
        t = np.arange(n) * DT
        box0 = sensing.ego_to_world(c["pose0"], E)
        allp = np.vstack([S[:, :2], box0])
        c0 = 0.5 * (allp.min(0) + allp.max(0)); h = 0.5 * np.ptp(allp, axis=0).max() + 0.3
        if zoom is not None:                                           # close-up around the path
            c0 = 0.5 * (S[:, :2].min(0) + S[:, :2].max(0)); h = max(float(zoom), 0.5 * np.ptp(S[:, :2], axis=0).max() + 0.8)
        gx = np.linspace(c0[0] - h, c0[0] + h, 160); gy = np.linspace(c0[1] - h, c0[1] + h, 160)
        GX, GY = np.meshgrid(gx, gy, indexing="ij")
        sd = world.sdf(np.stack([GX.ravel(), GY.ravel()], 1), cull_center=c0, cull_radius=2 * h + 3.0).reshape(GX.shape)
        fig = plt.figure(figsize=(19.2, 8.0))
        a1 = fig.add_axes([0.03, 0.13, 0.30, 0.74]); a2 = fig.add_axes([0.355, 0.13, 0.30, 0.74]); a3 = fig.add_axes([0.70, 0.15, 0.285, 0.70])
        a3.plot(t, c["V"], "-", color="purple", lw=2, label="V at the robot, window re-sensed every step (as in the runs)")
        vf_in = np.where(c["inside"], c["V_frozen"], np.nan)
        a3.plot(t, vf_in, "-", color="tab:blue", lw=2, label="V at the robot in the FIRST window, kept fixed")
        a3.plot(t + DT, c["g"], "-", color="magenta", lw=2, label="true SDF - 0.25 m at the robot")
        a3.plot(t, c["g_dec"], "-", color="darkorange", lw=2, label="VAE-decoded SDF - 0.25 m at the robot (re-sensed window)")
        a3.axhline(0, color="k", lw=0.8); a3.grid(alpha=0.3); a3.set_xlabel("time after the boundary state [s]"); a3.set_ylabel("[m]")
        key = c.get("key", "log_mppi")
        if (c["g_dec"] <= 0.0).any():
            a3.axvline(np.argmax(c["g_dec"] <= 0.0) * DT, color="darkorange", lw=1.2, ls=":", label="first decoded contact (decoded SDF <= 0.25 m)")
        if (c["g"] <= 0.0).any():
            a3.axvline((np.argmax(c["g"] <= 0.0) + 1) * DT, color="magenta", lw=1.2, ls=":", label="true collision (true SDF <= 0.25 m)")
        a3.legend(fontsize=8, loc="upper left"); a3.set_title(f"signals along the run ({LABEL[key]})", fontsize=10)
        cur = a3.axvline(0.0, color="k", lw=1)
        from matplotlib.lines import Line2D
        fig.legend(handles=[Line2D([], [], ls="--", color="purple", lw=1.8, label="V = 0 at the robot's heading (shaded side: V < 0)"),
                            Line2D([], [], ls="-", color="darkorange", lw=1.6, label="VAE-decoded SDF = 0.25 m (the obstacles V is solved for)"),
                            Line2D([], [], ls="--", color="magenta", lw=1.4, label="true SDF = 0.25 m"),
                            Line2D([], [], ls="-", color="tab:blue", lw=1.6, label="5 m sensing window"),
                            Line2D([], [], ls="-", color=PCOL[key], lw=2, label="path so far")],
                   loc="lower left", bbox_to_anchor=(0.03, 0.045), ncol=5, fontsize=8.5, frameon=False)
        fig.suptitle(f"Stage 4 step 1, case {ci + 1}: {LABEL[key]}, {what} "
                     f"(task {c['task']}, boundary state at t = {c['t']:.1f} s)", fontsize=12)
        txt = fig.text(0.03, 0.015, "", fontsize=11, family="monospace")
        writer = FFMpegWriter(fps=6, bitrate=3000)
        path = os.path.join(OUT, "videos", f"{prefix}_row{ci + 1}.mp4")
        with writer.saving(fig, path, dpi=80):
            frames = c["frames"] + [c["frames"][-1]] * 6
            for f in frames:
                k, pose = f["k"], f["pose"]
                for a, title in ((a1, "window re-sensed at every step (what the simulation uses)"),
                                 (a2, "first window kept fixed; V = 0 drawn for the robot's current heading")):
                    a.clear()
                    a.imshow(occ.T, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=1.5, interpolation="nearest")
                    a.contour(GX, GY, sd, levels=[0.25], colors="magenta", linewidths=1.4, linestyles="--")
                    a.plot(S[:k + 1, 0], S[:k + 1, 1], "-", color=PCOL[key], lw=2)
                    a.add_patch(plt.Circle(pose[:2], R_SIM, color="0.25", alpha=0.6, zorder=5))
                    a.plot([pose[0], pose[0] + 0.35 * np.cos(pose[2])], [pose[1], pose[1] + 0.35 * np.sin(pose[2])], "w-", lw=2, zorder=6)
                    a.set_xlim(c0[0] - h, c0[0] + h); a.set_ylim(c0[1] - h, c0[1] + h); a.set_aspect("equal")
                    a.set_title(title, fontsize=10)
                Pw = sensing.ego_to_world(pose, np.stack([X, Y], -1))
                a1.contourf(Pw[..., 0], Pw[..., 1], f["V_cur"], levels=[-10, 0], colors=["purple"], alpha=0.13)
                a1.contour(Pw[..., 0], Pw[..., 1], f["V_cur"], levels=[0.0], colors="purple", linewidths=1.8, linestyles="--")
                a1.contour(Pw[..., 0], Pw[..., 1], f["dec"], levels=[0.25], colors="darkorange", linewidths=1.6)
                bx = sensing.ego_to_world(pose, E); a1.plot(bx[:, 0], bx[:, 1], "-", color="tab:blue", lw=1.6)
                P0 = sensing.ego_to_world(c["pose0"], np.stack([X, Y], -1))
                a2.contourf(P0[..., 0], P0[..., 1], f["V_frozen"], levels=[-10, 0], colors=["purple"], alpha=0.13)
                a2.contour(P0[..., 0], P0[..., 1], f["V_frozen"], levels=[0.0], colors="purple", linewidths=1.8, linestyles="--")
                a2.contour(P0[..., 0], P0[..., 1], c["dec0"], levels=[0.25], colors="darkorange", linewidths=1.6)
                a2.plot(box0[:, 0], box0[:, 1], "-", color="tab:blue", lw=1.6)
                cur.set_xdata([f["t"], f["t"]])
                vfz = c["V_frozen"][k] if c["inside"][k] else float("nan")
                txt.set_text(f"t = {f['t']:4.1f} s   V re-sensed = {c['V'][k]:+.3f} m   decoded SDF - 0.25 = {c['g_dec'][k]:+.3f} m   "
                             f"true SDF - 0.25 = {c['g'][max(k - 1, 0)]:+.3f} m   V first window = {vfz:+.3f} m   v = {c['u'][k][0]:.2f} m/s   w = {c['u'][k][1]:+.2f} rad/s")
                writer.grab_frame()
        plt.close(fig)
        print("wrote", path)


def signals(dst="case_usafe", png="boundary_usafe.png", title="Stage 4 step 1: the three boundary states where u_safe + d* goes deepest into the decoded obstacle"):
    """Figure 4 style still plots for the cases of `dst`."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cases = pickle.load(open(os.path.join(OUT, dst + ".pkl"), "rb"))
    fig, axs = plt.subplots(len(cases), 2, figsize=(17, 6.0 * len(cases)))
    axs = np.atleast_2d(axs)
    for n_row, (row, c) in enumerate(zip(axs, cases)):
        key = c.get("key", "log_mppi")
        t = np.arange(len(c["V"])) * DT
        b = row[0]
        b.plot(t, c["V"], "-", color="purple", lw=2, label=f"V at the robot ({LABEL[key]})")
        b.plot(t, c["g_dec"], "-", color="darkorange", lw=2, label="VAE-decoded SDF - 0.25 m at the robot")
        b.plot(t + DT, c["g"], "-", color="magenta", lw=2, label="true SDF - 0.25 m at the robot")
        vf_in = np.where(c["inside"], c["V_frozen"], np.nan)
        b.plot(t, vf_in, "-", color="tab:blue", lw=1.3, label="V at the robot in the first window, kept fixed")
        b.axhline(0, color="k", lw=0.8)
        if (c["g"] <= 0.0).any():
            b.axvline((np.argmax(c["g"] <= 0.0) + 1) * DT, color="magenta", lw=1.2, ls=":", label="true collision (true SDF <= 0.25 m)")
        lo = min(c["V"].min(), c["g_dec"].min(), -0.03) - 0.02
        b.set_ylim(lo, max(0.5, min(1.0, float(np.nanmax(c["g"])) + 0.05)))
        b.set_xlabel("time after the boundary state [s]"); b.set_ylabel("[m]"); b.legend(fontsize=8); b.grid(alpha=0.3)
        b.set_title(f"case {n_row + 1} (task {c['task']}, t = {c['t']:.1f} s): value and SDF along the run", fontsize=10)
        pen = 0.1 * np.abs(c["grad"]).sum(1)
        H = np.maximum(c["grad"][:, 0], 0) + np.abs(c["grad"][:, 2]) - pen
        act = c["grad"][:, 0] * c["u"][:, 0] + c["grad"][:, 2] * c["u"][:, 1] - pen
        cc = row[1]
        cc.plot(t, act, "-", color="tab:red", lw=1.6, label=f"grad V . f(u, d*) for the applied control ({LABEL[key]}), every step")
        cc.plot(t, H, "-", color="tab:blue", lw=1.0, label="H = max_u min_d grad V . f, every step")
        on_g = c["V"] >= c["g_dec"] - 0.03
        cc.fill_between(t, -1, 1, where=on_g, color="darkorange", alpha=0.15, step="mid", label="V within 3 cm of the decoded SDF - 0.25 m (branch V = g)")
        cc.axhline(0, color="k", lw=0.8); cc.set_ylim(min(-0.3, float(np.percentile(act, 1)) - 0.05), 0.95)
        c2 = cc.twinx()
        c2.plot(t, c["u"][:, 0], "-", color="0.35", lw=0.9, label="v [m/s]")
        c2.plot(t, c["u"][:, 1], "-", color="tab:olive", lw=0.9, label="w [rad/s]")
        c2.set_ylim(-3.2, 1.15); c2.set_yticks([-1, 0, 1]); c2.set_ylabel("applied control"); c2.legend(fontsize=8, loc="lower right")
        cc.set_xlabel("time after the boundary state [s]"); cc.set_ylabel("[m/s]"); cc.legend(fontsize=8, loc="upper right"); cc.grid(alpha=0.3)
        cc.set_title(f"case {n_row + 1}: rate of change of V under d*, and the applied control", fontsize=10)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97], h_pad=2.5); fig.savefig(os.path.join(OUT, png), dpi=95); plt.close(fig)
    print("wrote", png)


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    {"analyse": analyse, "video": video, "prepare_usafe": prepare_usafe, "prepare_survivors": prepare_survivors,
     "signals": signals}[cmd](*args)
