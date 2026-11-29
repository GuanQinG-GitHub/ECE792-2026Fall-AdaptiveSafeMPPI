"""Stage 3 / Step 1 self-test of the edited MPPI core.

    cd SimValidation && ~/Xinlei/venvs/asmppi/bin/python -m mppi.selftest [--quick]

T1  nothing broken : normal noise + zsgMPPI Scout model, same random numbers -> edited mppi.py == original mppi.py
T2  log-MPPI noise : sample mean / std of LN and of du = std_n * LN * N(0,1) match the formulas
T3  bounds         : every executed sample control lies in v in [0, 1], omega in [-1, 1]
T4  it drives      : empty world, goals 20 m away in 8 directions, log-MPPI and nominal MPPI, goal < 0.3 m
T5  speed          : ms per control step (K = 2496, N = 300)
Step 2 (--only 67):
T6  crash grid     : GPU get_crash() == CPU blocked grid, and blocked <=> exact SDF <= r + inflation (+- 1 cell)
T7  one obstacle   : a 1 m disc between start and goal; log-MPPI must reach the goal without collision
Outputs: results/stage3/step1/{selftest.json, paths.png, controls.png}, results/stage3/step2/
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # SimValidation/
OUT = os.path.join(ROOT, "results", "stage3", "step1")
ORIGINAL_COMMIT = "0d3de4b"                                                  # verbatim zsgMPPI copy


def load_original_mppi():
    """Import the unmodified zsgMPPI mppi.py from git as module `mppi_original`."""
    src = subprocess.check_output(["git", "show", f"{ORIGINAL_COMMIT}:SimValidation/mppi/mppi.py"], cwd=ROOT)
    path = os.path.join(tempfile.mkdtemp(), "mppi_original.py")
    open(path, "wb").write(src)
    spec = importlib.util.spec_from_file_location("mppi_original", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def t1_equivalence(n_steps=5, lambda_=0.05):
    from pycuda import curandom
    from mppi.mppi import MPPI_Controller
    from mppi.scout import Scout
    orig = load_original_mppi()
    mi = dict(map_size=100, costmap_origin_x=-2.45, costmap_origin_y=-2.45, costmap_resolution=0.05,
              collision_cost=1e9, footprint=0.05, terminal_weight=100.0)
    args = (4, 2, 2496, 2.0, 20.0, 2.0)
    rob = Scout(4, 1 / 20.0, mi)
    a = orig.MPPI_Controller(*args, rob.cuda_kinematics(), rob.cuda_state_cost(), lambda_=lambda_)
    b = MPPI_Controller(*args, rob.cuda_kinematics(), rob.cuda_state_cost(), lambda_=lambda_)
    a.reset_controls(); b.reset_controls()
    gen = curandom.XORWOWRandomNumberGenerator()
    n = a.num_samples * a.num_timesteps * 2
    std = np.array([1.1, 0.7], np.float32); R = np.diag([1, 5]).astype(np.float32)
    w = np.array([200, 20, 10, 0], np.float32); tg = np.array([10, 0, 0, 0], np.float32)
    s = np.array([0, 0, 0.2, 0.1], np.float32)
    max_du, max_dU = 0.0, 0.0
    for _ in range(n_steps):
        z = gen.gen_normal(n, np.float32)
        a.generator.gen_normal = lambda *_a, _z=z: _z.copy()     # feed the same raw N(0,1) samples to both
        b.noise_override = {"normal": z.copy()}
        ua, ca = a.compute_control(s, [std, np.diag(R), w, tg])
        ub, cb = b.compute_control(s, [std, np.diag(R), w, tg])
        max_du = max(max_du, float(np.max(np.abs(ua - ub))))
        max_dU = max(max_dU, float(np.max(np.abs(a.U - b.U))))
        s = s + np.array([0.05, 0.0, 0.0, 0.01], np.float32)
    ok = max_dU < 1e-4
    ess = float(1.0 / np.sum(b.sample_weights.astype(np.float64) ** 2))   # effective number of samples
    return dict(test="T1 nothing broken", lambda_=lambda_, effective_samples=ess, max_abs_diff_u=max_du, max_abs_diff_U=max_dU, min_cost_rel_diff=
                float(abs(ca - cb) / max(abs(ca), 1e-9)), passed=bool(ok))


def t2_nln_noise():
    from mppi.configs import LOG_MPPI, make_controller
    from pycuda import gpuarray
    ctrl, _, cfg = make_controller(LOG_MPPI, seed=1)
    mu, sig = cfg.nln_params
    n = 4_000_000
    z = ctrl.generator.gen_normal(n, np.float32)
    ln = ctrl.generator.gen_log_normal(n, np.float32, mu, sig)
    du = gpuarray.empty(n, np.float32)
    std = gpuarray.to_gpu(np.asarray(cfg.std_n, np.float32))
    ctrl._scale_nln(du, z, ln, std, np.int32(2))
    ln_h, du_h = ln.get().astype(np.float64), du.get().reshape(-1, 2).astype(np.float64)
    th_ln_mean = np.exp(mu + sig ** 2 / 2)
    th_du_std = np.asarray(cfg.std_n) * np.exp(mu + sig ** 2)            # sqrt(E[LN^2]) * std_n, E[N]=0
    r_ln = ln_h.mean() / th_ln_mean - 1
    r_du = du_h.std(0) / th_du_std - 1
    ok = abs(r_ln) < 0.01 and np.all(np.abs(r_du) < 0.01) and np.all(np.abs(du_h.mean(0)) < 0.01 * th_du_std)
    return dict(test="T2 log-MPPI noise", LN_mu_sigma=[mu, sig], LN_mean=float(ln_h.mean()),
                LN_mean_theory=float(th_ln_mean), du_std=du_h.std(0).tolist(), du_std_theory=th_du_std.tolist(),
                du_mean=du_h.mean(0).tolist(), passed=bool(ok))


def drive_runs(quick=False):
    from mppi.configs import LOG_MPPI, NOMINAL_MPPI, make_controller
    from mppi.sim import run_episode
    angles = np.deg2rad(np.arange(0, 360, 45 if not quick else 90))
    res, logs, bounds = [], {}, dict(v=[np.inf, -np.inf], w=[np.inf, -np.inf])
    for base in (LOG_MPPI, NOMINAL_MPPI):
        ctrl, robot, cfg = make_controller(base, seed=3)
        for a in angles:
            goal = (20 * np.cos(a), 20 * np.sin(a), 0.0)
            log, summ = run_episode(ctrl, robot, cfg, (0, 0, 0), goal, world=None, max_time=60.0, log_every=10**9)
            # T3: executed samples of the last tick must respect the clip
            U = ctrl.du_d.get().reshape(-1, 2)
            bounds["v"] = [min(bounds["v"][0], float(U[:, 0].min())), max(bounds["v"][1], float(U[:, 0].max()))]
            bounds["w"] = [min(bounds["w"][0], float(U[:, 1].min())), max(bounds["w"][1], float(U[:, 1].max()))]
            summ.update(goal_deg=float(np.rad2deg(a)),
                        final_error_m=float(np.hypot(*(log["states"][-1, :2] - np.array(goal[:2])))))
            res.append(summ)
            logs[(cfg.name, round(float(np.rad2deg(a))))] = log
            print(f"  {cfg.name:13s} goal {np.rad2deg(a):5.0f} deg: {summ['outcome']:8s} {summ['time_s']:5.1f} s  "
                  f"path {summ['path_length_m']:5.1f} m  v[{summ['v_range'][0]:.2f},{summ['v_range'][1]:.2f}] "
                  f"w[{summ['w_range'][0]:.2f},{summ['w_range'][1]:.2f}]  {summ['ms_ctrl_median']:.1f} ms")
    return res, logs, bounds


def plot(logs, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = sorted({k[0] for k in logs})
    fig, axs = plt.subplots(1, len(names), figsize=(6 * len(names), 6))
    for ax, name in zip(np.atleast_1d(axs), names):
        for (n, a), lg in logs.items():
            if n != name:
                continue
            S = lg["states"]
            ax.plot(S[:, 0], S[:, 1], lw=1.6)
            ax.plot(*lg["goal"][:2], "r*", ms=11)
            ax.add_patch(plt.Circle(lg["goal"][:2], 0.3, fill=False, color="r", lw=0.8))
        ax.plot(0, 0, "ko"); ax.arrow(0, 0, 1.5, 0, head_width=0.5, color="k")
        ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.set_title(f"{name}: start (0,0) heading +x, goals 20 m")
        ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "paths.png"), dpi=110); plt.close(fig)

    fig, axs = plt.subplots(2, len(names), figsize=(6 * len(names), 5), sharex=True)
    axs = np.array(axs).reshape(2, -1)
    for j, name in enumerate(names):
        for (n, a), lg in logs.items():
            if n != name or a not in (0, 135, 180):
                continue
            t = np.arange(len(lg["controls"])) * lg["dt"]
            axs[0, j].plot(t, lg["controls"][:, 0], label=f"goal {a} deg")
            axs[1, j].plot(t, lg["controls"][:, 1], label=f"goal {a} deg")
        axs[0, j].set_title(name); axs[0, j].set_ylabel("v [m/s]"); axs[1, j].set_ylabel("omega [rad/s]")
        axs[1, j].set_xlabel("t [s]")
        for i, (lo, hi) in enumerate([(0, 1), (-1, 1)]):
            axs[i, j].axhline(lo, color="r", ls="--", lw=0.8); axs[i, j].axhline(hi, color="r", ls="--", lw=0.8)
            axs[i, j].grid(alpha=0.3); axs[i, j].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "controls.png"), dpi=110); plt.close(fig)


def t6_crash_grid(n_poses=20, n_pts=20000):
    from pycuda import gpuarray
    import pycuda.driver as cuda
    from pycuda.compiler import SourceModule
    from mppi.unicycle import Unicycle, WIN_HALF, WIN_CELL
    from mppi.mppi import _ensure_cuda_context
    from simenv import sensing
    from simenv.world import World
    _ensure_cuda_context()
    world = World.load(os.path.join(ROOT, "worlds", "forest_seed0.json"))
    robot = Unicycle(obstacles=True)
    code, _ = robot.cuda_state_cost()
    mod = SourceModule(code + """
    __global__ void crash_at(const float* P, int* out, int n) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        float s[3] = {P[2*i], P[2*i+1], 0.0f};
        out[i] = get_crash(s);
    }""")
    f = mod.get_function("crash_at")
    rng = np.random.default_rng(0)
    gpu_vs_cpu, n_inside = 0, 0
    wrong, counts = dict(interior=0, edge=0), dict(interior=0, edge=0)
    thr = robot.robot_radius + robot.inflation
    for _ in range(n_poses):
        pose = np.array([rng.uniform(5, 45), rng.uniform(5, 45), rng.uniform(-np.pi, np.pi)])
        blocked = robot.set_window(sensing.local_occupancy(world, pose), pose)
        cuda.memcpy_htod(mod.get_global("sdf_grid")[0], robot.sdf)
        cuda.memcpy_htod(mod.get_global("win_pose")[0], robot.win_pose)
        P = pose[:2] + rng.uniform(-3.2, 3.2, size=(n_pts, 2))         # some points fall outside the window
        out = gpuarray.zeros(n_pts, np.int32)
        f(gpuarray.to_gpu(P.astype(np.float32)), out, np.int32(n_pts), block=(256, 1, 1), grid=((n_pts + 255) // 256, 1))
        g = out.get().astype(bool)
        E = sensing.world_to_ego(pose, P)
        ix = np.floor((E[:, 0] + WIN_HALF) / WIN_CELL).astype(int); iy = np.floor((E[:, 1] + WIN_HALF) / WIN_CELL).astype(int)
        inside = (ix >= 0) & (iy >= 0) & (ix < 100) & (iy < 100)
        cpu = np.zeros(n_pts, bool); cpu[inside] = blocked[ix[inside], iy[inside]]
        gpu_vs_cpu += int(np.sum(g != cpu))
        tol = 1.5 * WIN_CELL                                          # raster + cell-centre lookup
        # interior: far enough from the window edge that every obstacle within thr + tol is sensed
        interior = inside & (np.abs(E[:, 0]) < WIN_HALF - thr - tol) & (np.abs(E[:, 1]) < WIN_HALF - thr - tol)
        edge = inside & ~interior
        for mask, key in ((interior, "interior"), (edge, "edge")):
            sd = world.sdf(P[mask], cull_center=pose[:2], cull_radius=6.0)
            bad = int(np.sum(g[mask] & (sd > thr + tol)) + np.sum(~g[mask] & (sd < thr - tol)))
            wrong[key] += bad
            counts[key] += int(mask.sum())
        n_inside += int(inside.sum())
    return dict(test="T6 crash grid", points=n_poses * n_pts, points_in_window=n_inside,
                gpu_vs_cpu_mismatches=gpu_vs_cpu, points_by_region=counts,
                wrong_side_beyond_1p5_cells=wrong,
                note="edge = within r + margin + 1.5 cells of the window border; there, obstacles just outside "
                     "the window are not sensed (unknown = free, as in log-MPPI_ros), so disagreement is expected",
                passed=bool(gpu_vs_cpu <= 1e-5 * n_inside and wrong["interior"] == 0))


def t7_one_obstacle():
    from mppi.configs import LOG_MPPI, make_controller
    from mppi.sim import run_episode
    from simenv.shapes import Circle
    from simenv.world import World
    world = World([Circle(6.0, 0.0, 0.5)], size=50.0)
    ctrl, robot, cfg = make_controller(LOG_MPPI, seed=5)
    log, summ = run_episode(ctrl, robot, cfg, (0, 0, 0), (12.0, 0.0, 0.0), world=world, max_time=40.0, log_every=5)
    out = os.path.join(ROOT, "results", "stage3", "step2")
    os.makedirs(out, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw=dict(width_ratios=[2, 1]))
    ax[0].add_patch(plt.Circle((6, 0), 0.5, color="0.3"))
    ax[0].add_patch(plt.Circle((6, 0), 0.5 + 0.25, fill=False, ls="--", color="0.3"))
    ax[0].add_patch(plt.Circle((6, 0), 0.5 + 0.35, fill=False, ls=":", color="r"))
    S = log["states"]
    ax[0].plot(S[:, 0], S[:, 1], "b-", lw=2, label="executed path")
    t_min = np.argmin(log["clearance"]) * log["dt"]                    # snapshot 1.5 s before closest approach
    fr = min(log["frames"], key=lambda f: abs(f["t"] - (t_min - 1.5)))
    for sp in fr["samples"][:25]:
        ax[0].plot(sp[:, 0], sp[:, 1], color="0.6", lw=0.5)
    ax[0].plot(fr["opt"][:, 0], fr["opt"][:, 1], "g-", lw=1.5, label=f"planned path at t = {fr['t']:.1f} s")
    ax[0].plot(*fr["state"][:2], "go", ms=5)
    ax[0].plot(12, 0, "r*", ms=14); ax[0].plot(0, 0, "ko")
    ax[0].set_aspect("equal"); ax[0].set_xlim(-1, 13); ax[0].set_ylim(-3.5, 3.5); ax[0].grid(alpha=0.3)
    ax[0].legend(loc="lower left", fontsize=8)
    ax[0].set_title("T7: disc r = 0.5 m; dashed = robot touches (r + 0.25), dotted = cost margin (+0.10)")
    t = np.arange(len(log["clearance"])) * log["dt"]
    ax[1].plot(t, log["clearance"], "b-"); ax[1].axhline(0, color="r", lw=0.8)
    ax[1].axhline(0.10, color="r", ls=":", lw=0.8); ax[1].set_ylim(-0.1, 3.0)
    ax[1].set_xlabel("t [s]"); ax[1].set_ylabel("clearance [m] (SDF - r)"); ax[1].grid(alpha=0.3)
    ax[1].set_title(f"min clearance {summ['min_clearance_m']:.3f} m")
    fig.tight_layout(); fig.savefig(os.path.join(out, "one_obstacle.png"), dpi=110); plt.close(fig)
    ok = summ["outcome"] == "goal" and summ["min_clearance_m"] > 0
    return dict(test="T7 one obstacle", summary=summ, passed=bool(ok))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    report = {}
    if not args.only or "1" in args.only:
        r1 = [t1_equivalence(lambda_=l) for l in (0.05, 5.0, 500.0)]
        report["T1"] = dict(test="T1 nothing broken", cases=r1, passed=all(r["passed"] for r in r1))
        for r in r1:
            print(r)
    if not args.only or "2" in args.only:
        report["T2"] = t2_nln_noise(); print(report["T2"])
    if not args.only or "4" in args.only:
        res, logs, bounds = drive_runs(args.quick)
        report["T3"] = dict(test="T3 bounds", v_range=bounds["v"], w_range=bounds["w"],
                            passed=bool(bounds["v"][0] >= 0 and bounds["v"][1] <= 1 + 1e-6
                                        and bounds["w"][0] >= -1 - 1e-6 and bounds["w"][1] <= 1 + 1e-6))
        report["T4"] = dict(test="T4 it drives", runs=res,
                            passed=bool(all(r["outcome"] == "goal" for r in res)))
        ms = {}
        for r in res:
            ms.setdefault(r["controller"], []).append(r["ms_ctrl_median"])
        report["T5"] = dict(test="T5 speed", ms_per_step_median={k: float(np.median(v)) for k, v in ms.items()},
                            ms_original_zsgMPPI=24.0,
                            passed=bool(all(np.median(v) < 20.0 for v in ms.values())))
        plot(logs, res)
        print({k: report[k] for k in ("T3", "T5")})
        print("T4 passed:", report["T4"]["passed"])
    if "6" in args.only:
        report["T6"] = t6_crash_grid(); print(report["T6"])
    if "7" in args.only:
        report["T7"] = t7_one_obstacle(); print(report["T7"])
    fn = "selftest.json" if not args.only else f"selftest_{args.only}.json"
    json.dump(report, open(os.path.join(OUT, fn), "w"), indent=1)
    print("all passed:", all(v["passed"] for v in report.values()))


if __name__ == "__main__":
    sys.path.insert(0, ROOT)
    main()
