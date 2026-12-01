"""Stage 4 / step 4: side-by-side video of two runs of the same task and disturbance.

Left and middle: local 8 m view following each robot: obstacles, global route, the 5 m sensing window, the V < 0
region of the current window at the robot's heading (purple), sampled MPPI paths (grey), planned path, robot disc
(green while LRSF applies the safe control, blue otherwise) and its trail coloured the same way.
Right: V at the robot and true SDF - 0.25 m over time for both runs, with a time cursor.
One frame per logged tick, played at about 2x speed.

    python scripts/s4_render_video.py nominal_lrsf_worst_case_task1 log_mppi_lrsf_worst_case_task1 [--step step3]
"""
import argparse
import os
import pickle
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from simenv.world import World  # noqa: E402
from simenv import sensing  # noqa: E402

R = 0.25
NAMES = {"nominal": "nominal MPPI", "log_mppi": "log-MPPI"}


def label(summ):
    f = summ.get("filter")
    return f"{summ['controller']}" + (f" + LRSF ({summ['filter_threshold']:+.3f} m)" if f else " alone")


def main():
    import torch
    from safety.value_fn import ValueFn
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--step", default="step3"); ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--out", default=None)
    ap.add_argument("--world", default=os.path.join(ROOT, "worlds", "forest_seed0.json"))
    ap.add_argument("--tmax", type=float, default=0.0, help="show only the first tmax seconds")
    args = ap.parse_args()
    base = os.path.join(ROOT, "results", "stage4", args.step)
    runs = [pickle.load(open(os.path.join(base, "logs", n + ".pkl"), "rb")) for n in (args.a, args.b)]
    world = World.load(args.world)
    occ, ax = world.rasterize(0.05)
    ext = [ax[0] - .025, ax[-1] + .025] * 2
    vf = ValueFn(); dev = next(vf.net.parameters()).device
    X, Y = np.meshgrid(sensing.AX, sensing.AX, indexing="ij")
    grid = torch.as_tensor(np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], 1).astype(np.float32), device=dev)
    E = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]]) * sensing.HALF
    task = runs[0]["task"]
    dt = runs[0]["log"]["dt"]
    fig = plt.figure(figsize=(19.2, 8.2))
    axs = [fig.add_axes([0.03, 0.12, 0.30, 0.76]), fig.add_axes([0.355, 0.12, 0.30, 0.76])]
    a3 = fig.add_axes([0.70, 0.635, 0.285, 0.245])
    ac = [fig.add_axes([0.70, 0.395, 0.285, 0.185]), fig.add_axes([0.70, 0.165, 0.285, 0.185])]      # applied control, one per run
    colr = ["tab:blue", "tab:red"]
    tmax = max(len(r["log"]["V"]) for r in runs) * dt
    for r, c in zip(runs, colr):
        L = r["log"]; t = np.arange(len(L["V"])) * dt
        a3.plot(t, L["V"], "-", color=c, lw=1.4, label=f"V at the robot, {label(r['summary'])}")
        a3.plot(t + dt, L["clearance"], ":", color=c, lw=1.2, label="true SDF - 0.25 m, same run")
    a3.axhline(0, color="k", lw=0.8); a3.set_ylim(-0.2, 1.2); a3.set_xlim(0, tmax); a3.grid(alpha=0.3)
    a3.set_ylabel("[m]"); a3.legend(fontsize=6.5, loc="upper right", ncol=2); a3.tick_params(labelbottom=False)
    a3.set_title("V at the robot and true clearance", fontsize=9)
    cur = [a3.axvline(0, color="k", lw=1)]
    for a, r, c in zip(ac, runs, colr):
        L = r["log"]; t = np.arange(len(L["controls"])) * dt
        on = L["filter_on"].astype(bool) if len(L["filter_on"]) else np.zeros(len(t), bool)
        un = L["u_nom"] if len(L["u_nom"]) else L["controls"]
        a.fill_between(t, -1.3, 1.3, where=on, color="limegreen", alpha=0.35, step="mid", label="LRSF applies the safe control")
        a.plot(t, un[:, 0], "-", color="0.6", lw=0.7, label="v from the controller")
        a.plot(t, un[:, 1], "-", color="tab:orange", lw=0.7, alpha=0.7, label="w from the controller")
        a.plot(t, L["controls"][:, 0], "-", color="k", lw=1.1, label="v applied [m/s]")
        a.plot(t, L["controls"][:, 1], "-", color="tab:red", lw=1.0, label="w applied [rad/s]")
        a.set_ylim(-1.15, 1.15); a.set_xlim(0, tmax); a.grid(alpha=0.3); a.set_yticks([-1, 0, 1])
        a.set_title(f"control applied: {label(r['summary'])}", fontsize=9, color=c)
        cur.append(a.axvline(0, color="k", lw=1))
    ac[0].tick_params(labelbottom=False); ac[1].set_xlabel("time [s]")
    ac[1].legend(fontsize=6.5, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.66), frameon=False)
    d = runs[0]["summary"]["disturbance"]
    fig.suptitle(f"Stage 4: task {task['id']}, {'worst-case disturbance d*' if d == 'worst_case' else 'no disturbance'}; "
                 f"collision at true SDF <= 0.25 m", fontsize=12)
    txt = [fig.text(0.03, 0.045, "", fontsize=9.5, family="monospace"), fig.text(0.355, 0.045, "", fontsize=9.5, family="monospace")]
    n_frames = max(len(r["log"]["frames"]) for r in runs)
    F0 = runs[0]["log"]["frames"]
    fdt = (F0[1]["t"] - F0[0]["t"]) if len(F0) > 1 else dt            # time between logged frames
    if args.tmax:
        n_frames = min(n_frames, int(args.tmax / fdt) + 1)
        tmax = min(tmax, args.tmax)
        for a in [a3] + ac:
            a.set_xlim(0, tmax)
    out = args.out or os.path.join(base, "videos", f"{args.a}__vs__{args.b}.mp4")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    writer = FFMpegWriter(fps=args.fps, bitrate=3200)
    with writer.saving(fig, out, dpi=80):
        for n in list(range(n_frames)) + [n_frames - 1] * args.fps:
            for a, r, tx in zip(axs, runs, txt):
                L, s = r["log"], r["summary"]
                F = L["frames"]; done = n >= len(F)
                f = F[min(n, len(F) - 1)]
                k = len(L["states"]) - 1 if done else f["k"]
                p = L["states"][k] if done else f["state"]
                a.clear()
                a.imshow(occ.T, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=1.4, interpolation="nearest")
                a.plot(L["route"][:, 0], L["route"][:, 1], "-", color="orange", lw=1.2, alpha=0.8)
                if not done:
                    z = torch.as_tensor(f["z"], device=dev)[None]
                    with torch.no_grad():
                        V = vf.net(grid, z.expand(len(grid), -1)).cpu().numpy().reshape(100, 100)
                    Pw = sensing.ego_to_world(f["win_pose"], np.stack([X, Y], -1))
                    a.contourf(Pw[..., 0], Pw[..., 1], V, levels=[-10, 0], colors=["purple"], alpha=0.16)
                    a.contour(Pw[..., 0], Pw[..., 1], V, levels=[0.0], colors="purple", linewidths=1.5, linestyles="--")
                    bx = sensing.ego_to_world(f["win_pose"], E); a.plot(bx[:, 0], bx[:, 1], "-", color="0.4", lw=1)
                    a.add_collection(LineCollection([q for q in f["samples"]], colors="0.6", linewidths=0.5))
                    a.plot(f["opt"][:, 0], f["opt"][:, 1], "-", color="k", lw=1.3)
                    a.plot(*f["target"], "o", color="orange", mec="k", ms=7)
                S = L["states"][:k + 1]; on = L["filter_on"][:k + 1].astype(bool) if len(L["filter_on"]) else np.zeros(k + 1, bool)
                a.plot(S[:, 0], S[:, 1], "-", color="tab:blue", lw=1.6)
                Sm = np.where(on[:, None], S[:, :2], np.nan); a.plot(Sm[:, 0], Sm[:, 1], "-", color="limegreen", lw=3)
                active = bool(on[-1]) if len(on) else False
                a.add_patch(plt.Circle(p[:2], R, color="limegreen" if active else "tab:blue", alpha=0.85, zorder=7))
                a.plot([p[0], p[0] + 0.33 * np.cos(p[2])], [p[1], p[1] + 0.33 * np.sin(p[2])], "w-", lw=2, zorder=8)
                a.plot(*task["goal"][:2], "r*", ms=15, zorder=6)
                if done and s["outcome"] == "collision":
                    a.plot(*p[:2], "rx", ms=22, mew=4, zorder=9)
                a.set_xlim(p[0] - 4, p[0] + 4); a.set_ylim(p[1] - 4, p[1] + 4); a.set_aspect("equal")
                state = {"goal": "REACHED THE GOAL", "collision": "COLLISION", "timeout": "TIME OUT, not arrived"}[s["outcome"]] if done else ""
                a.set_title(f"{label(s)}   {state}", fontsize=11, color="r" if done and s["outcome"] != "goal" else "k")
                kk = min(k, len(L["V"]) - 1)
                u = L["controls"][kk]; un = L["u_nom"][kk] if len(L["u_nom"]) else u
                tx.set_text(f"t={kk * dt:6.1f}s  V={L['V'][kk]:+.3f}  SDF-0.25={L['clearance'][kk]:+.3f}  "
                            f"u=({u[0]:.2f},{u[1]:+.2f})  ctrl=({un[0]:.2f},{un[1]:+.2f})  LRSF {'ON ' if active else 'off'}")
            for cl in cur:
                cl.set_xdata([min(n * fdt, tmax)] * 2)
            writer.grab_frame()
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
