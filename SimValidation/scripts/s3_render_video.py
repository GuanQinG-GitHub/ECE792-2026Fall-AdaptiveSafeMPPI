"""Stage 3 / step 3: render an mp4 from a run log (results/stage3/step3/logs/<name>.pkl).

Left: local 10 m view following the robot: obstacles (black), the 5 m ego window (dashed) with the cells inside the
planner's margin (red, robot radius + margin), grey sampled paths, green planned path, robot disc + trail, the
global route (orange) and the carrot the controller aims at.
Right: whole map with the trail, start, goal and window. One frame per logged tick (0.1 s), played at 2x speed.

    python scripts/s3_render_video.py log_mppi_none_task0 [--fps 20]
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
from matplotlib.colors import ListedColormap  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from simenv.world import World  # noqa: E402

STEP3 = os.path.join(ROOT, "results", "stage3", "step3")
R = 0.25


def window_corners(pose, half=2.5):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    E = np.array([[-half, -half], [half, -half], [half, half], [-half, half], [-half, -half]])
    return pose[:2] + E @ np.array([[c, s], [-s, c]])


def window_mesh(pose, n=100, cell=0.05):
    a = np.linspace(-n * cell / 2, n * cell / 2, n + 1)
    X, Y = np.meshgrid(a, a, indexing="ij")
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return pose[0] + c * X - s * Y, pose[1] + s * X + c * Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--world", default=os.path.join(ROOT, "worlds", "forest_seed0.json"))
    ap.add_argument("--out", default=os.path.join(STEP3, "videos"))
    args = ap.parse_args()

    d = pickle.load(open(os.path.join(STEP3, "logs", args.name + ".pkl"), "rb"))
    log, summ, task = d["log"], d["summary"], d["task"]
    world = World.load(args.world)
    occ, ax = world.rasterize(0.05)
    ext = [ax[0] - 0.025, ax[-1] + 0.025, ax[0] - 0.025, ax[-1] + 0.025]
    S, frames, dt = log["states"], log["frames"], log["dt"]

    fig = plt.figure(figsize=(14, 7.4))
    axl = fig.add_axes([0.03, 0.08, 0.55, 0.86]); axr = fig.add_axes([0.62, 0.08, 0.36, 0.86])
    for a in (axl, axr):
        a.imshow(occ.T, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=1.4, interpolation="nearest")
        a.set_aspect("equal")
        a.plot(*task["goal"][:2], "r*", ms=16, zorder=6)
        a.plot(*task["start"][:2], "ks", ms=7, zorder=6)
    axr.set_xlim(0, world.size); axr.set_ylim(0, world.size)
    axr.set_title("whole map", fontsize=10)
    trail_r, = axr.plot([], [], "b-", lw=1.2)
    win_r, = axr.plot([], [], "m-", lw=1)
    rob_r, = axr.plot([], [], "bo", ms=4)
    if summ["outcome"] == "collision":
        axr.plot(*S[-1, :2], "rx", ms=12, mew=3)

    if log.get("route") is not None:
        for a in (axl, axr):
            a.plot(log["route"][:, 0], log["route"][:, 1], "-", color="orange", lw=1.2, alpha=0.8, zorder=3,
                   label="global route" if a is axl else None)
    carrot, = axl.plot([], [], "o", color="orange", mec="k", ms=8, zorder=8, label="carrot (MPPI target)")
    trail_l, = axl.plot([], [], "b-", lw=1.5, zorder=4)
    samples = LineCollection([], colors="0.55", linewidths=0.6, zorder=3)
    axl.add_collection(samples)
    opt_l, = axl.plot([], [], "-", color="limegreen", lw=2.2, zorder=5, label="planned path")
    win_l, = axl.plot([], [], "m--", lw=1.2, zorder=5, label="5 m ego window")
    body = plt.Circle((0, 0), R, color="b", alpha=0.8, zorder=7); axl.add_patch(body)
    head, = axl.plot([], [], "w-", lw=2, zorder=8)
    axl.plot([], [], color="0.55", lw=1, label="sampled paths")
    axl.fill([], [], color="r", alpha=0.35, label="blocked for planner (r + margin)")
    axl.legend(loc="upper left", fontsize=8, framealpha=0.85)
    txt = fig.text(0.03, 0.015, "", fontsize=10, family="monospace")
    fig.suptitle(f"{summ['controller']} | disturbance: {summ['disturbance']} | task {task['id']} | "
                 f"outcome: {summ['outcome']}", fontsize=12)
    mesh = [None]

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, args.name + ".mp4")
    writer = FFMpegWriter(fps=args.fps, bitrate=2400)
    with writer.saving(fig, path, dpi=80):
        idx = [f["k"] for f in frames]
        extra = [len(S) - 1] * int(1.0 * args.fps)            # hold the last frame for 1 s
        for n, k in enumerate(idx + extra):
            f = frames[min(n, len(frames) - 1)]
            p = S[k] if n >= len(frames) else f["state"]
            kk = min(k, len(S) - 1)
            trail_l.set_data(S[:kk + 1, 0], S[:kk + 1, 1]); trail_r.set_data(S[:kk + 1, 0], S[:kk + 1, 1])
            if n < len(frames):
                samples.set_segments([s for s in f["samples"][:30]])
                opt_l.set_data(f["opt"][:, 0], f["opt"][:, 1])
                wc = window_corners(f["win_pose"])
                win_l.set_data(wc[:, 0], wc[:, 1]); win_r.set_data(wc[:, 0], wc[:, 1])
                if mesh[0] is not None:
                    mesh[0].remove(); mesh[0] = None
                if f["blocked"] is not None:
                    X, Y = window_mesh(f["win_pose"])
                    mesh[0] = axl.pcolormesh(X, Y, np.ma.masked_where(~f["blocked"], f["blocked"]).astype(float),
                                             cmap=ListedColormap(["red"]), vmin=0, vmax=1, alpha=0.30, zorder=2, shading="flat")
                u = f["u"]
                if "target" in f:
                    carrot.set_data([f["target"][0]], [f["target"][1]])
            body.center = p[:2]
            head.set_data([p[0], p[0] + 0.3 * np.cos(p[2])], [p[1], p[1] + 0.3 * np.sin(p[2])])
            rob_r.set_data([p[0]], [p[1]])
            axl.set_xlim(p[0] - 5, p[0] + 5); axl.set_ylim(p[1] - 5, p[1] + 5)
            dist = log["disturbance"][kk]
            txt.set_text(f"t = {kk * dt:6.2f} s   v = {u[0]:4.2f} m/s   w = {u[1]:+5.2f} rad/s   "
                         f"clearance = {log['clearance'][kk]:5.2f} m   d = ({dist[0]:+.2f}, {dist[1]:+.2f}, "
                         f"{dist[2]:+.2f})")
            writer.grab_frame()
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    main()
