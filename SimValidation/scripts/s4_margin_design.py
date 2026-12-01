"""Offline evaluation of margin designs for the VAE error (2026-11-30). Nothing here is used by the controller.

Per sensed window: sensed SDF s (from the 5 cm occupancy, closed border), decoded SDF d = Dec(Enc(s)), error e = d - s
(positive = decoded obstacle thinner than sensed = unsafe side). The error is readable online because s is known.
Variants of the encoder INPUT (the value network only sees the latent):
  uniform   : obstacles thickened by a fixed delta
  adaptive  : obstacles thickened by this window's own worst thin error (capped), then encoded again
  pointwise : input shifted cell by cell by -e (both signs), then encoded again; 1 and 2 passes
Reports the remaining error against the ORIGINAL sensed SDF, the effect on V at the robot, and the time.

    python scripts/s4_margin_design.py    -> results/stage4/step3/margin_design.{json,png}
"""
import glob
import json
import os
import pickle
import sys
import time

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from simenv.world import World  # noqa: E402
from simenv import sensing  # noqa: E402
from simenv.sensing import am  # noqa: E402
from mppi.sim import RasterSensor  # noqa: E402
from safety.value_fn import ValueFn  # noqa: E402

O = os.path.join(ROOT, "results", "stage4", "step3")
WORLD = os.path.join(ROOT, "worlds", "forest_seed0.json")
world = World.load(WORLD); sensor = RasterSensor(world, WORLD); vf = ValueFn()
X, Y = np.meshgrid(sensing.AX, sensing.AX, indexing="ij")
BORDER = sensing.HALF - np.maximum(np.abs(X), np.abs(Y))
INNER = np.maximum(np.abs(X), np.abs(Y)) < 2.0
CAP = 0.10


def obstacle_sdf(occ):
    if not occ.any():
        return np.full(occ.shape, 10.0)
    d_out = distance_transform_edt(~occ) * 0.05 - 0.025
    d_in = distance_transform_edt(occ) * 0.05 - 0.025
    return np.where(occ, -d_in, d_out)


def encdec(s_in):
    z = am.encode_sdf(vf.vae, s_in.astype(np.float32))
    return z, am.decode_latent(vf.vae, z)[0].cpu().numpy()


def band(s):
    return INNER & (s > 0.10) & (s < 0.50)


def variants(occ):
    so = obstacle_sdf(occ)
    s = np.minimum(so, BORDER)                                   # sensed SDF, closed border
    out = {}
    z0, d0 = encdec(s); e0 = d0 - s
    out["base"] = (z0, d0)
    for dl in (0.02, 0.04, 0.06):
        out[f"uniform_{dl}"] = encdec(np.minimum(so - dl, BORDER))
    m = band(s)
    worst = float(np.clip(e0[m].max(), 0.0, CAP)) if m.any() else 0.0
    out["adaptive"] = encdec(np.minimum(so - worst, BORDER))
    f1 = np.clip(e0, -0.15, 0.15)
    z1, d1 = encdec(np.minimum(so - f1, BORDER)); out["pointwise_1"] = (z1, d1)
    f2 = np.clip(f1 + (d1 - s), -0.25, 0.25)
    out["pointwise_2"] = encdec(np.minimum(so - f2, BORDER))
    fpos = np.clip(e0, 0.0, 0.15)                                # only the unsafe side, cell by cell
    out["pointwise_thin_only"] = encdec(np.minimum(so - fpos, BORDER))
    return s, out, worst


rng = np.random.default_rng(1)
poses, tags = [], []
for f in sorted(glob.glob(os.path.join(O, "logs", "*.pkl"))):
    L = pickle.load(open(f, "rb"))["log"]
    n = len(L["V"])
    if n < 3:
        continue
    for k in np.unique(rng.integers(1, n, size=min(8, n - 1))):
        poses.append((L["states"][k - 1], L["clearance"][k - 1], os.path.basename(f)[:-4]))
names = ["base", "uniform_0.02", "uniform_0.04", "uniform_0.06", "adaptive", "pointwise_1", "pointwise_2", "pointwise_thin_only"]
err = {n: [] for n in names}; worst_w = []; Vr = {n: [] for n in names}; gtrue = []; wmax = {n: [] for n in names}
keep = None
for pose, g, tag in poses:
    occ = sensor(world, pose)
    s, out, worst = variants(occ)
    m = band(s); worst_w.append(worst); gtrue.append(g)
    for n in names:
        z, d = out[n]
        e = (d - s)[m]
        err[n].append(e); wmax[n].append(float(e.max()) if e.size else 0.0)
        Vr[n].append(float(vf.query(z, np.zeros((1, 3), np.float32))[0][0]))
    e0 = np.where(m, out["base"][1] - s, -1)
    if keep is None or e0.max() > keep["max"]:
        keep = dict(max=float(e0.max()), pose=pose, occ=occ, s=s, dec={n: out[n][1] for n in names}, tag=tag, worst=worst,
                    ij=np.unravel_index(np.argmax(e0), e0.shape))
res = dict(n_windows=len(poses))
q = lambda a, ps=(50, 90, 99, 99.9, 100): {str(p): float(np.percentile(a, p)) for p in ps}
gtrue = np.array(gtrue)
for n in names:
    e = np.concatenate(err[n]); V = np.array(Vr[n]); w = np.array(wmax[n])
    res[n] = dict(err_cm=q(100 * e), frac_thin_2cm=float((e > 0.02).mean()), frac_thin_5cm=float((e > 0.05).mean()),
                  abs_err_median_cm=float(100 * np.median(np.abs(e))), frac_fat_10cm=float((e < -0.10).mean()),
                  window_worst_thin_cm=q(100 * w, (50, 90, 99, 100)), frac_windows_worst_gt_5cm=float((w > 0.05).mean()),
                  V_shift_cm=float(100 * np.mean(V - np.array(Vr["base"]))), V_mean=float(V.mean()),
                  frac_V_above_true=float((V > gtrue).mean()), max_V_above_true_cm=float(100 * (V - gtrue).max()),
                  frac_V_le={str(t): float((V <= t).mean()) for t in (0.05, 0.075, 0.10)})
    print(n, json.dumps(res[n])[:700], flush=True)
res["window_worst_thin_online_cm"] = q(100 * np.array(worst_w), (50, 75, 90, 99, 100))
res["frac_windows_capped"] = float((np.array(worst_w) >= CAP - 1e-9).mean())
# timing
occ = keep["occ"]; s = keep["s"]
def T(f, n=30):
    for _ in range(3): f()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.time() - t) / n * 1e3
z = am.encode_sdf(vf.vae, s.astype(np.float32))
res["ms"] = dict(sdf=T(lambda: np.minimum(obstacle_sdf(occ), BORDER)), encode=T(lambda: am.encode_sdf(vf.vae, s.astype(np.float32))),
                 decode=T(lambda: am.decode_latent(vf.vae, z)[0].cpu().numpy()))
print("timing", res["ms"], "online worst", res["window_worst_thin_online_cm"], "capped", res["frac_windows_capped"])
# the worst window
i, j = keep["ij"]
res["worst_window"] = dict(run=keep["tag"], pose=[float(x) for x in keep["pose"]], max_thin_cm=100 * keep["max"],
                           cell_xy=[float(X[i, j]), float(Y[i, j])], sensed_sdf_there=float(keep["s"][i, j]),
                           decoded_there={n: float(keep["dec"][n][i, j]) for n in names},
                           occupied_cells_within_30cm=int(keep["occ"][np.hypot(X - X[i, j], Y - Y[i, j]) < 0.30].sum()),
                           max_thin_after_cm={n: float(100 * ((keep["dec"][n] - keep["s"])[band(keep["s"])]).max()) for n in names})
print("worst", res["worst_window"])
json.dump(res, open(os.path.join(O, "margin_design.json"), "w"), indent=1)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
show = ["base", "adaptive", "pointwise_thin_only", "pointwise_1"]
ttl = {"base": "as it is now", "adaptive": "obstacles thickened by this window's worst thin error, encoded again",
       "pointwise_thin_only": "input corrected cell by cell, unsafe side only", "pointwise_1": "input corrected cell by cell, both sides"}
fig, axs = plt.subplots(2, 4, figsize=(22, 11))
for c, n in enumerate(show):
    d = keep["dec"][n]; s = keep["s"]
    a = axs[0, c]
    a.imshow(keep["occ"].T, origin="lower", extent=[-2.5, 2.5, -2.5, 2.5], cmap="Greys", vmin=0, vmax=1.5)
    a.contour(X, Y, s, levels=[0.25], colors="magenta", linewidths=1.6, linestyles="--")
    a.contour(X, Y, d, levels=[0.25], colors="darkorange", linewidths=1.8)
    a.plot(X[i, j], Y[i, j], "o", mfc="none", mec="red", ms=22, mew=2)
    a.add_patch(plt.Circle((0, 0), 0.25, color="tab:blue", alpha=0.7))
    a.set_title(f"{ttl[n]}\nmagenta dashed = sensed SDF 0.25 m, orange = decoded SDF 0.25 m", fontsize=9); a.set_aspect("equal")
    b = axs[1, c]
    im = b.imshow(np.where(INNER, 100 * (d - s), np.nan).T, origin="lower", extent=[-2.5, 2.5, -2.5, 2.5], cmap="RdBu_r", vmin=-25, vmax=25)
    b.contour(X, Y, s, levels=[0.25], colors="k", linewidths=0.8)
    b.set_title(f"decoded - sensed SDF [cm]; red = decoded thinner (unsafe side)\nworst in the 0.10-0.50 m band: {100 * ((d - s)[band(s)]).max():+.1f} cm", fontsize=9)
    plt.colorbar(im, ax=b, fraction=0.046)
fig.suptitle("The window with the largest thin error found (red circle), and what three input corrections do to it", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.96]); fig.savefig(os.path.join(O, "margin_design.png"), dpi=85)
print("wrote margin_design.png")
