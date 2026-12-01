"""The largest "sensed minus true SDF" case found in the forest (Stage 4 margin design): what the sensing step did.

    python scripts/s4_sensing_error_case.py   -> results/stage4/step3/sensing_error_case.{png,json}
"""
import glob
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
from simenv import sensing  # noqa: E402
from simenv.sensing import am  # noqa: E402
from mppi.sim import RasterSensor  # noqa: E402
from safety.value_fn import ValueFn  # noqa: E402

O = os.path.join(ROOT, "results", "stage4", "step3")
WORLD = os.path.join(ROOT, "worlds", "forest_seed0.json")
world = World.load(WORLD); sensor = RasterSensor(world, WORLD); vf = ValueFn()
X, Y = np.meshgrid(sensing.AX, sensing.AX, indexing="ij")
INNER = np.maximum(np.abs(X), np.abs(Y)) < 2.0

# same search as before (same random numbers), keeping the pose of the worst window
rng = np.random.default_rng(0); best = None
for f in sorted(glob.glob(os.path.join(O, "logs", "*.pkl"))):
    L = pickle.load(open(f, "rb"))["log"]; n = len(L["V"])
    idx = np.unique(rng.integers(1, n, size=min(60, n - 1))) if n > 2 else []
    for k in idx:
        pose = L["states"][k - 1]
        if rng.random() < 0.12:
            occ = sensor(world, pose); s = sensing.sdf_from_occupancy(occ)
            d = am.decode_latent(vf.vae, am.encode_sdf(vf.vae, s))[0].cpu().numpy()
            tr = sensing.exact_window_sdf(world, pose)
            e = np.where((tr > 0.10) & (tr < 0.50) & INNER, d - tr, -9)
            if best is None or e.max() > best["e"]:
                best = dict(e=float(e.max()), ij=np.unravel_index(np.argmax(e), e.shape), pose=pose.copy(), occ=occ, s=s, d=d, tr=tr,
                            run=os.path.basename(f)[:-4])
i, j = best["ij"]; pose = best["pose"]
cx, cy = X[i, j], Y[i, j]
print("worst", best["e"], "cell", cx, cy, "pose", pose, best["run"])

# fine picture of the true geometry in the window frame (5 mm), exact shapes
fx = np.linspace(-2.5, 2.5, 1001)
FX, FY = np.meshgrid(fx, fx, indexing="ij")
Pw = sensing.ego_to_world(pose, np.stack([FX, FY], -1)).reshape(-1, 2)
sd_f = world.sdf(Pw, cull_center=pose[:2], cull_radius=6.0).reshape(FX.shape)
occ_true = sd_f <= 0
# the obstacle responsible: nearest shape to the worst cell
pw = sensing.ego_to_world(pose, np.array([cx, cy]))
dists = [float(sh.sdf(pw[None])[0]) for sh in world.shapes]
k = int(np.argmin(dists)); sh = world.shapes[k]
info = dict(pose=[float(x) for x in pose], run=best["run"], cell_xy=[float(cx), float(cy)], true_sdf=float(best["tr"][i, j]),
            sensed_sdf=float(best["s"][i, j]), decoded_sdf=float(best["d"][i, j]), nearest_shape_index=k,
            nearest_shape_kind=getattr(sh, "label", type(sh).__name__), dist_cell_to_shape=dists[k])
# size of that obstacle in the window frame and how many cell centres fall inside it
mask_shape = (np.array([sh.sdf(Pw)]).reshape(FX.shape) <= 0)
area = float(mask_shape.sum() * 0.005 ** 2)
xs, ys = FX[mask_shape], FY[mask_shape]
info.update(shape_area_m2=area, shape_extent_x=[float(xs.min()), float(xs.max())], shape_extent_y=[float(ys.min()), float(ys.max())],
            n_cell_centres_inside=int((np.array([sh.sdf(sensing.ego_to_world(pose, np.stack([X, Y], -1)).reshape(-1, 2))]) <= 0).sum()),
            n_occupied_cells_sensed_near=int(best["occ"][np.hypot(X - cx, Y - cy) < 0.5].sum()))
# narrowest width of the shape: twice the largest inside distance
inside_depth = float(-np.array([sh.sdf(Pw)]).reshape(FX.shape).min())
info["shape_max_inside_depth_m"] = inside_depth; info["shape_narrow_width_m"] = 2 * inside_depth
# count over the whole map: obstacles with no window cell centre inside, at this pose
print(json.dumps(info, indent=1))
json.dump(info, open(os.path.join(O, "sensing_error_case.json"), "w"), indent=1)

fig, axs = plt.subplots(1, 3, figsize=(21, 7.4))
ext = [-2.5, 2.5, -2.5, 2.5]
a = axs[0]
a.imshow(occ_true.T, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=1.5, interpolation="nearest")
a.imshow(np.ma.masked_where(~best["occ"], best["occ"]).T.astype(float), origin="lower", extent=ext, cmap="autumn", alpha=0.45, vmin=0, vmax=1, interpolation="nearest")
a.add_patch(plt.Circle((0, 0), 0.25, color="tab:blue", alpha=0.8)); a.plot([0, 0.4], [0, 0], "w-", lw=2)
a.add_patch(plt.Rectangle((cx - 0.5, cy - 0.5), 1.0, 1.0, fill=False, ec="red", lw=2))
a.set_title("whole 5 m window (robot frame)\ngrey = true obstacles, red-orange = cells marked occupied by the sensing step", fontsize=10)
a.set_xlabel("x [m]"); a.set_ylabel("y [m]"); a.set_aspect("equal")
b = axs[1]
b.imshow(occ_true.T, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=1.5, interpolation="nearest")
for g in np.arange(-2.5, 2.501, 0.05):
    b.axvline(g, color="0.75", lw=0.4); b.axhline(g, color="0.75", lw=0.4)
m = (np.abs(X - cx) < 0.55) & (np.abs(Y - cy) < 0.55)
b.plot(X[m & ~best["occ"]], Y[m & ~best["occ"]], ".", color="tab:blue", ms=4, label="cell centre, read as free")
b.plot(X[m & best["occ"]], Y[m & best["occ"]], "s", color="red", ms=6, label="cell centre, read as occupied")
b.plot(cx, cy, "o", mfc="none", mec="red", ms=18, mew=2, label="cell with the 34 cm error")
b.set_xlim(cx - 0.5, cx + 0.5); b.set_ylim(cy - 0.5, cy + 0.5); b.set_aspect("equal"); b.legend(fontsize=8, loc="upper right")
b.set_title("zoom on the red box: the 5 cm grid and its cell centres\nthe sensing step looks only at the centre point of each cell", fontsize=10)
c = axs[2]
c.imshow(occ_true.T, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=1.5, interpolation="nearest")
c.contour(FX, FY, np.minimum(sd_f, 2.5 - np.maximum(np.abs(FX), np.abs(FY))), levels=[0.25], colors="k", linewidths=1.8)
c.contour(X, Y, best["s"], levels=[0.25], colors="magenta", linewidths=1.8, linestyles="--")
c.contour(X, Y, best["d"], levels=[0.25], colors="darkorange", linewidths=1.8)
c.plot([], [], "k-", lw=1.8, label="true SDF = 0.25 m")
c.plot([], [], "--", color="magenta", lw=1.8, label="sensed SDF = 0.25 m (from the occupancy grid)")
c.plot([], [], "-", color="darkorange", lw=1.8, label="decoded SDF = 0.25 m (VAE output)")
c.plot(cx, cy, "o", mfc="none", mec="red", ms=18, mew=2)
c.set_xlim(cx - 0.9, cx + 0.9); c.set_ylim(cy - 0.9, cy + 0.9); c.set_aspect("equal"); c.legend(fontsize=8, loc="upper right")
c.set_title(f"same place, wider: the three SDFs at the 0.25 m level\nat the circled cell: true {best['tr'][i, j]:.3f} m, sensed {best['s'][i, j]:.3f} m, decoded {best['d'][i, j]:.3f} m", fontsize=10)
fig.suptitle("The 34 cm case: an obstacle that the sensing step did not see", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(os.path.join(O, "sensing_error_case.png"), dpi=85)
print("wrote sensing_error_case.png")
