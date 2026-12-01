"""Stage 4 / step 6: a sparser forest, so that the LRSF margins (obstacle thickening + threshold, about 15 cm together)
leave room to drive. Same generator and obstacle shapes as forest_seed0, larger spacing.

    python scripts/s4_make_sparse_world.py [--min-gap 2.0] [--n 250]   -> worlds/forest_sparse_seed0.json (+ map png)
"""
import argparse
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from simenv.world import World, generate_forest  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--min-gap", type=float, default=2.0, help="minimum gap between the bounding circles of two obstacles [m]")
ap.add_argument("--n", type=int, default=250, help="number of obstacles to try to place")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--name", default="forest_sparse", help="world file name stem")
ap.add_argument("--stats-dir", default="step6")
a = ap.parse_args()
world = generate_forest(seed=a.seed, n_obstacles=a.n, min_gap=a.min_gap)
path = os.path.join(ROOT, "worlds", f"{a.name}_seed{a.seed}.json")
world.save(path)
sdf, ax = world.global_sdf(0.05)
dense = World.load(os.path.join(ROOT, "worlds", "forest_seed0.json")); sdf_d, _ = dense.global_sdf(0.05)
free = sdf > 0; free_d = sdf_d > 0
st = dict(n_obstacles=len(world.shapes), density_per_m2=len(world.shapes) / world.size ** 2, occupied_fraction=float((sdf <= 0).mean()),
          min_gap=a.min_gap, connected=world.meta["connected_start_goal"],
          free_clearance_m={k: float(np.percentile(sdf[free] - 0.25, p)) for k, p in (("p10", 10), ("p50", 50), ("p90", 90))},
          share_free_space_with_clearance_ge_0p5=float((sdf[free] - 0.25 >= 0.5).mean()),
          dense=dict(n_obstacles=len(dense.shapes), occupied_fraction=float((sdf_d <= 0).mean()),
                     free_clearance_m={k: float(np.percentile(sdf_d[free_d] - 0.25, p)) for k, p in (("p10", 10), ("p50", 50), ("p90", 90))},
                     share_free_space_with_clearance_ge_0p5=float((sdf_d[free_d] - 0.25 >= 0.5).mean())))
os.makedirs(os.path.join(ROOT, "results", "stage4", a.stats_dir), exist_ok=True)
json.dump(st, open(os.path.join(ROOT, "results", "stage4", a.stats_dir, f"world_stats_{a.name}.json"), "w"), indent=1)
print(json.dumps(st, indent=1))
fig, axs = plt.subplots(1, 2, figsize=(17, 8.6))
for b, w, name in ((axs[0], dense, f"forest_seed0 (dense): {len(dense.shapes)} obstacles, minimum gap 0.15 m"),
                   (axs[1], world, f"{a.name}_seed{a.seed}: {len(world.shapes)} obstacles, minimum gap {a.min_gap} m")):
    o, x = w.rasterize(0.05)
    b.imshow(o.T, origin="lower", extent=[0, 50, 0, 50], cmap="Greys", vmin=0, vmax=1.4, interpolation="nearest")
    b.set_title(name, fontsize=11); b.set_aspect("equal"); b.set_xlabel("x [m]"); b.set_ylabel("y [m]")
fig.tight_layout(); fig.savefig(os.path.join(ROOT, "results", "stage4", a.stats_dir, f"worlds_{a.name}.png"), dpi=75)
print("wrote", path)
