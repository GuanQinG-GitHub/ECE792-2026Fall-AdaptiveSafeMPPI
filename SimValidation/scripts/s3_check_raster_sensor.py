"""Check the fast RasterSensor against the exact crop (simenv.sensing.local_occupancy) at random poses."""
import os, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mppi.sim import RasterSensor  # noqa: E402
from mppi.unicycle import Unicycle  # noqa: E402
from simenv import sensing  # noqa: E402
from simenv.world import World  # noqa: E402

wp = os.path.join(ROOT, "worlds", "forest_seed0.json")
world = World.load(wp)
t0 = time.time(); rs = RasterSensor(world, wp); print(f"raster ready in {time.time() - t0:.1f} s, shape {rs.occ.shape}")
rng = np.random.default_rng(0); rob = Unicycle(obstacles=True)
mis_occ, mis_blk, n, ta, tb = 0, 0, 0, [], []
for _ in range(100):
    pose = np.array([rng.uniform(3, 47), rng.uniform(3, 47), rng.uniform(-np.pi, np.pi)])
    t = time.time(); a = sensing.local_occupancy(world, pose); ta.append(time.time() - t)
    t = time.time(); b = rs(world, pose); tb.append(time.time() - t)
    mis_occ += int((a != b).sum()); n += a.size
    mis_blk += int((rob.set_window(a, pose) != rob.set_window(b, pose)).sum())
print(f"cells compared {n}: occupancy mismatches {mis_occ} ({mis_occ / n * 100:.3f} %), "
      f"blocked-grid mismatches {mis_blk} ({mis_blk / n * 100:.3f} %)")
print(f"time per window: exact crop {np.median(ta) * 1e3:.1f} ms, raster {np.median(tb) * 1e3:.2f} ms")
