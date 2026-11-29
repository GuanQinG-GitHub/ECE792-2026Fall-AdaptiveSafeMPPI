"""Global route for the local MPPI controller (Stage 3, step 3).

A shortest path on the known global map (5 cm grid, 8-connected, scipy Dijkstra) through cells whose clearance is at
least `min_sdf` (robot radius + planning margin + slack), with extra cost where the clearance is below `wide_sdf`
so the route prefers wide passages. The MPPI target is a "carrot": the route point `lookahead` metres ahead of the
route point closest to the robot (progress along the route never goes backwards). log-MPPI still does all the
local obstacle avoidance from the 5 m ego window; the route only says which way round the obstacles to go.
"""
import os

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


def global_sdf_cached(world, world_path, res=0.05):
    cache = os.path.splitext(world_path)[0] + f"_sdf{int(round(res * 1000))}mm.npz"
    if os.path.exists(cache):
        z = np.load(cache)
        return z["sdf"], z["ax"]
    sdf, ax = world.global_sdf(res)
    np.savez_compressed(cache, sdf=sdf.astype(np.float32), ax=ax)
    return sdf, ax


class Route:
    def __init__(self, sdf, ax, start, goal, min_sdf=0.40, wide_sdf=0.80, wide_weight=3.0, lookahead=2.0,
                 los_sdf=0.35, los_check=False):
        self.lookahead = lookahead
        self.los_check = los_check                  # off (default since 2026-11-19): plain 3 m lookahead point
        self.los_sdf = los_sdf                      # line of sight robot -> carrot must keep this clearance
        self._sdf, self._ax0, self._res = sdf, float(ax[0]), float(ax[1] - ax[0])
        res = float(ax[1] - ax[0])
        n = len(ax)
        free = sdf > min_sdf
        idx = -np.ones((n, n), np.int64)
        idx[free] = np.arange(free.sum())
        # cell cost factor: 1 in wide space, up to 1 + wide_weight at min_sdf
        fac = 1.0 + wide_weight * np.clip((wide_sdf - sdf) / (wide_sdf - min_sdf), 0.0, 1.0)
        rows, cols, vals = [], [], []
        for di, dj in [(1, 0), (0, 1), (1, 1), (1, -1)]:           # each undirected neighbour pair once
            i0 = np.arange(0, n - di)
            j0 = np.arange(max(0, -dj), n - max(0, dj))
            I, J = np.meshgrid(i0, j0, indexing="ij")
            m = free[I, J] & free[I + di, J + dj]
            I, J = I[m], J[m]
            w = np.hypot(di, dj) * res * 0.5 * (fac[I, J] + fac[I + di, J + dj])
            rows += [idx[I, J], idx[I + di, J + dj]]; cols += [idx[I + di, J + dj], idx[I, J]]; vals += [w, w]
        G = csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(free.sum(), free.sum()))

        def cell(p):
            i, j = np.argmin(np.abs(ax - p[0])), np.argmin(np.abs(ax - p[1]))
            if not free[i, j]:                       # snap to the nearest admissible cell
                fi, fj = np.nonzero(free)
                k = np.argmin((fi - i) ** 2 + (fj - j) ** 2)
                i, j = fi[k], fj[k]
            return idx[i, j]

        s, g = cell(start), cell(goal)
        dist, pred = dijkstra(G, indices=g, return_predecessors=True)
        if not np.isfinite(dist[s]):
            raise RuntimeError("no route with the required clearance")
        ij = np.argwhere(free)                       # node id -> (i, j), same order as idx assignment
        path, k = [], s
        while k >= 0:
            path.append(ij[k]); k = pred[k]
        P = ax[np.array(path)]
        self.points = np.vstack([np.asarray(start[:2])[None], P, np.asarray(goal[:2])[None]])
        seg = np.linalg.norm(np.diff(self.points, axis=0), axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(seg)])           # arc length
        self.length = float(self.s[-1])
        self.cost = float(dist[s])
        self._progress = 0

    def _clear(self, a, b):
        """Straight segment a -> b keeps global SDF > los_sdf (sampled every 2.5 cm)."""
        n = max(int(np.linalg.norm(b - a) / 0.025), 1)
        P = a[None] + np.linspace(0, 1, n + 1)[:, None] * (b - a)[None]
        i = np.clip(np.rint((P[:, 0] - self._ax0) / self._res).astype(int), 0, self._sdf.shape[0] - 1)
        j = np.clip(np.rint((P[:, 1] - self._ax0) / self._res).astype(int), 0, self._sdf.shape[1] - 1)
        return bool(np.all(self._sdf[i, j] > self.los_sdf))

    def carrot(self, p, search=4.0):
        """Route point `lookahead` m (arc length) ahead of the closest route point (searched forward from the last
        progress). With los_check=True: the farthest such point in line of sight from the robot with clearance >
        los_sdf (keeps the carrot from cutting a corner of the route through an obstacle)."""
        p = np.asarray(p, float)
        lo = self._progress
        hi = np.searchsorted(self.s, self.s[lo] + search) + 1
        d = np.linalg.norm(self.points[lo:hi] - p[None], axis=1)
        self._progress = lo + int(np.argmin(d))
        k_max = min(int(np.searchsorted(self.s, self.s[self._progress] + self.lookahead)), len(self.points) - 1)
        if not self.los_check:
            return self.points[k_max]
        for k in range(k_max, self._progress, -2):
            if self._clear(p, self.points[k]):
                return self.points[k]
        return self.points[min(self._progress + 1, len(self.points) - 1)]
