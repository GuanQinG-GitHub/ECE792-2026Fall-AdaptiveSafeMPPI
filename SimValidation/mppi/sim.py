"""Closed-loop simulator for one robot + one MPPI controller (Stage 3).

Each control tick (50 Hz):
  1. sense the 5 m ego window (perfect local occupancy, simenv.sensing) and send the collision grid to the GPU
     (only when the controller has the obstacle cost),
  2. MPPI computes (v, omega) (hard-clipped to the value-function bounds),
  3. the plant integrates the unicycle with an optional bounded disturbance,
  4. collision check against the exact world: SDF(robot centre) <= r = 0.25 m.
An episode ends on goal (< goal_tol), collision, or timeout.
"""
import time

import numpy as np

from .configs import D_MAX, cost_params
from .unicycle import Unicycle

ROBOT_RADIUS = 0.25


# ---------------------------------------------------------------- disturbances
class Disturbance:
    """Bounded disturbance d = (d_x, d_y, d_theta) with |d_i| <= D_MAX (the value-function box).

    kind = "none"        : d = 0
           "random"      : uniform in the box, held for `hold_s` seconds, then resampled
           "adversarial" : pushes towards the nearest obstacle at full magnitude (d_xy = -d_max * sign(grad SDF))
                           and turns the heading towards it (worst case of the box for clearance)
    """

    def __init__(self, kind="none", d_max=D_MAX, hold_s=0.5, seed=0, frame="world"):
        """frame: axes of the box. "world" (Stage 3) or "robot" (Stage 4: the frame the value function was trained
        with). kind="worst_case" (Stage 4) is d* = -d_max * sign(grad V), always in the robot frame; it needs the
        value-function info of the current step (vinfo)."""
        self.kind, self.d_max, self.hold_s, self.frame = kind, np.asarray(d_max, float), hold_s, frame
        self.rng = np.random.default_rng(seed)
        self._d, self._t_next = np.zeros(3), -1.0

    def __call__(self, t, state, world, vinfo=None):
        """Returns d = (d_x, d_y, d_theta) in the WORLD frame (what the plant integrates)."""
        if self.kind == "none":
            return np.zeros(3)
        if self.kind == "worst_case":
            from safety.value_fn import robot_to_world, worst_case_d
            if "d_world" in vinfo:                         # frozen-window value function: box along the window axes
                return vinfo["d_world"]
            return robot_to_world(worst_case_d(vinfo["grad"], self.d_max), state[2])
        if self.frame == "robot":
            return self._robot_frame(t, state, world)
        if self.kind == "random":
            if t >= self._t_next:
                self._d = self.rng.uniform(-self.d_max, self.d_max)
                self._t_next = t + self.hold_s
            return self._d
        if self.kind == "adversarial":
            p, h = state[:2], 0.02
            P = p[None] + np.array([[h, 0], [-h, 0], [0, h], [0, -h]])
            s = world.sdf(P, cull_center=p, cull_radius=3.0)
            g = np.array([s[0] - s[1], s[2] - s[3]]) / (2 * h)            # grad SDF (points away from obstacle)
            d_xy = -self.d_max[:2] * np.sign(g)
            to_obs = np.arctan2(-g[1], -g[0])
            dth = np.arctan2(np.sin(to_obs - state[2]), np.cos(to_obs - state[2]))
            return np.array([d_xy[0], d_xy[1], self.d_max[2] * np.sign(dth)])
        raise ValueError(self.kind)

    def _robot_frame(self, t, state, world):
        """Same rules with the box along the robot axes (x = heading)."""
        c, s = np.cos(state[2]), np.sin(state[2])
        if self.kind == "random":
            if t >= self._t_next:
                self._d = self.rng.uniform(-self.d_max, self.d_max)
                self._t_next = t + self.hold_s
            d = self._d
        elif self.kind == "adversarial":
            p, h = state[:2], 0.02
            P = p[None] + np.array([[h, 0], [-h, 0], [0, h], [0, -h]])
            v = world.sdf(P, cull_center=p, cull_radius=3.0)
            g = np.array([v[0] - v[1], v[2] - v[3]]) / (2 * h)            # grad SDF, world frame
            g_r = np.array([c * g[0] + s * g[1], -s * g[0] + c * g[1]])   # -> robot frame
            to_obs = np.arctan2(-g[1], -g[0])
            dth = np.arctan2(np.sin(to_obs - state[2]), np.cos(to_obs - state[2]))
            d = np.array([-self.d_max[0] * np.sign(g_r[0]), -self.d_max[1] * np.sign(g_r[1]),
                          self.d_max[2] * np.sign(dth)])
        else:
            raise ValueError(self.kind)
        return np.array([c * d[0] - s * d[1], s * d[0] + c * d[1], d[2]])


# ---------------------------------------------------------------- episode
def clearance(world, p, radius=ROBOT_RADIUS):
    """Exact distance from the robot centre to the nearest obstacle surface, minus the robot radius."""
    if world is None:
        return np.inf
    return float(world.sdf(np.asarray(p)[None], cull_center=p, cull_radius=3.0)[0]) - radius


def run_episode(ctrl, robot, cfg, start, goal, world=None, disturbance=None, max_time=None, goal_tol=0.3,
                log_every=5, n_log_samples=40, emergency_stop=False, verbose=False, sensor=None, route=None,
                valuefn=None, safety_filter=None, robot_radius=ROBOT_RADIUS, init_U=None, on_step=None, log_full=False):
    """Run one episode. start/goal = (x, y, theta). Returns a dict of arrays (the log) and a summary dict.

    Stage 4 options: valuefn (safety.value_fn.ValueFn) evaluates V and grad V at the robot every step (needed by the
    "worst_case" disturbance and by the filter); safety_filter(u_nom, V, grad) -> (u, active) is applied to the MPPI
    command; robot_radius is the collision radius of the simulated robot (the planner and V keep 0.25 m);
    init_U continues from a saved MPPI control sequence instead of resetting; on_step(k, state, vinfo, ctrl, route)
    is called before the plant step (used to save branch points). No real-time budget is enforced: every piece
    runs to completion and its time is logged."""
    from simenv import sensing        # imports AdaptiveSF (torch); only needed with obstacles

    dt = 1.0 / cfg.rate_hz
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    if max_time is None:
        max_time = 3.0 * np.hypot(*(goal[:2] - start[:2])) / cfg.u_max[0] + 10.0
    dist = disturbance or Disturbance("none")
    ctrl.reset_controls()
    if init_U is not None:
        ctrl.U = np.array(init_U, dtype=np.float32)
    state = start.copy()
    n_max = int(round(max_time / dt))
    collision_level = cfg.collision_cost * dt * 0.5          # one contact step of the best sample

    S, Uex, D, C, MC, T_ctrl, T_sense, T_mppi, T_carrot = [], [], [], [], [], [], [], [], []
    Vs, Gs, Fon, Unom, T_enc, T_val, DS = [], [], [], [], [], [], []
    EX, TG, PR, ZS, MP = {}, [], [], [], []           # extras, carrot target, route progress, latent, MPPI sample statistics
    frames = []                       # sparse log for videos
    n_estop, outcome, t = 0, "timeout", 0.0
    for k in range(n_max):
        t = k * dt
        # 1. sensing -> GPU collision grid
        t0 = time.time()
        occ = None
        if (cfg.obstacles or valuefn is not None) and world is not None:
            occ = sensor(world, state) if sensor is not None else sensing.local_occupancy(world, state)
            if cfg.obstacles:
                robot.set_window(occ, state)
        t1 = time.time()
        # 2. MPPI (target: the goal, or the route carrot when a global route is given)
        target = goal if route is None else np.array([*route.carrot(state[:2]), goal[2]])
        t1b = time.time()
        u, min_cost = ctrl.compute_control(np.append(state, 0.0).astype(np.float32), cost_params(cfg, state, target))
        u = np.asarray(u, float).copy()
        t2 = time.time()
        estop = bool(emergency_stop and cfg.obstacles and min_cost > collision_level)
        if estop:                      # zsgMPPI rule (off by default: it causes stalls next to obstacles,
                                       # see Stage 3 step 2 report): every sample crashes -> stop, re-initialise
            u[:] = 0.0
            ctrl.reset_controls()
            n_estop += 1
        # 2b. value function at the robot state, then the safety filter (Stage 4)
        vinfo, u_nom, active = None, u.copy(), False
        if valuefn is not None:
            vinfo = valuefn.at_robot(occ, state)
            if safety_filter is not None:
                u, active = safety_filter(u_nom, vinfo["V"], vinfo["grad"])
        if on_step is not None:
            on_step(k, state, vinfo, ctrl, route)
        if log_full:                                   # everything below is bookkeeping, outside the timed sections
            TG.append(np.array(target[:2], float)); PR.append(-1 if route is None else route._progress)
            c_all = np.asarray(getattr(ctrl, "last_costs", [np.nan]), float)
            w_all = np.asarray(getattr(ctrl, "sample_weights", [np.nan]), float).ravel()
            ws = w_all / w_all.sum() if np.isfinite(w_all).all() and w_all.sum() > 0 else w_all
            MP.append([float(np.min(c_all)), float(np.mean(c_all)), float(np.median(c_all)), float(np.max(c_all)),
                       float(1.0 / np.sum(ws ** 2)) if np.isfinite(ws).all() else np.nan,
                       float(np.mean(c_all > collision_level))])
            if vinfo is not None:
                ZS.append(vinfo["z"].detach().cpu().numpy()[0].astype(np.float16))
                for kk, vv in vinfo.items():
                    if kk in ("V_plain", "grad_plain", "sdf_sensed_robot", "sdf_dec_plain_robot", "sdf_dec_used_robot", "thin_worst",
                              "thin_p99", "fat_median", "n_occupied_cells", "sdf_sensed_min_1m", "t_extras"):
                        EX.setdefault(kk, []).append(vv)
        if k % log_every == 0:
            M = ctrl.num_timesteps * ctrl.control_dim
            samp = ctrl.du_d[:n_log_samples * M].get().reshape(n_log_samples, ctrl.num_timesteps, 2)
            frames.append(dict(
                k=k, t=t, state=state.copy(), u=u.copy(), min_cost=float(min_cost), target=np.array(target[:2]),
                opt=Unicycle.rollout(state, ctrl.optimal_control_sequence, dt).astype(np.float32),
                samples=Unicycle.rollout(state, samp[1:], dt)[:, ::3, :2].astype(np.float32),
                blocked=(robot.blocked.reshape(100, 100) > 0.5) if cfg.obstacles else None,
                win_pose=state.copy(), V=None if vinfo is None else vinfo["V"],
                grad=None if vinfo is None else vinfo["grad"].copy(), u_nom=u_nom.copy(), filter_on=active,
                z=None if vinfo is None else vinfo["z"].detach().cpu().numpy()[0]))
        # 3. plant
        d = dist(t, state, world, vinfo)
        state = Unicycle.step(state, u, dt, d)
        # 4. bookkeeping
        c = clearance(world, state[:2], robot_radius)
        if vinfo is not None:
            Vs.append(vinfo["V"]); Gs.append(vinfo["grad"]); Fon.append(active); Unom.append(u_nom)
            T_enc.append(vinfo["t_encode"]); T_val.append(vinfo["t_query"]); DS.append(vinfo.get("delta_S", 0.0))
        S.append(state.copy()); Uex.append(u); D.append(d); C.append(c); MC.append(min_cost)
        T_ctrl.append(t2 - t1); T_sense.append(t1 - t0); T_mppi.append(t2 - t1b); T_carrot.append(t1b - t1)
        if c <= 0.0:
            outcome = "collision"
            break
        if np.hypot(*(state[:2] - goal[:2])) < goal_tol:
            outcome = "goal"
            break
        if verbose and k % 500 == 0:
            print(f"  t={t:6.1f}s  pos=({state[0]:6.2f},{state[1]:6.2f})  v={u[0]:.2f}  clr={c:.2f}  "
                  f"ctrl {np.median(T_ctrl[-50:]) * 1e3:.1f} ms")

    S = np.array(S); Uex = np.array(Uex)
    path_len = float(np.sum(np.linalg.norm(np.diff(np.vstack([start[None, :2], S[:, :2]]), axis=0), axis=1)))
    summary = dict(
        outcome=outcome, time_s=float(len(S) * dt), path_length_m=path_len,
        straight_line_m=float(np.hypot(*(goal[:2] - start[:2]))),
        mean_speed=float(Uex[:, 0].mean()), min_clearance_m=float(np.min(C)) if world is not None else None,
        n_emergency_stops=n_estop,
        v_range=[float(Uex[:, 0].min()), float(Uex[:, 0].max())],
        w_range=[float(Uex[:, 1].min()), float(Uex[:, 1].max())],
        ms_ctrl_median=float(np.median(T_ctrl) * 1e3), ms_ctrl_p95=float(np.percentile(T_ctrl, 95) * 1e3),
        ms_sense_median=float(np.median(T_sense) * 1e3),
        ms_mppi_median=float(np.median(T_mppi) * 1e3), ms_mppi_p95=float(np.percentile(T_mppi, 95) * 1e3),
        ms_carrot_median=float(np.median(T_carrot) * 1e3), ms_carrot_p95=float(np.percentile(T_carrot, 95) * 1e3),
        disturbance=dist.kind, disturbance_frame=dist.frame if dist.kind != "worst_case" else "robot",
        controller=cfg.name, robot_radius=robot_radius)
    if Vs:
        Va, Fa = np.array(Vs), np.array(Fon)
        summary.update(
            V_min=float(Va.min()), V_start=float(Va[0]), frac_V_below_0=float((Va <= 0).mean()),
            filter=None if safety_filter is None else safety_filter.mode,
            filter_threshold=None if safety_filter is None else safety_filter.threshold,
            delta_S_median=float(np.median(DS)), delta_S_p90=float(np.percentile(DS, 90)), delta_S_max=float(np.max(DS)),
            filter_on_frac=float(Fa.mean()), filter_switches=int(np.abs(np.diff(Fa.astype(int))).sum()),
            ms_encode_median=float(np.median(T_enc) * 1e3), ms_encode_p95=float(np.percentile(T_enc, 95) * 1e3),
            ms_value_median=float(np.median(T_val) * 1e3), ms_value_p95=float(np.percentile(T_val, 95) * 1e3))
    log = dict(states=S, controls=Uex, disturbance=np.array(D), clearance=np.array(C), min_cost=np.array(MC),
               start=start, goal=goal, dt=dt, frames=frames, route=None if route is None else route.points,
               V=np.array(Vs), grad=np.array(Gs), filter_on=np.array(Fon), u_nom=np.array(Unom), delta_S=np.array(DS))
    if log_full:
        log.update(t_sense=np.array(T_sense, np.float32), t_carrot=np.array(T_carrot, np.float32), t_mppi=np.array(T_mppi, np.float32),
                   t_encode=np.array(T_enc, np.float32), t_value=np.array(T_val, np.float32),
                   target=np.array(TG, np.float32), route_progress=np.array(PR, np.int32),
                   route_arclength=None if route is None else route.s.astype(np.float32),
                   z=np.array(ZS), mppi_stats=np.array(MP, np.float32),
                   mppi_stats_columns=["cost_min", "cost_mean", "cost_median", "cost_max", "effective_sample_size", "share_samples_in_collision"],
                   extras={kk: np.array(vv, np.float32) for kk, vv in EX.items()},
                   robot_radius=robot_radius, goal_tol=goal_tol, max_time=max_time,
                   config={kk: (vv if isinstance(vv, (int, float, str, bool, tuple, list)) else str(vv)) for kk, vv in cfg.__dict__.items()})
    if route is not None:
        summary.update(route_length_m=route.length)
    return log, summary


# ---------------------------------------------------------------- fast sensing
class RasterSensor:
    """Fast stand-in for simenv.sensing.local_occupancy(world, pose, mode="crop"): the occupancy of each ego-window
    cell centre is read (nearest neighbour) from a global raster of the world at `res` (default 1 cm), cached
    next to the world file. Validated against the exact crop by scripts/s3_check_raster_sensor.py."""

    def __init__(self, world, world_path, res=0.01, pad=5.0):
        """pad [m]: the raster extends this far beyond the map on every side. Obstacles may overhang the map edge
        (their centres are inside, their bodies are not), and the exact geometry used for collisions includes those
        parts. Without the padding the window read them as free (fixed 2026-11-30; a window reaches at most 3.6 m
        beyond the robot)."""
        import os
        from simenv import sensing
        self.sensing, self.res = sensing, res
        cache = os.path.splitext(world_path)[0] + f"_occ{int(round(res * 1000))}mm_pad{int(round(pad))}m.npz"
        if os.path.exists(cache):
            z = np.load(cache)
            self.occ, self.x0 = z["occ"], float(z["x0"])
        else:
            occ, ax = world.rasterize(res, pad=pad)
            self.occ, self.x0 = occ, float(ax[0])
            np.savez_compressed(cache, occ=occ, x0=self.x0)
        self.n = self.occ.shape[0]

    def __call__(self, world, pose):
        P = self.sensing.window_world_points(pose)
        i = np.rint((P[:, 0] - self.x0) / self.res).astype(np.int64)
        j = np.rint((P[:, 1] - self.x0) / self.res).astype(np.int64)
        ok = (i >= 0) & (j >= 0) & (i < self.n) & (j < self.n)
        out = np.zeros(len(P), bool)                      # beyond the padded raster: free (nothing is out there)
        out[ok] = self.occ[i[ok], j[ok]]
        return out.reshape(100, 100)
