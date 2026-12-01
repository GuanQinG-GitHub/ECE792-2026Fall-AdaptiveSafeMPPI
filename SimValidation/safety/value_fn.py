"""Value function at the robot state (Stage 4).

Each control step: occupancy of the 5 m ego window -> SDF with the closed border (README 2.3) -> VAE latent z ->
V and grad V = (V_x, V_y, V_theta) at the robot state. The window is sensed at the current pose, so the robot is
at (0, 0, 0) in the window frame and (V_x, V_y) are along / across the robot heading.

Trained conventions (AdaptiveSF/README.md 1.3): V = max_u min_d min_{t in [0, 6 s]} (SDF - 0.25 m), no discount;
Dubins car, v in [0, 1], omega in [-1, 1], |d_x|, |d_y| <= 0.1 m/s and |d_theta| <= 0.1 rad/s along the window axes.

At the window origin (cos theta = 1, sin theta = 0):   dV/dt = V_x (v + d_x) + V_y d_y + V_theta (omega + d_theta)
    safe control            u_safe = (v_max if V_x > 0 else v_min, omega_max * sign(V_theta))      maximises dV/dt
    worst-case disturbance  d*     = -d_max * sign(grad V)   (robot frame)                         minimises dV/dt
"""
import time

import numpy as np
from scipy.ndimage import distance_transform_edt

from simenv import sensing
from simenv.sensing import am

ORIGIN = np.zeros((1, 3), np.float32)


_X, _Y = np.meshgrid(sensing.AX, sensing.AX, indexing="ij")
_INNER = np.maximum(np.abs(_X), np.abs(_Y)) < 2.0                      # at least 0.5 m from the closed border


def obstacle_sdf(occ, cell=sensing.CELL):
    """SDF of the obstacles alone (no window border), from the occupancy grid."""
    if not occ.any():
        return np.full(occ.shape, 10.0, np.float32)
    d_out = distance_transform_edt(~occ) * cell - cell / 2
    d_in = distance_transform_edt(occ) * cell - cell / 2
    return np.where(occ, -d_in, d_out).astype(np.float32)


class ValueFn:
    """thicken: margin for the VAE decoding error, applied to the encoder input (the value network only sees z).
         None      : none (Stage 4 steps 1-3)
         a number  : the sensed obstacles are thickened by that many metres before encoding
         "online"  : decode once, read the worst place where the decoded obstacle is thinner than the sensed one
                     (decoded - sensed SDF, cells with sensed SDF in 0.10-0.50 m, away from the border; capped at
                     `thicken_cap`), thicken the sensed obstacles by that amount and encode again.
       Only the obstacles are thickened, never the window border."""

    def __init__(self, device="cuda:0", thicken=None, thicken_cap=0.10, log_extras=False):
        self.vae = am.load_vae(device=device)
        self.net = am.load_value_net(device=device)
        self.thicken, self.thicken_cap = thicken, thicken_cap
        self.log_extras = log_extras          # record extra numbers every step (computed outside the timed parts)
        self.at_robot(np.zeros((sensing.N, sensing.N), bool))          # warm-up (cuDNN, autograd)

    def encode_with_margin(self, occ):
        """Returns (z, delta_S used [m])."""
        s = sensing.sdf_from_occupancy(occ)
        self._cache = dict(s=s)                                        # reused by extras()
        if self.thicken is None:
            z0 = am.encode_sdf(self.vae, s)
            self._cache["z0"] = z0
            return z0, 0.0
        if self.thicken == "online":
            z0 = am.encode_sdf(self.vae, s)
            dec = am.decode_latent(self.vae, z0)[0].cpu().numpy()
            self._cache.update(z0=z0, dec0=dec)
            m = _INNER & (s > 0.10) & (s < 0.50)
            delta = float(np.clip((dec - s)[m].max(), 0.0, self.thicken_cap)) if m.any() else 0.0
            if delta <= 0.0:
                return z0, 0.0
        else:
            delta = float(self.thicken)
        s_in = np.minimum(obstacle_sdf(occ) - delta, s)                # thicker obstacles, same border
        return am.encode_sdf(self.vae, s_in), delta

    def encode(self, occ):
        """occ[ix, iy] (True = occupied) of the ego window -> latent z [1, 64]."""
        return am.encode_sdf(self.vae, sensing.sdf_from_occupancy(occ))

    def query(self, z, states):
        """V [N] and grad [N, 3] at window-frame states [N, 3]."""
        return am.value_and_gradient(self.net, z, np.asarray(states, np.float32))

    def at_robot(self, occ, state=None):
        """V and grad V at the robot (window origin), with the time of each piece. `state` (world pose) is not
        needed here; it is part of the interface for value functions that are not re-sensed (FrozenValueFn)."""
        t0 = time.time()
        z, delta = self.encode_with_margin(occ)
        z.sum().item()                                                 # wait for the GPU: honest timing
        t1 = time.time()
        v, g = self.query(z, ORIGIN)
        t2 = time.time()
        out = dict(V=float(v[0]), grad=g[0].astype(float), z=z, t_encode=t1 - t0, t_query=t2 - t1, delta_S=delta)
        if self.log_extras:
            out.update(self.extras(occ, z))
            out["t_extras"] = time.time() - t2
        return out

    def extras(self, occ, z_used):
        """Numbers for later analysis; not used by the controller, the filter or the disturbance.
        plain = without obstacle thickening."""
        ch = getattr(self, "_cache", {})
        s = ch["s"] if "s" in ch else sensing.sdf_from_occupancy(occ)
        z0 = ch["z0"] if "z0" in ch else am.encode_sdf(self.vae, s)
        dec0 = ch["dec0"] if "dec0" in ch else am.decode_latent(self.vae, z0)[0].cpu().numpy()
        same = z0 is z_used                                            # no thickening applied at this step
        vp, gp = self.query(z0, ORIGIN)
        m = _INNER & (s > 0.10) & (s < 0.50)
        e = (dec0 - s)[m]
        dec_used = dec0 if same else am.decode_latent(self.vae, z_used)[0].cpu().numpy()
        c = slice(49, 51)
        return dict(V_plain=float(vp[0]), grad_plain=gp[0].astype(float), sdf_sensed_robot=float(s[c, c].mean()),
                    sdf_dec_plain_robot=float(dec0[c, c].mean()), sdf_dec_used_robot=float(dec_used[c, c].mean()),
                    thin_worst=float(e.max()) if e.size else 0.0, thin_p99=float(np.percentile(e, 99)) if e.size else 0.0,
                    fat_median=float(np.median(e)) if e.size else 0.0, n_occupied_cells=int(occ.sum()),
                    sdf_sensed_min_1m=float(s[np.hypot(_X, _Y) < 1.0].min()))


def u_safe(grad, u_min, u_max):
    """Control that maximises dV/dt at the window origin."""
    return np.array([u_max[0] if grad[0] > 0 else u_min[0],
                     u_max[1] if grad[2] > 0 else (u_min[1] if grad[2] < 0 else 0.0)], float)


def worst_case_d(grad, d_max):
    """Disturbance (d_x, d_y, d_theta) in the ROBOT frame that minimises dV/dt over the box |d_i| <= d_max_i."""
    return -np.asarray(d_max, float) * np.sign(grad)


def robot_to_world(d, theta):
    """Rotate the translational part of a robot-frame disturbance into the world frame."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([c * d[0] - s * d[1], s * d[0] + c * d[1], d[2]])


class FrozenValueFn:
    """Value function of ONE window, sensed once at pose0 and then kept fixed (analysis only, Stage 4 step 1).

    The HJ problem the network was trained on is defined on a fixed window. With this class the robot moves inside
    that window: V and grad V are evaluated at its pose relative to pose0, and the worst-case disturbance is
    d* = -d_max * sign(grad V) along the WINDOW axes (the box the value function was trained with)."""

    def __init__(self, vf, occ0, pose0, d_max=(0.1, 0.1, 0.1)):
        self.vf, self.pose0, self.d_max = vf, np.asarray(pose0, float), np.asarray(d_max, float)
        self.z = vf.encode(occ0)

    def rel(self, state):
        xy = sensing.world_to_ego(self.pose0, np.asarray(state[:2], float))
        th = state[2] - self.pose0[2]
        return np.array([xy[0], xy[1], np.arctan2(np.sin(th), np.cos(th))], np.float32)

    def at_robot(self, occ, state):
        t0 = time.time()
        r = self.rel(state)
        v, g = self.vf.query(self.z, r[None])
        g = g[0].astype(float)
        c, s = np.cos(r[2]), np.sin(r[2])
        grad_robot = np.array([c * g[0] + s * g[1], -s * g[0] + c * g[1], g[2]])     # along / across the heading
        d_win = -self.d_max * np.sign(g)                                               # box along the window axes
        return dict(V=float(v[0]), grad=grad_robot, grad_window=g, z=self.z, rel=r,
                    d_world=robot_to_world(d_win, self.pose0[2]), inside=bool(np.all(np.abs(r[:2]) < sensing.HALF)),
                    t_encode=0.0, t_query=time.time() - t0)
