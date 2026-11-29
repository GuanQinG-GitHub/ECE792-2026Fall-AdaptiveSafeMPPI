"""Unicycle (3D Dubins) robot for MPPI, in the conventions of the AdaptiveSF value function.

State s = (x, y, theta, crashed) [m, m, rad, flag], control u = (v, omega) [m/s, rad/s]:
    x' = v cos(theta) + d_x,  y' = v sin(theta) + d_y,  theta' = omega + d_theta
The value function was trained with v in [0, 1], omega in [-1, 1] and |d| <= (0.1, 0.1, 0.1); the hard clip of
the controls lives in mppi.py (u_min / u_max), the disturbance only in the simulator (never inside MPPI rollouts).

Provides, in the style of zsgMPPI's scout.py:
  * cuda_kinematics()  -> CUDA `kinematics(s, u, du, dt)`
  * cuda_state_cost()  -> (CUDA `get_state_cost(...)`, param_getter)
      running cost = sum_i w_i (s_i - target_i)^2  (heading error wrapped to [-pi, pi])
                   + obstacle cost on the sensed SDF of the 5 m ego window (only when obstacles=True;
                     cells outside the window count as free, as in log-MPPI_ros):
          crash_model="absorbing" (Stage 3 default), on the sensed SDF at the rollout centre:
              SDF < r + inflation      : margin_weight * depth^2                (soft margin)
              SDF < r + contact_buffer : + contact_weight * depth              (contact band, steep, graded)
              SDF <= absorb_dist       : crash flag s[3] set; collision_cost on every remaining step
                                         (driving *through* an obstacle is never cheap; the robot can never
                                          start there because the simulator stops at true SDF = r)
          crash_model="repo": log-MPPI_ros cost, collision_cost per step while SDF <= r + inflation
              (flat, non-terminal; see Stage 3 step 3 report for why it fails in a dense forest).
  * numpy versions for the simulator and for plotting rollouts.
"""
import numpy as np
from jinja2 import Template
from scipy.ndimage import distance_transform_edt

WIN_N = 100          # ego window: 100 x 100 cells of 0.05 m, centred on the robot, +x along its heading
WIN_CELL = 0.05
WIN_HALF = WIN_N * WIN_CELL / 2


class Unicycle:
    state_dim = 4            # x, y, theta, crashed flag (flag only used inside the GPU rollouts; start it at 0)
    control_dim = 2

    def __init__(self, obstacles=False, robot_radius=0.25, inflation=0.10, collision_cost=1e7,
                 crash_model="absorbing", contact_buffer=0.02, margin_weight=1e6, contact_weight=1e8,
                 absorb_dist=0.15):
        self.obstacles = obstacles
        self.robot_radius = robot_radius
        self.inflation = inflation
        self.collision_cost = collision_cost
        self.crash_model = crash_model
        self.contact_buffer = contact_buffer
        self.margin_weight = margin_weight
        self.contact_weight = contact_weight
        self.absorb_dist = absorb_dist
        # Ego-window sensed SDF (open border, metres) and the pose it was sensed at
        self.sdf = np.full(WIN_N * WIN_N, 10.0, dtype=np.float32)
        self.blocked = np.zeros(WIN_N * WIN_N, dtype=np.float32)          # SDF <= r + inflation (for plots)
        self.win_pose = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)   # x0, y0, cos(psi0), sin(psi0)

    # ------------------------------------------------------------------ sensing -> GPU grid
    def set_window(self, occ, pose):
        """occ[ix, iy] (True = occupied) sensed at world pose (x, y, psi) -> sensed SDF of the window (open border:
        no obstacle is assumed outside the window, unknown = free). Returns the blocked mask SDF <= r + inflation."""
        if occ.any():
            d_out = distance_transform_edt(~occ) * WIN_CELL - WIN_CELL / 2   # free-cell centre -> obstacle edge
            d_in = distance_transform_edt(occ) * WIN_CELL - WIN_CELL / 2
            sdf = np.where(occ, -d_in, d_out)
        else:
            sdf = np.full(occ.shape, 10.0)
        blocked = sdf <= self.robot_radius + self.inflation
        self.sdf = sdf.astype(np.float32).ravel()                          # [ix, iy] C-order -> ix * N + iy
        self.blocked = blocked.astype(np.float32).ravel()
        self.win_pose = np.array([pose[0], pose[1], np.cos(pose[2]), np.sin(pose[2])], dtype=np.float32)
        return blocked

    def param_getter(self):
        if not self.obstacles:
            return {}
        return {"sdf_grid": self.sdf, "win_pose": self.win_pose}

    # ------------------------------------------------------------------ CUDA code
    def cuda_kinematics(self):
        return Template("""
        __device__ void kinematics(float* s, float* u, float* du, float dt)
        {
            // executed control = u + du (already hard-clipped in the rollout kernel)
            float v = u[0] + du[0];
            float w = u[1] + du[1];
            s[0] += __cosf(s[2]) * v * dt;
            s[1] += __sinf(s[2]) * v * dt;
            s[2] += w * dt;
        }
        """).render()

    def cuda_state_cost(self):
        code = Template("""
        {% if obstacles %}
        __device__ float sdf_grid[{{N}}*{{N}}];
        __device__ __constant__ float win_pose[4];

        // sensed SDF at the rollout centre (nearest cell); outside the window: unknown = free (large value)
        __device__ float get_sdf(float* s)
        {
            float dx = s[0] - win_pose[0];
            float dy = s[1] - win_pose[1];
            float ex =  win_pose[2] * dx + win_pose[3] * dy;     // world -> ego frame of the sensed window
            float ey = -win_pose[3] * dx + win_pose[2] * dy;
            int ix = (int)floorf((ex + {{half}}f) / {{cell}}f);
            int iy = (int)floorf((ey + {{half}}f) / {{cell}}f);
            if (ix < 0 || iy < 0 || ix >= {{N}} || iy >= {{N}}) return 10.0f;
            return sdf_grid[ix * {{N}} + iy];
        }

        __device__ int get_crash(float* s)                     // log-MPPI_ros style indicator (r + inflation)
        {
            return get_sdf(s) <= {{margin_dist}}f;
        }
        {% endif %}

        __device__ float get_state_cost(float* s, float* weights, float* targets, int timestep, int num_timesteps)
        {
            float ex = s[0] - targets[0];
            float ey = s[1] - targets[1];
            float eth = s[2] - targets[2];
            eth = atan2f(__sinf(eth), __cosf(eth));                  // wrapped heading error
            float state_cost = weights[0]*ex*ex + weights[1]*ey*ey + weights[2]*eth*eth;
            {% if obstacles and crash_model == "repo" %}
            if (get_crash(s) > 0) {
                state_cost += {{collision_cost}}f;
            }
            {% elif obstacles %}
            float sd = get_sdf(s);
            if (s[3] > 0.5f || sd <= {{absorb_dist}}f) {           // driven (nearly) through an obstacle:
                s[3] = 1.0f;                                         // absorbing for the rest of the horizon
                state_cost += {{collision_cost}}f;
            } else {
                if (sd < {{margin_dist}}f) {                         // soft margin, grows with depth
                    float e = {{margin_dist}}f - sd;
                    state_cost += {{margin_weight}}f * e * e;
                }
                if (sd < {{contact_dist}}f) {                        // contact band: steep, graded (points outward)
                    state_cost += {{contact_weight}}f * ({{contact_dist}}f - sd);
                }
            }
            {% endif %}
            return state_cost;
        }
        """).render(obstacles=self.obstacles, N=WIN_N, half="%.4f" % WIN_HALF, cell="%.4f" % WIN_CELL,
                    collision_cost="%.1f" % self.collision_cost, crash_model=self.crash_model,
                    contact_dist="%.4f" % (self.robot_radius + self.contact_buffer),
                    margin_dist="%.4f" % (self.robot_radius + self.inflation),
                    margin_weight="%.1f" % self.margin_weight, contact_weight="%.1f" % self.contact_weight,
                    absorb_dist="%.4f" % self.absorb_dist)
        return code, self.param_getter

    # ------------------------------------------------------------------ numpy versions
    @staticmethod
    def step(s, u, dt, d=(0.0, 0.0, 0.0)):
        """One Euler step of the plant, with an optional disturbance d = (d_x, d_y, d_theta)."""
        x, y, th = s
        x = x + (u[0] * np.cos(th) + d[0]) * dt
        y = y + (u[0] * np.sin(th) + d[1]) * dt
        th = th + (u[1] + d[2]) * dt
        return np.array([x, y, np.arctan2(np.sin(th), np.cos(th))], dtype=np.float64)

    @staticmethod
    def rollout(s0, U, dt):
        """States along control sequences. U [..., N, 2] -> states [..., N + 1, 3] (same Euler scheme as CUDA)."""
        U = np.asarray(U, dtype=np.float64)
        shp = U.shape[:-2]
        n = U.shape[-2]
        S = np.empty(shp + (n + 1, 3))
        S[..., 0, :] = s0
        x, y, th = (np.full(shp, s0[i], dtype=np.float64) for i in range(3))
        for k in range(n):
            x = x + np.cos(th) * U[..., k, 0] * dt
            y = y + np.sin(th) * U[..., k, 0] * dt
            th = th + U[..., k, 1] * dt
            S[..., k + 1, 0], S[..., k + 1, 1], S[..., k + 1, 2] = x, y, th
        return S
