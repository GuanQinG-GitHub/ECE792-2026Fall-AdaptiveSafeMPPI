"""Controller settings for Stage 3 (plan v2) and a factory that builds an MPPI_Controller from them.

Start values follow log-MPPI_ros (commit ddc71ea, launch/mppi_launcher.launch, resources/mppi_params_sim.yaml),
with the control bounds of the AdaptiveSF value function: v in [0, 1] m/s, omega in [-1, 1] rad/s (hard clip).
"""
from dataclasses import dataclass, field, replace
from typing import Tuple

import numpy as np

# Control bounds used to train the value function (value_net_16000env.pt -> info.dynamics)
V_BOUNDS = (0.0, 1.0)
W_BOUNDS = (-1.0, 1.0)
D_MAX = (0.1, 0.1, 0.1)        # disturbance box (d_x, d_y, d_theta), used only by the simulator


def normal2logn(m, v):
    """log-MPPI_ros utils.Normal2LogN: mean and std of a log-normal whose underlying normal is N(m, v).
    log-MPPI_ros passes the result to pycuda gen_log_normal(mean, sigma), which takes them as the parameters of
    the underlying normal; we keep exactly that behaviour."""
    mu = np.exp(m + 0.5 * v)
    sigma = np.sqrt(np.exp(2 * m + v) * (np.exp(v) - 1))
    return float(mu), float(sigma)


@dataclass(frozen=True)
class MPPIConfig:
    name: str
    noise_type: str                       # "normal" (MPPI) or "nln" (log-MPPI)
    std_n: Tuple[float, float]
    lambda_: float
    weights: Tuple[float, float, float] = (5.0, 5.0, 2.0)   # log-MPPI_ros setting for v_max <= 1 m/s
    obstacles: bool = False               # ego-window crash cost on/off
    inflation: float = 0.10               # m added to the 0.25 m robot radius for the crash cost
    collision_cost: float = 1e7
    rate_hz: float = 50.0
    horizon_s: float = 6.0
    num_samples: int = 2496
    exploration_variance: float = 1200.0  # nu in the control cost
    sg_window: int = 51
    sg_order: int = 3
    u_min: Tuple[float, float] = (V_BOUNDS[0], W_BOUNDS[0])
    u_max: Tuple[float, float] = (V_BOUNDS[1], W_BOUNDS[1])
    heading_switch_m: float = 0.4         # inside this radius, track the goal's final heading
    # Heading target far from the goal (log-MPPI_ros has both modes):
    #   "free"    = without_heading: target = current heading (turning is only penalised), repo default
    #   "bearing" = target = direction to the goal, heading weight = bearing_weight (repo: 60)
    heading_mode: str = "bearing"         # Stage 3 default: "free" deadlocks for goals behind (v >= 0, no reverse)
    bearing_weight: float = 60.0
    brake_fraction: float = 0.0           # share of braking samples (v scaled by alpha in (0,1)); 0 = log-MPPI_ros
    crash_model: str = "repo"             # "repo" (log-MPPI_ros flat 1e7 in r + inflation; Stage 3 default) or
                                          # "absorbing" (soft margin + graded contact + absorbing deep penetration)
    contact_buffer: float = 0.02          # m beyond r that counts as contact in the sensed SDF
    margin_weight: float = 1e6            # soft margin penalty weight (per m^2 of depth)
    contact_weight: float = 1e8           # contact band penalty (per m of depth)
    absorb_dist: float = 0.15             # sensed SDF at which a rollout counts as driven through (absorbing)

    @property
    def nln_params(self):
        return normal2logn(0.0, float(np.mean(self.std_n))) if self.noise_type == "nln" else None

    @property
    def R(self):
        return self.lambda_ / np.asarray(self.std_n, dtype=np.float32)


LOG_MPPI = MPPIConfig("log-MPPI", "nln", (0.045, 0.047), 0.169, obstacles=True)
NOMINAL_MPPI = MPPIConfig("nominal MPPI", "normal", (0.152, 0.166), 0.572, obstacles=False)
CONFIGS = {"log_mppi": LOG_MPPI, "nominal": NOMINAL_MPPI}


def make_controller(cfg: MPPIConfig, seed=None, **overrides):
    """Build (controller, robot) for a config. overrides: any MPPIConfig field."""
    from .mppi import MPPI_Controller
    from .unicycle import Unicycle
    cfg = replace(cfg, **overrides) if overrides else cfg
    robot = Unicycle(obstacles=cfg.obstacles, inflation=cfg.inflation, collision_cost=cfg.collision_cost,
                     crash_model=cfg.crash_model, contact_buffer=cfg.contact_buffer, margin_weight=cfg.margin_weight,
                     contact_weight=cfg.contact_weight, absorb_dist=cfg.absorb_dist)
    ctrl = MPPI_Controller(robot.state_dim, robot.control_dim, cfg.num_samples, cfg.horizon_s, cfg.rate_hz,
                           cfg.exploration_variance, robot.cuda_kinematics(), robot.cuda_state_cost(),
                           SG_window=cfg.sg_window, SG_PolyOrder=cfg.sg_order, lambda_=cfg.lambda_,
                           noise_type=cfg.noise_type, nln_params=cfg.nln_params,
                           u_min=cfg.u_min, u_max=cfg.u_max, seed=seed, brake_fraction=cfg.brake_fraction)
    ctrl.reset_controls()
    return ctrl, robot, cfg


def cost_params(cfg: MPPIConfig, state, goal):
    """[std_n, R, weights, targets] for compute_control (log-MPPI_ros heading rules, see heading_mode)."""
    targets = np.zeros(4, np.float32); targets[:3] = goal[:3]              # 4th state = crash flag (weight 0)
    weights = np.zeros(4, np.float32); weights[:3] = cfg.weights
    if np.hypot(goal[0] - state[0], goal[1] - state[1]) > cfg.heading_switch_m:
        if cfg.heading_mode == "free":
            targets[2] = state[2]
        else:
            targets[2] = np.arctan2(goal[1] - state[1], goal[0] - state[0])
            weights[2] = cfg.bearing_weight
    return [np.asarray(cfg.std_n, np.float32), cfg.R, weights, targets]
