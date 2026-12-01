"""Stage 4 / step 2: LRSF in the closed loop, basic tests.

World A: one disc (r = 0.5 m) at (6, 0) between start (0, 0, 0) and goal (12, 0). World B: empty.
Controllers: a constant command (v = 1, w = 0), the nominal MPPI (ignores obstacles) and log-MPPI; no global route.
Rules (2026-11-29): collision when the true SDF at the robot <= 0.25 m; LRSF applies u_safe when V <= +0.005 m.
No real-time budget: every piece runs to completion and is timed.

    python scripts/s4_step2_one_obstacle.py run     -> results/stage4/step2/{runs.json, logs.pkl}
    python scripts/s4_step2_one_obstacle.py plot    -> results/stage4/step2/{one_obstacle.png, open_space.png}
"""
import json
import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results", "stage4", "step2")
R, EPS = 0.25, 0.005
START, GOAL = (0.0, 0.0, 0.0), (12.0, 0.0, 0.0)
CASES = [  # name, world, controller, filter, disturbance
    ("const_alone_none", "disc", "const", False, "none"),
    ("const_lrsf_none", "disc", "const", True, "none"),
    ("const_lrsf_worst", "disc", "const", True, "worst_case"),
    ("nominal_alone_none", "disc", "nominal", False, "none"),
    ("nominal_lrsf_none", "disc", "nominal", True, "none"),
    ("nominal_lrsf_worst", "disc", "nominal", True, "worst_case"),
    ("logmppi_alone_worst", "disc", "log_mppi", False, "worst_case"),
    ("logmppi_lrsf_none", "disc", "log_mppi", True, "none"),
    ("logmppi_lrsf_worst", "disc", "log_mppi", True, "worst_case"),
    ("open_nominal_lrsf_none", "empty", "nominal", True, "none"),
    ("open_nominal_lrsf_worst", "empty", "nominal", True, "worst_case"),
    ("open_logmppi_lrsf_worst", "empty", "log_mppi", True, "worst_case"),
]
# extra variant (not the agreed setting): a threshold larger than the change of V in one 20 ms step
EPS_BIG = 0.05
EXTRA = [(n.replace("_lrsf_", "_lrsf05_"), w, c, f, d) for n, w, c, f, d in CASES if f and w == "disc"] + \
        [("open_nominal_lrsf05_worst", "empty", "nominal", True, "worst_case")]
TITLE = {"const": "constant command v = 1, w = 0", "nominal": "nominal MPPI", "log_mppi": "log-MPPI"}


class ConstCtrl:
    """Drives straight ahead at full speed; same interface as MPPI_Controller where run_episode needs it."""
    num_timesteps, control_dim = 1, 2

    class _Arr(np.ndarray):                                # stands in for the GPU sample array (frame log)
        def get(self):
            return np.asarray(self)

    def __init__(self, u=(1.0, 0.0)):
        self.u, self.U = np.array(u, float), np.zeros((1, 2), np.float32)
        self.du_d = np.zeros(80 * 2, np.float32).view(self._Arr)
        self.optimal_control_sequence = np.zeros((1, 2), np.float32)

    def reset_controls(self):
        pass

    def compute_control(self, state, params):
        return self.u.copy(), 0.0


def run():
    from mppi.configs import CONFIGS, make_controller
    from mppi.sim import Disturbance, RasterSensor, run_episode
    from simenv.shapes import Circle
    from simenv.world import World
    from safety.value_fn import ValueFn
    from safety.lrsf import LRSF

    os.makedirs(OUT, exist_ok=True)
    # the robot starts at the map edge; shift everything into the map so the 1 cm raster covers the window
    OFF = np.array([15.0, 25.0, 0.0])
    worlds = {"disc": World([Circle(6.0 + OFF[0], OFF[1], 0.5)], size=50.0), "empty": World([], size=50.0)}
    sensors = {k: RasterSensor(w, os.path.join(OUT, f"world_{k}.json")) for k, w in worlds.items()}
    vf = ValueFn()
    ctrls = {k: make_controller(CONFIGS[k], seed=0) for k in ("nominal", "log_mppi")}
    ctrls["const"] = (ConstCtrl(), ctrls["nominal"][1], ctrls["nominal"][2])
    summ, logs = {}, {}
    for name, wk, ck, filt, dk in CASES + EXTRA:
        eps = EPS_BIG if "lrsf05" in name else EPS
        ctrl, robot, cfg = ctrls[ck]
        log, s = run_episode(ctrl, robot, cfg, np.array(START) + OFF, np.array(GOAL) + OFF, world=worlds[wk],
                             disturbance=Disturbance(dk, frame="robot"), sensor=sensors[wk], valuefn=vf,
                             safety_filter=LRSF(eps, cfg.u_min, cfg.u_max) if filt else None, robot_radius=R,
                             max_time=40.0, log_every=10 ** 9)
        s.update(name=name, world=wk, ctrl=ck, lrsf=filt, eps=eps if filt else None,
                 max_drop_V_one_step=float(-np.diff(log["V"]).min()), V_end=float(log["V"][-1]),
                 first_filter_t=float(np.argmax(log["filter_on"]) * 0.02) if log["filter_on"].any() else None,
                 dist_to_disc_at_first_filter=float(np.hypot(*(log["states"][max(np.argmax(log["filter_on"]) - 1, 0), :2] - (OFF[:2] + [6.0, 0.0]))) - 0.5 - R)
                 if log["filter_on"].any() and wk == "disc" else None)
        summ[name] = s
        logs[name] = dict(states=log["states"] - OFF, V=log["V"], grad=log["grad"], filter_on=log["filter_on"],
                          u=log["controls"], u_nom=log["u_nom"], clearance=log["clearance"], d=log["disturbance"])
        print(f"{name:26s} {s['outcome']:9s} t={s['time_s']:5.1f}s  min SDF-0.25={s['min_clearance_m']:+.3f}  V_min={s['V_min']:+.3f}  "
              f"filter on {100 * s['filter_on_frac']:5.1f}%  switches {s['filter_switches']:4d}  "
              f"ms: sense {s['ms_sense_median']:.1f} ctrl {s['ms_mppi_median']:.1f} enc {s['ms_encode_median']:.1f} V {s['ms_value_median']:.1f}", flush=True)
    json.dump(summ, open(os.path.join(OUT, "runs.json"), "w"), indent=1)
    pickle.dump(logs, open(os.path.join(OUT, "logs.pkl"), "wb"))


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    summ = json.load(open(os.path.join(OUT, "runs.json")))
    logs = pickle.load(open(os.path.join(OUT, "logs.pkl"), "rb"))
    for fname, names, ttl in (("one_obstacle.png", [c[0] for c in CASES if c[1] == "disc"], "one obstacle, LRSF threshold +0.005 m (agreed setting)"),
                              ("open_space.png", [c[0] for c in CASES if c[1] == "empty"] + ["open_nominal_lrsf05_worst"], "open space"),
                              ("one_obstacle_eps05.png", [c[0] for c in EXTRA if c[1] == "disc"], "one obstacle, EXTRA variant: LRSF threshold +0.05 m")):
        fig, axs = plt.subplots(len(names), 3, figsize=(20, 3.6 * len(names)), gridspec_kw=dict(width_ratios=[1.5, 1, 1]))
        for row, name in zip(np.atleast_2d(axs), names):
            L, s = logs[name], summ[name]
            S, on = L["states"], L["filter_on"]
            t = np.arange(len(L["V"])) * 0.02
            a = row[0]
            if s["world"] == "disc":
                a.add_patch(plt.Circle((6, 0), 0.5, color="0.35"))
                a.add_patch(plt.Circle((6, 0), 0.5 + R, fill=False, ls="--", color="magenta", lw=1.3))
            a.plot(S[:, 0], S[:, 1], "-", color="tab:blue", lw=1.6, label="path, controller's command applied")
            Sm = np.where(on[:, None], S[:, :2], np.nan)
            a.plot(Sm[:, 0], Sm[:, 1], "-", color="tab:green", lw=3, label="path, LRSF applied the safe control")
            a.plot(0, 0, "ks", ms=6); a.plot(12, 0, "r*", ms=13)
            if s["outcome"] == "collision":
                a.plot(*S[-1, :2], "rx", ms=13, mew=3)
            a.set_aspect("equal"); a.set_xlim(-0.5, 12.8); a.set_ylim(-2.6, 2.6); a.grid(alpha=0.3)
            a.set_title(f"{TITLE[s['ctrl']]}{(' + LRSF (%.3f m)' % s['eps']) if s['lrsf'] else ''}, {'worst-case d*' if s['disturbance'] == 'worst_case' else 'no disturbance'}: "
                        f"{s['outcome']} at {s['time_s']:.1f} s", fontsize=10)
            a.legend(loc="lower left", fontsize=7.5)
            b = row[1]
            b.plot(t, L["V"], "-", color="purple", lw=1.6, label="V at the robot")
            b.plot(t + 0.02, L["clearance"], "-", color="magenta", lw=1.6, label="true SDF - 0.25 m")
            b.fill_between(t, -1, 3, where=on, color="tab:green", alpha=0.18, step="mid", label="LRSF on")
            b.axhline(s["eps"] or EPS, color="tab:green", lw=0.9, ls=":", label=f"LRSF threshold {s['eps'] or EPS:+.3f} m"); b.axhline(0, color="k", lw=0.8)
            b.set_ylim(-0.15, min(2.4, float(max(L["V"].max(), 0.6)) + 0.1)); b.set_xlabel("t [s]"); b.set_ylabel("[m]"); b.grid(alpha=0.3)
            b.legend(fontsize=7.5, loc="upper right"); b.set_title(f"smallest true SDF - 0.25 = {s['min_clearance_m']:+.3f} m, smallest V = {s['V_min']:+.3f} m", fontsize=9)
            c = row[2]
            c.plot(t, L["u_nom"][:, 0], "-", color="0.6", lw=1, label="v from the controller")
            c.plot(t, L["u"][:, 0], "-", color="k", lw=1.2, label="v applied")
            c.plot(t, L["u_nom"][:, 1], "-", color="tab:orange", lw=1, alpha=0.6, label="w from the controller")
            c.plot(t, L["u"][:, 1], "-", color="tab:red", lw=1.0, label="w applied")
            c.set_ylim(-1.15, 1.15); c.set_xlabel("t [s]"); c.grid(alpha=0.3); c.legend(fontsize=7.5, ncol=2, loc="lower right")
            c.set_title(f"LRSF on in {100 * s['filter_on_frac']:.1f} % of the steps, {s['filter_switches']} switches", fontsize=9)
        fig.suptitle(f"Stage 4 step 2: LRSF, {ttl}; collision at true SDF <= 0.25 m", fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.975]); fig.savefig(os.path.join(OUT, fname), dpi=90); plt.close(fig)
        print("wrote", fname)


if __name__ == "__main__":
    {"run": run, "plot": plot}[sys.argv[1]]()
