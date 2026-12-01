"""Stage 4 / step 3: why do runs WITH the filter still collide, or stop without arriving?

For every filtered run it reads the log and reports, for collisions: whether LRSF was on at the collision, for how long
it had been on without interruption, V when it last switched on, the largest one-step drop of V just before that,
V and the decoded / true SDF at the collision, and what the robot was doing. For runs that did not arrive: how much
of the time LRSF was on and how far the robot moved in the last 30 s.

    python scripts/s4_step3_failures.py      -> results/stage4/step3/failures.json
"""
import glob
import json
import os
import pickle
import sys

import numpy as np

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
DT = 0.02


def dec_sdf(pose):
    z = am.encode_sdf(vf.vae, sensing.sdf_from_occupancy(sensor(world, pose)))
    return float(am.decode_latent(vf.vae, z)[0][49:51, 49:51].mean())


rows = []
for f in sorted(glob.glob(os.path.join(O, "logs", "*_lrsf*_task*.pkl"))):
    D = pickle.load(open(f, "rb")); L, s = D["log"], D["summary"]
    name = os.path.basename(f)[:-4]
    V, on, g, U, S = L["V"], L["filter_on"].astype(bool), L["clearance"], L["controls"], L["states"]
    eps = s["filter_threshold"]; n = len(V)
    r = dict(name=name, outcome=s["outcome"], eps=eps, disturbance=s["disturbance"], task=s["task"], time_s=s["time_s"],
             filter_on_frac=float(on.mean()))
    if s["outcome"] == "collision":
        k = n - 1
        j = k
        while j > 0 and on[j]:
            j -= 1
        k_on = j + 1 if not on[j] else 0                      # start of the last uninterrupted LRSF phase
        on_at_end = bool(on[k])
        if not on_at_end:
            k_on = max(k - 100, 0)                             # filter off: look at the last 2 s instead
        pre = max(k_on - 1, 0)
        S0 = np.vstack([D["task"]["start"][:3], S])           # pose before step i = S0[i]
        r.update(lrsf_on_at_collision=on_at_end, t_on_before_collision=float((k - k_on + 1) * DT) if on_at_end else 0.0,
                 V_at_switch=float(V[k_on]) if on_at_end else None, V_before_switch=float(V[pre]) if on_at_end else None,
                 g_at_switch=float(g[pre]) if on_at_end else None,
                 speed_before_switch=float(U[pre, 0]) if on_at_end else float(U[k, 0]),
                 V_at_collision=float(V[k]), V_min_last_phase=float(V[k_on:].min()), V_max_last_phase=float(V[k_on:].max()),
                 frac_V_neg_last_phase=float((V[k_on:] <= 0).mean()),
                 dec_sdf_at_collision=dec_sdf(S[k]), true_sdf_at_collision=float(g[k] + 0.25),
                 dec_sdf_before=dec_sdf(S0[k]), v_mean_last_phase=float(U[k_on:, 0].mean()),
                 w_switches_last_phase=int((np.diff(np.sign(U[k_on:, 1])) != 0).sum()),
                 moved_last_phase=float(np.hypot(*(S[k, :2] - S0[k_on, :2]))),
                 dist_last_2s=float(np.hypot(*(S[k, :2] - S[max(k - 100, 0), :2]))),
                 on_frac_last_5s=float(on[max(k - 250, 0):].mean()), V_min_last_5s=float(V[max(k - 250, 0):].min()),
                 switches_last_5s=int(np.abs(np.diff(on[max(k - 250, 0):].astype(int))).sum()))
        if not on_at_end:
            kind = "filter off at the collision"
        elif r["V_at_switch"] <= -0.005 and r["t_on_before_collision"] <= 3.0:
            kind = "late switch"
        else:
            kind = "safe control held, pushed in"
        r["kind"] = kind
    elif s["outcome"] == "timeout":
        m = min(n, 1500)
        r.update(moved_last_30s=float(np.hypot(*(S[-1, :2] - S[-m, :2]))), on_frac_last_30s=float(on[-m:].mean()),
                 V_median_last_30s=float(np.median(V[-m:])), V_max_last_30s=float(V[-m:].max()),
                 final_dist_to_goal=s["final_dist_to_goal"], g_min=float(g.min()),
                 v_mean_last_30s=float(U[-m:, 0].mean()), switches_last_30s=int(np.abs(np.diff(on[-m:].astype(int))).sum()),
                 dec_sdf_end=dec_sdf(S[-1]), true_sdf_end=float(g[-1] + 0.25))
    rows.append(r)
    if s["outcome"] != "goal":
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
json.dump(rows, open(os.path.join(O, "failures.json"), "w"), indent=1)
