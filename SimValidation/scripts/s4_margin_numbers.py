"""Numbers for judging a conservative margin on the decoded SDF and on the value prediction (2026-11-30).

(1) The 5 example environments (the only data here with DP labels): error distributions of the value network against
    DP on the true SDF and on the decoded SDF, and of the decoded SDF against the true SDF.
(2) The forest (no DP labels): decoded minus true SDF, and V minus the true clearance at the robot, along the 60
    step 3 runs.
(3) Cost of a margin: share of the steps of the successful log-MPPI runs (no disturbance, no filter) with V <= margin.

    python scripts/s4_margin_numbers.py   -> results/stage4/step3/margin_numbers.json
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
vf = ValueFn()
Q = [50, 90, 95, 99, 99.9, 100]
q = lambda a: {str(p): float(np.percentile(a, p)) for p in Q}
out = {}

# ---- (1) examples
ev, ed, es, band_ev, band_ed = [], [], [], [], []
for f in sorted(glob.glob(os.path.join(ROOT, "..", "AdaptiveSF", "examples", "env_*.npz"))):
    ex = np.load(f)
    z = am.encode_sdf(vf.vae, ex["sdf"])
    V = am.value_on_grid(vf.net, z)
    dec = am.decode_latent(vf.vae, z)[0].cpu().numpy()
    ok = ex["value_dp"] > -0.249                                  # labels are clipped at -0.25
    okd = ex["value_dp_decoded"] > -0.249
    ev.append((V - ex["value_dp"])[ok]); ed.append((V - ex["value_dp_decoded"])[okd])
    b = np.abs(ex["value_dp"]) < 0.10; bd = np.abs(ex["value_dp_decoded"]) < 0.10
    band_ev.append((V - ex["value_dp"])[b]); band_ed.append((V - ex["value_dp_decoded"])[bd])
    m = (ex["sdf"] > 0.10) & (ex["sdf"] < 0.50)
    es.append((dec - ex["sdf"])[m])
ev, ed, es, band_ev, band_ed = map(np.concatenate, (ev, ed, es, band_ev, band_ed))
out["examples"] = dict(n_states=int(len(ev)),
                       V_minus_DPtrue=q(ev), V_minus_DPdecoded=q(ed),
                       V_minus_DPtrue_near_boundary=q(band_ev), V_minus_DPdecoded_near_boundary=q(band_ed),
                       decoded_minus_true_sdf_band=q(es), frac_dec_thinner_2cm=float((es > 0.02).mean()),
                       false_safe_after_margin={str(m): float(((np.concatenate([band_ev]) - m) > 0).mean()) for m in (0, 0.02, 0.045, 0.06, 0.08, 0.10)})
print("examples", json.dumps(out["examples"], indent=0)[:1500])

# ---- (2) forest
world = World.load(os.path.join(ROOT, "worlds", "forest_seed0.json")); sensor = RasterSensor(world, os.path.join(ROOT, "worlds", "forest_seed0.json"))
rng = np.random.default_rng(0)
dv, ds, vs, gs = [], [], [], []
band = []
logs = sorted(glob.glob(os.path.join(O, "logs", "*.pkl")))
for f in logs:
    L = pickle.load(open(f, "rb"))["log"]
    n = len(L["V"])
    idx = np.unique(rng.integers(1, n, size=min(60, n - 1))) if n > 2 else []
    for k in idx:
        pose = L["states"][k - 1]                                  # pose before step k
        occ = sensor(world, pose)
        zz = am.encode_sdf(vf.vae, sensing.sdf_from_occupancy(occ))
        dec = am.decode_latent(vf.vae, zz)[0].cpu().numpy()
        g_true = L["clearance"][k - 1]                              # true SDF - 0.25 at that pose
        ds.append(dec[49:51, 49:51].mean() - 0.25 - g_true); dv.append(L["V"][k] - g_true); vs.append(L["V"][k]); gs.append(g_true)
        if rng.random() < 0.12:                                     # whole-window comparison for a subset
            tr = sensing.exact_window_sdf(world, pose)
            X, Y = np.meshgrid(sensing.AX, sensing.AX, indexing="ij")
            m = (tr > 0.10) & (tr < 0.50) & (np.maximum(np.abs(X), np.abs(Y)) < 2.0)      # away from the closed border
            band.append((dec - tr)[m])
dv, ds, vs, gs = map(np.array, (dv, ds, vs, gs)); band = np.concatenate(band)
near = gs < 0.15
out["forest"] = dict(n_states=int(len(dv)), decoded_minus_true_at_robot=q(ds), decoded_minus_true_at_robot_near=q(ds[near]),
                     decoded_minus_true_band_cells=q(band), n_band_cells=int(len(band)),
                     frac_band_thinner_2cm=float((band > 0.02).mean()), frac_band_thinner_5cm=float((band > 0.05).mean()),
                     frac_band_fatter_10cm=float((band < -0.10).mean()), frac_band_fatter_20cm=float((band < -0.20).mean()),
                     V_minus_true_clearance=q(dv), V_minus_true_clearance_near=q(dv[near]), n_near=int(near.sum()),
                     frac_V_above_true=float((dv > 0).mean()), frac_V_above_true_near=float((dv[near] > 0).mean()))
print("forest", json.dumps(out["forest"], indent=0)[:1800])

# ---- (3) cost of a margin on runs that succeed without it
cost = {}
for ctl in ("log_mppi",):
    Vall, per = [], []
    for t in range(5):
        L = pickle.load(open(os.path.join(O, "logs", f"{ctl}_none_task{t}.pkl"), "rb"))["log"]
        Vall.append(L["V"]); per.append(L["V"])
    Vall = np.concatenate(Vall)
    for m in (0.0, 0.005, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20):
        cost[str(m)] = dict(frac_steps=float((Vall <= m).mean()), tasks_touched=int(sum((p <= m).any() for p in per)),
                            longest_stretch_s=float(max(max((len(s) for s in "".join("1" if x else "0" for x in (p <= m)).split("0")), default=0) for p in per) * 0.02))
    out["cost_log_mppi_none"] = dict(V_quantiles={str(p): float(np.percentile(Vall, p)) for p in (1, 5, 10, 25, 50)}, by_margin=cost)
print("cost", json.dumps(out["cost_log_mppi_none"], indent=0))
json.dump(out, open(os.path.join(O, "margin_numbers.json"), "w"), indent=1)
