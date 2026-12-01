"""Stage 4 / step 1: "collision with the decoded SDF" for the boundary-state runs (Table 4 of the step 1 report).

For every saved run, the window is re-sensed at each pose of the path, encoded and decoded by the VAE, and the decoded
SDF is read at the robot (window origin). A decoded collision = decoded SDF at the robot <= radius at some step of the
run (the run stops early at a true collision or at the goal, so later steps are not counted).

    python scripts/s4_step1_decoded_collisions.py      -> results/stage4/step1/decoded_collisions.json
"""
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

OUT = os.path.join(ROOT, "results", "stage4", "step1")
WORLD = os.path.join(ROOT, "worlds", "forest_seed0.json")
VARIANTS = ["log_mppi|none", "log_mppi|worst_case", "u_safe|worst_case"]

world = World.load(WORLD)
sensor = RasterSensor(world, WORLD)
vf = ValueFn()
res = {}
for name, keep in (("boundary_test", lambda p: "adversarial" not in p["source"]),
                   ("boundary_last", lambda p: "worst_case" in p["source"])):
    paths = [p for p in pickle.load(open(os.path.join(OUT, name + ".pkl"), "rb")) if keep(p)]
    rows = []
    for p in paths:
        for v in VARIANTS:
            r = p["runs"][v]
            S = np.vstack([p["state"][None, :3], r["states"]])
            sd = np.zeros(len(S))
            for k, s in enumerate(S):
                z = am.encode_sdf(vf.vae, sensing.sdf_from_occupancy(sensor(world, s)))
                sd[k] = am.decode_latent(vf.vae, z)[0][49:51, 49:51].mean().item()
            rows.append(dict(i=p["i"], variant=v, true_outcome=r["outcome"], time_s=r["time_s"],
                             dec_sdf_min=float(sd.min()), dec_sdf_start=float(sd[0]),
                             t_dec_024=float(np.argmax(sd <= 0.24) * 0.02) if (sd <= 0.24).any() else None,
                             t_dec_025=float(np.argmax(sd <= 0.25) * 0.02) if (sd <= 0.25).any() else None))
        print(name, p["i"], [(q["variant"].split("|")[0][:5] + "+" + q["variant"].split("|")[1][:5], q["true_outcome"][:4],
                              round(q["dec_sdf_min"], 3)) for q in rows[-3:]], flush=True)
    stat = {}
    for v in VARIANTS:
        R = [q for q in rows if q["variant"] == v]
        stat[v] = dict(n=len(R), true_collisions=sum(q["true_outcome"] == "collision" for q in R),
                       decoded_collisions_r024=sum(q["t_dec_024"] is not None for q in R),
                       decoded_collisions_r025=sum(q["t_dec_025"] is not None for q in R),
                       decoded_at_start_r024=sum(q["dec_sdf_start"] <= 0.24 for q in R),
                       decoded_at_start_r025=sum(q["dec_sdf_start"] <= 0.25 for q in R),
                       true_and_decoded_r024=sum(q["true_outcome"] == "collision" and q["t_dec_024"] is not None for q in R),
                       median_dec_sdf_min=float(np.median([q["dec_sdf_min"] for q in R])))
        print(name, v, stat[v])
    res[name] = dict(stats=stat, rows=rows)
json.dump(res, open(os.path.join(OUT, "decoded_collisions.json"), "w"), indent=1)
