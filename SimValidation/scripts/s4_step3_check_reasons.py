"""Stage 4 / step 3: numbers behind the failure explanations (asked by the user on 2026-11-30).

Collisions with the filter (kinds A, B, C): along the last LRSF phase (or the last 2 s when the filter is off) the
change of V is split into  motion inside the current window  +  window update (re-sensing), and V is compared with
the decoded and the true clearance at the robot.
Stand-stills: grad V, the controller's command, and V / decoded SDF / true SDF along the global route ahead.

    python scripts/s4_step3_check_reasons.py    -> results/stage4/step3/check_reasons.json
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
F = {r["name"]: r for r in json.load(open(os.path.join(O, "failures.json")))}


def rel(a, b):
    xy = sensing.world_to_ego(a, np.asarray(b[:2], float)); th = b[2] - a[2]
    return np.array([xy[0], xy[1], np.arctan2(np.sin(th), np.cos(th))], np.float32)


def window(pose):
    z = am.encode_sdf(vf.vae, sensing.sdf_from_occupancy(sensor(world, pose)))
    return z, am.decode_latent(vf.vae, z)[0].cpu().numpy()


def dec_at(dec, xy):
    i = np.clip(np.rint((xy[:, 0] + 2.475) / 0.05).astype(int), 0, 99); j = np.clip(np.rint((xy[:, 1] + 2.475) / 0.05).astype(int), 0, 99)
    return dec[i, j]


out = dict(collisions=[], standstills=[])
for name, r in sorted(F.items()):
    D = pickle.load(open(os.path.join(O, "logs", name + ".pkl"), "rb")); L = D["log"]
    S0 = np.vstack([np.asarray(D["task"]["start"][:3], float), L["states"]])     # S0[i] = pose before step i
    V, on, g, U, Un, G = L["V"], L["filter_on"].astype(bool), L["clearance"], L["controls"], L["u_nom"], L["grad"]
    n = len(V)
    if r["outcome"] == "collision":
        k = n - 1; j = k
        while j > 0 and on[j]:
            j -= 1
        k0 = (j + 1 if not on[j] else 0) if on[k] else max(k - 100, 0)
        A = np.zeros(k - k0 + 1); B = np.zeros(k - k0 + 1); gd = np.zeros(k - k0 + 1)
        z, dec = window(S0[k0])
        for m, t in enumerate(range(k0, k + 1)):
            gd[m] = dec[49:51, 49:51].mean() - 0.25
            v2, _ = vf.query(z, np.stack([np.zeros(3, np.float32), rel(S0[t], S0[t + 1])]))
            z, dec = window(S0[t + 1])
            v_new, _ = vf.query(z, np.zeros((1, 3), np.float32))
            A[m], B[m] = v2[1] - v2[0], v_new[0] - v2[1]
        gt = np.concatenate([[g[k0 - 1] if k0 > 0 else np.nan], g[k0:k]])       # true SDF - 0.25 at S0[t]
        Vp = V[k0:k + 1]
        pen = 0.1 * np.abs(G[k0:k + 1]).sum(1)
        H = np.maximum(G[k0:k + 1, 0], 0) + np.abs(G[k0:k + 1, 2]) - pen
        row = dict(name=name, kind=r["kind"], eps=r["eps"], phase_s=float((k - k0 + 1) * DT), V_start=float(Vp[0]), V_end=float(Vp[-1]),
                   V_min=float(Vp.min()), dV=float(Vp[-1] - Vp[0]), A=float(A[:-1].sum()), B=float(B[:-1].sum()),
                   g_true_start=float(gt[0]), g_true_end=float(g[k]), g_dec_start=float(gd[0]), g_dec_end=float(gd[-1]),
                   V_minus_gtrue_start=float(Vp[0] - gt[0]), V_minus_gtrue_end=float(Vp[-1] - g[k]),
                   gdec_minus_gtrue_mean=float(np.nanmean(gd - gt)), gdec_minus_gtrue_end=float(gd[-1] - gt[-1]),
                   max_V_minus_gtrue=float(np.nanmax(Vp - gt)), max_V_minus_gdec=float((Vp - gd).max()),
                   v_mean=float(U[k0:k + 1, 0].mean()), w_sign_changes=int((np.diff(np.sign(U[k0:k + 1, 1])) != 0).sum()),
                   heading_change_deg=float(np.degrees(np.unwrap(S0[k0:k + 2, 2])[-1] - S0[k0, 2])),
                   H_median=float(np.median(H)), true_drop=float(gt[0] - g[k]))
        out["collisions"].append(row)
        print("COL", {a: (round(b, 3) if isinstance(b, float) else b) for a, b in row.items()}, flush=True)
    elif r["outcome"] == "timeout" and r["moved_last_30s"] < 0.05:
        p = S0[-1]
        z, dec = window(p)
        Gm, Um = G[-500:].mean(0), Un[-500:].mean(0)
        R = L["route"]; i0 = int(np.argmin(np.linalg.norm(R - p[:2], axis=1)))
        seg = R[i0:i0 + 60]                                                     # about 3 m of route ahead
        loc = sensing.world_to_ego(p, seg); keep = np.all(np.abs(loc) < 2.4, axis=1)
        seg, loc = seg[keep], loc[keep]
        th = np.arctan2(np.gradient(loc[:, 1]), np.gradient(loc[:, 0])) if len(loc) > 2 else np.zeros(len(loc))
        Vr, _ = vf.query(z, np.column_stack([loc, th]).astype(np.float32))
        st = world.sdf(seg, cull_center=p[:2], cull_radius=6.0)
        d_along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(seg, axis=0), axis=1))])
        first_bad = float(d_along[np.argmax(Vr <= r["eps"])]) if (Vr <= r["eps"]).any() else None
        row = dict(name=name, eps=r["eps"], V=float(V[-1]), grad=[float(x) for x in Gm], u_nom=[float(x) for x in Um],
                   rate_no_dist_safe=float(max(Gm[0], 0) + abs(Gm[2])), rate_no_dist_nominal=float(Gm[0] * Um[0] + Gm[2] * Um[1]),
                   true_sdf=float(g[-1] + 0.25), dec_sdf=float(dec[49:51, 49:51].mean()),
                   route_true_sdf_min=float(st.min()), route_dec_sdf_min=float(dec_at(dec, loc).min()),
                   route_V_min=float(Vr.min()), route_V_max=float(Vr.max()), route_frac_V_below_eps=float((Vr <= r["eps"]).mean()),
                   route_first_below_eps_m=first_bad, dist_to_route=float(np.linalg.norm(R[i0] - p[:2])),
                   heading_vs_route_deg=float(np.degrees(th[0])) if len(th) else None, final_dist_to_goal=r["final_dist_to_goal"])
        out["standstills"].append(row)
        print("STILL", {a: (round(b, 3) if isinstance(b, float) else ([round(x, 3) for x in b] if isinstance(b, list) else b)) for a, b in row.items()}, flush=True)
json.dump(out, open(os.path.join(O, "check_reasons.json"), "w"), indent=1)
