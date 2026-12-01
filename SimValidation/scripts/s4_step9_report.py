"""Stage 4 / step 9: build notes/stage4_step9_density_sweep.html from results/stage4/step9/summary.json."""
import json
import os
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = json.load(open(os.path.join(ROOT, "results", "stage4", "step9", "summary.json")))
CC = json.load(open(os.path.join(ROOT, "results", "stage4", "step9", "closest_case.json")))
head = open(os.path.join(ROOT, "notes", "stage4_step7_density.html")).read().split("<main>")[0].replace("Stage 4 Density Scan", "Stage 4 Density Sweep")
NOW = time.strftime("%Y-%m-%d %H:%M"); TS = int(time.time())
HUB = '<p class="hublink" style="margin:%s;font-size:.92rem"><a href="../index.html" style="text-decoration:none;font-weight:600">&larr; Back to the project hub</a></p>'
CAP = '<figcaption style="font-size:.9rem;color:var(--muted);margin-top:4px"><b style="color:var(--fg)">Figure %d.</b> %s</figcaption></figure>'
VARS = ["log_mppi_none", "log_mppi_worst_case", "nominal_lrsf_m_worst_case", "log_mppi_lrsf_m_worst_case"]
F = VARS[2:]


def img(n, f, cap):
    p = f"../results/stage4/step9/{f}?v={TS}"
    return f'<figure id="fig{n}" style="margin:14px 0"><a href="{p}"><img class="fig" src="{p}" alt=""></a>' + CAP % (n, cap)


def vid(n, g, a, b, cap):
    p = f"../results/stage4/step9/gap{g}/videos/{a}__vs__{b}.mp4?v={TS}"
    return f'<figure id="fig{n}" style="margin:14px 0"><video controls preload="metadata" style="width:100%;border-radius:6px;border:1px solid var(--line)" src="{p}"></video>' + CAP % (n, cap)


def cell(q, filt):
    g, c, n = q["goals"], q["collisions"], q["not_arrived"]
    tag = "bad" if c else ("ok" if g == 3 else "warn")
    return f'<span class="tag {tag}">{g} / {c} / {n}</span>'


t1 = t2 = ""
for k, L in S.items():
    t1 += (f"<tr><td><b>{k} m</b></td><td>{L['n_obstacles']}</td><td>{100 * L['occupied']:.1f} %</td><td>{100 * L['free_but_too_narrow']:.0f} %</td>"
           + "".join(f"<td>{cell(L['variants'][v], 'lrsf' in v)}</td>" for v in VARS) + "</tr>\n")
    for v in F:
        R = L["variants"][v]["runs"]; G = [r for r in R if r["outcome"] == "goal"]
        sm = f"{np.mean([r['time_s'] / r['route_length_m'] for r in G]):.2f}" if G else "–"
        t2 += (f"<tr><td>{k} m</td><td>{L['variants'][v]['name']}</td><td>{L['variants'][v]['goals']} of 3</td><td>{min(r['min_clearance'] for r in R):.3f}</td>"
               f"<td>{np.mean([r['filter_on_pct'] for r in R]):.0f} %</td><td>{np.mean([r['standing_pct'] for r in R]):.0f} %</td><td>{sm}</td>"
               f"<td>{100 * np.mean([r['delta_S_median'] for r in R]):.1f} / {100 * np.mean([r['delta_S_p95'] for r in R]):.1f} cm</td>"
               f"<td>{max(r['delta_S_at_cap_pct'] for r in R):.1f} %</td><td>{min(r['V_min'] for r in R):+.3f}</td></tr>\n")

body = f"""<main>
{HUB % '0 0 14px'}
<h1>Stage 4 · Step 9: density sweep toward denser forests</h1>
<p class="sub">Finished {NOW} · plan: <a href="stage4_step9_plan.html">Step 9 plan</a> · follows the <a href="stage4_report.html">Stage 4 final report</a> · margins unchanged (thickening read online, threshold 0.08 m)</p>

<h2 style="margin-top:18px">Status and decisions for you</h2>
<div class="card">
<ul>
<li><span class="tag ok">safety</span> <b>No filtered run collides at any density:</b> 30 of 30 new filtered runs under d* (5 levels × 3 tasks × 2 controllers), down to a 0.2 m gap. log-MPPI alone under d* collides on 7 of the 15 new runs, and on 3 of 3 at 0.2 m (<a href="#tab1">Table 1</a>).</li>
<li><span class="tag warn">progress</span> <b>The filtered controllers arrive down to a 0.4 m gap and stop arriving below it:</b> 3 of 3 at 0.5 and 0.4 m, 1 of 3 at 0.3 m, 0 of 3 at 0.2 m, the same for both controllers. The share of steps with the filter on rises from about 12 % at 0.75 m to about 54–58 % at 0.2 m (<a href="#fig1">Figure 1</a>).</li>
<li><b>The one “not arrived” at 0.6 m is not a density effect.</b> Both filtered runs of task 2 reached the goal area at 132 s and then stayed 0.45 and 0.69 m from the goal (goal radius 0.3 m) with the filter off and 0.9 m of clearance, until the time limit 3 s later. This is the goal-circling under d* seen before in Step 7.</li>
<li><span class="tag bad">near miss</span> <b>At 0.2 m one filtered run came within {CC['clr_min']:.3f} m of an obstacle while the filter was on the whole time.</b> The safe control was “stand and turn” for 13 s; d* kept moving the standing robot at 0.14 m/s, and the clearance fell from 0.36 m to 0.04 m before the safe control drove it out. The plain value function was below zero for {CC['t_Vplain_neg']:.1f} s. No collision, but the margin that remained is small (<a href="#s3">section 3</a>, <a href="#fig3">Figure 3</a>).</li>
<li><b>The margins get used up as the forest gets denser:</b> the obstacle thickening read online grows from 2.9 cm (median) at 0.75 m to 6.0–6.5 cm at 0.2 m, and it hits its 10 cm cap on up to 28 % of the steps in one run at 0.2 m. At the cap the VAE error is no longer fully covered.</li>
<li><b>Limits:</b> one forest and 3 tasks per level; treat the 0.4 m / 0.3 m boundary as approximate.</li>
</ul>
<p><span class="tag warn">uncommitted</span> Nothing from Stage 4 is committed.</p>
</div>
<div class="q"><b class="n">T1. Is the near miss something to act on?</b> It shows a gap in the argument, not only a tuning issue: a robot that cannot reverse and is told to stand still is still moved by the disturbance, so “filter on” does not hold the state. Options: (a) record it as a known limit for very dense forests; (b) study how often the “stand and turn” state occurs and how far the robot drifts in it; (c) connect it to your note on verifying d* and the disc-shaped disturbance at training time. My recommendation: (a) now, (b) if you want the dense end to be part of the results.</div>
<div class="q"><b class="n">T2. Which density for the main experiments?</b> 0.75 m (Step 8) is comfortably passable; 0.5 or 0.4 m is harder but still passable with the filter on 21–33 % of the steps, and log-MPPI alone collides there more often. If you want a harder main test, I suggest 0.5 m; at 0.4 m the closest approach already drops to 0.04–0.07 m.</div>
<div class="q"><b class="n">T3. More runs?</b> If the boundary matters, I can add 2 more forests at 0.4 and 0.3 m (about 1.5 hours).</div>
<div class="q"><b class="n">T4. Commit and push Stage 4</b> (still on hold)?</div>

<h2 id="s1">1 · Outcomes per density</h2>
<div class="tw"><table id="tab1">
<tr><th>Minimum gap</th><th>Obstacles</th><th>Occupied area</th><th>Free area the robot cannot enter</th><th>log-MPPI, no disturbance</th><th>log-MPPI, d*</th><th>nominal MPPI + LRSF, d*</th><th>log-MPPI + LRSF, d*</th></tr>
{t1}</table></div>
<p style="font-size:.9rem;color:var(--muted)"><b style="color:var(--fg)">Table 1.</b> Goal / collision / not arrived over 3 tasks per level. The 0.75 m row is tasks 0–2 of forest seed 0 from Step 8. “Free area the robot cannot enter” is the share of free space closer than 0.25 m to an obstacle. End point from Step 5: at a 0.15 m gap (900 obstacles) the filtered runs were safe and none arrived.</p>
{img(1, 'curves.png', 'Six quantities against the minimum gap (denser to the right), one dot per run. Top: runs that reach the goal; runs that collide; closest approach. Bottom: share of the global route covered; share of steps with the filter on; obstacle thickening read online (circles: median of a run, triangles: 95th percentile). <b>Conclusion:</b> safety holds at every level (no red or blue bar in the collision panel), but arrival ends between 0.4 and 0.3 m; the filter-on share and the thickening both grow steadily with density, and the closest approach of the filtered runs drops from about 0.10 m to 0.04–0.07 m at 0.4 m, the densest level they still cross.')}
<div class="tw"><table id="tab2">
<tr><th>Minimum gap</th><th>Variant</th><th>Arrive</th><th>Smallest clearance [m]</th><th>Filter on (mean)</th><th>Commanded to stand (v &lt; 0.05 m/s)</th><th>Time per metre of route, arriving runs [s/m]</th><th>Thickening: median / 95 %</th><th>Steps at the 10 cm cap (worst run)</th><th>Smallest V [m]</th></tr>
{t2}</table></div>
<p style="font-size:.9rem;color:var(--muted)"><b style="color:var(--fg)">Table 2.</b> The filtered runs per level, 3 tasks each. V is the value on the thickened window.</p>
{img(2, 'maps.png', 'Paths under d* per level (rows, gap 0.75 to 0.2 m) for log-MPPI alone, nominal MPPI + LRSF and log-MPPI + LRSF (columns). Dotted: global route; green dots: filter on; red cross: collision; open circle: where the run was stopped at the time limit, with the share of the route covered in the legend. <b>Conclusion:</b> down to 0.4 m the filtered paths follow the routes with growing green stretches; at 0.3 and 0.2 m the runs that do not arrive get stuck early, within the first 3–47 % of the route, and wander locally with the filter on about half the time.')}

<h2 id="s2">2 · Why the runs stop arriving</h2>
<ul>
<li><b>Thicker obstacles close the passages.</b> A gap of g between two obstacles leaves g − 0.5 m for the robot centre; after thickening by δ_S on each side and requiring V above 0.08 m, a 0.75 m gap still has room, a 0.4 m gap has none. The route then has to pass where the gaps happen to be larger, and the global route does not know about the margins.</li>
<li><b>The VAE error itself grows with density</b> (Table 2, thickening column): more obstacles in the window are decoded less exactly, so the margin grows just where space is scarce.</li>
<li><b>The robot is told to stand more and more:</b> 6–10 % of the steps at 0.75 m, 28–46 % in the runs at 0.2 m. A forward-only robot cannot back out of a pocket; it can only turn until the value gradient points forward again.</li>
</ul>

<h2 id="s3">3 · The near miss: nominal MPPI + LRSF, gap 0.2 m, task 1</h2>
<p>From 31.3 s the filter is on without a break and the safe control is v = 0, ω = ±1: stand and turn. The disturbance d* moves the robot at about 0.14 m/s all the same (0.1 m/s on each axis). Over the 9 s from 35 to 44 s the robot drifts {CC['moved_35_44']:.2f} m with zero commanded speed. The clearance first rises to 0.36 m, then falls to 0.045 m at 43 s. At 44 s the safe control switches to v = 1 and drives the robot out; the smallest clearance is {CC['clr_min']:.3f} m at {CC['t_min']:.1f} s.</p>
<p>The value used by the filter is below zero for {CC['t_V_neg']:.1f} s (down to {CC['V_min']:+.3f} m) and the plain value for {CC['t_Vplain_neg']:.1f} s (down to {CC['Vplain_min']:+.3f} m). So the robot was inside the set from which, by the value function, the disturbance can force a collision. The thickening sat at 9–10 cm, at its cap.</p>
{img(3, 'closest_case.png', 'Left: the 3.6 m × 3.6 m area with the path from 30 to 50 s (green: filter on) and the robot at 35 s, at the closest approach and at 44 s. Middle: true clearance, V used by the filter, V on the plain window and the thickening applied; green shading: filter on. Right: applied v and ω and the actual speed of the robot. <b>Conclusion:</b> with the filter on and v = 0 commanded the robot still moves at 0.14 m/s because of d*, and V keeps falling for more than 10 s; “stand and turn” is not a safe resting state for a robot that cannot reverse. The run ended without a collision with 4 cm left.')}
<div class="callout warn"><b>What this does and does not show.</b> It does not show a collision: all 60 filtered runs of Steps 8 and 9 that were under d* stayed collision-free. It does show that in very dense forest the filter can be on continuously while the state gets worse, which the 0.75 m results never exercised. I have looked at this one case only; I have not checked how often the same pattern occurs in the other stuck runs.</div>

<h2 id="s4">4 · Videos</h2>
{vid(4, '04', 'log_mppi_worst_case_task0', 'log_mppi_lrsf_m_worst_case_task0', 'Video. Gap 0.4 m, task 0 under d*: log-MPPI alone (collides at 30 s) against log-MPPI + LRSF (arrives at 126 s, filter on 26 %). <b>Conclusion:</b> at the densest level that is still passable the filter gets the robot through, slowly, with a closest approach of 0.064 m.')}
{vid(5, '03', 'nominal_lrsf_m_worst_case_task1', 'log_mppi_lrsf_m_worst_case_task1', 'Video. Gap 0.3 m, task 1 under d*: both filtered controllers fail to arrive (3 % of the route covered in 108 s, filter on about 60 %). <b>Conclusion:</b> both are held near the start by the same pocket; safe, no progress.')}
{vid(6, '02', 'nominal_lrsf_m_worst_case_task1', 'log_mppi_lrsf_m_worst_case_task1', 'Video. Gap 0.2 m, task 1 under d*: nominal MPPI + LRSF (the near miss of section 3, between 31 and 46 s) against log-MPPI + LRSF. <b>Conclusion:</b> the left robot is green (filter on) and commanded to stand while it visibly drifts toward the obstacle until the safe control drives it away.')}

<h2 id="s5">5 · Files and how to re-run</h2>
<pre>PY=~/Xinlei/venvs/asmppi/bin/python
$PY scripts/s4_make_sparse_world.py --min-gap 0.6 --n 660 --name forest_gap06 --stats-dir step9   # also 0.5/700, 0.4/750, 0.3/800, 0.2/860
$PY scripts/s3_make_tasks.py --world worlds/forest_gap06_seed0.json --n 5
results/stage4/step9_run.sh           # 60 runs, 3 h; text output in results/stage4/step9_runs.txt
$PY scripts/s4_step9_summary.py       # summary.json, Figures 1-2
$PY scripts/s4_step9_report.py        # this page</pre>
{HUB % '40px 0 0'}
</main></body></html>
"""
open(os.path.join(ROOT, "notes", "stage4_step9_density_sweep.html"), "w").write(head + body)
print("wrote")
