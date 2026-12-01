"""Stage 4 / step 8: build notes/stage4_report.html from results/stage4/step8/summary.json.

    python scripts/s4_step8_report.py
"""
import json
import os
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = json.load(open(os.path.join(ROOT, "results", "stage4", "step8", "summary.json")))
SC = json.load(open(os.path.join(ROOT, "results", "stage4", "step8", "slow_case.json")))
head = open(os.path.join(ROOT, "notes", "stage4_step7_density.html")).read().split("<main>")[0].replace("Stage 4 Density Scan", "Stage 4 Final Report")
NOW = time.strftime("%Y-%m-%d %H:%M")
V = S["variants"]
ORDER = ["nominal_none", "nominal_worst_case", "nominal_lrsf_m_worst_case", "log_mppi_none", "log_mppi_worst_case", "log_mppi_lrsf_m_worst_case"]
HUB = '<p class="hublink" style="margin:%s;font-size:.92rem"><a href="../index.html" style="text-decoration:none;font-weight:600">&larr; Back to the project hub</a></p>'
CAP = '<figcaption style="font-size:.9rem;color:var(--muted);margin-top:4px"><b style="color:var(--fg)">Figure %d.</b> %s</figcaption></figure>'


def img(n, f, cap):
    p = f"../results/stage4/step8/{f}?v={int(time.time())}"
    return f'<figure id="fig{n}" style="margin:14px 0"><a href="{p}"><img class="fig" src="{p}" alt=""></a>' + CAP % (n, cap)


def vid(n, sd, a, b, cap):
    p = f"../results/stage4/step8/seed{sd}/videos/{a}__vs__{b}.mp4?v={int(time.time())}"
    return f'<figure id="fig{n}" style="margin:14px 0"><video controls preload="metadata" style="width:100%;border-radius:6px;border:1px solid var(--line)" src="{p}"></video>' + CAP % (n, cap)


def cell(d):
    g, c, n = d["goals"], d["collisions"], d["not_arrived"]
    tag = "ok" if c == 0 and n == 0 else "bad" if c >= 3 else "warn"
    return f'<span class="tag {tag}">{g} goal · {c} collision</span>' + (f" · {n} not arrived" if n else "")


# Table 1: outcomes
t1 = ""
for v in ORDER:
    q = V[v]; T = q["total"]
    t1 += f"<tr><td><b>{q['name']}</b></td>" + "".join(f"<td>{cell(q['per_seed'][str(s)])}</td>" for s in (0, 1, 2))
    t1 += f"<td><b>{T['goals']} / {T['collisions']} / {T['not_arrived']}</b></td><td>{T['min_clearance_min']:+.3f}</td><td>{T['min_clearance_median']:+.3f}</td></tr>\n"

# Table 2: performance of the arriving runs
t2 = ""
for v in ORDER:
    q = V[v]; T = q["total"]; G = [r for r in q["runs"] if r["outcome"] == "goal"]
    if not G:
        t2 += f"<tr><td><b>{q['name']}</b></td><td>0</td><td colspan=4>no run arrives</td></tr>\n"; continue
    sm = sorted(r["time_s"] / r["route_length_m"] for r in G)
    t2 += (f"<tr><td><b>{q['name']}</b></td><td>{len(G)}</td><td>{T['time_goal_mean']:.1f}</td><td>{sum(sm) / len(sm):.2f}</td><td>{sm[len(sm) // 2]:.2f}</td>"
           f"<td>{sm[-1]:.2f}</td><td>{T['speed_goal_mean']:.2f}</td></tr>\n")

# Table 3: filter activity
t3 = ""
for v in ("nominal_lrsf_m_worst_case", "log_mppi_lrsf_m_worst_case"):
    q = V[v]; T = q["total"]
    t3 += (f"<tr><td><b>{q['name']}</b></td><td>{T['filter_on_pct']:.1f} % ({T['filter_on_pct_range'][0]:.0f}–{T['filter_on_pct_range'][1]:.0f} %)</td><td>{T['switches_mean']:.0f}</td>"
           f"<td>{T['on_episode_median_s_mean']:.2f} s</td><td>{T['on_episode_max_s']:.2f} s</td><td>{T['du_v_when_on_mean']:.2f} m/s, {T['du_w_when_on_mean']:.2f} rad/s</td>"
           f"<td>{100 * T['delta_S_median']:.1f} / {100 * T['delta_S_p95']:.1f} / {100 * T['delta_S_max']:.1f} cm</td><td>{T['V_min_min']:+.3f}</td></tr>\n")

# Table 4: timing
t4 = ""
for v in ORDER:
    q = V[v]; T = q["total"]
    t4 += (f"<tr><td><b>{q['name']}</b></td><td>{T['ms_sense_median']:.1f}</td><td>{T['ms_mppi_median']:.1f}</td><td>{T['ms_encode_median']:.1f}</td><td>{T['ms_value_median']:.1f}</td>"
           f"<td><b>{T['ms_total_median']:.1f}</b></td><td>{T['ms_total_p95']:.1f}</td></tr>\n")

# Table 5: per run, the two filtered variants side by side
t5 = ""
ia = {(r["seed"], r["task"]): r for r in V["nominal_lrsf_m_worst_case"]["runs"]}; ib = {(r["seed"], r["task"]): r for r in V["log_mppi_lrsf_m_worst_case"]["runs"]}
ua = {(r["seed"], r["task"]): r for r in V["nominal_worst_case"]["runs"]}; ub = {(r["seed"], r["task"]): r for r in V["log_mppi_worst_case"]["runs"]}
for k in sorted(ia):
    a, b = ia[k], ib[k]
    f = lambda r: f"{r['outcome']} {r['time_s']:.0f} s" if r["outcome"] == "goal" else f'<span class="tag bad">collision {r["time_s"]:.0f} s</span>'
    t5 += (f"<tr><td>{k[0]}</td><td>{k[1]}</td><td>{a['route_length_m']:.0f}</td><td>{f(ua[k])}</td><td>{f(ub[k])}</td>"
           f"<td>{a['time_s']:.0f} s</td><td>{a['min_clearance']:.3f}</td><td>{a['filter_on_pct']:.0f} %</td><td>{b['time_s']:.0f} s</td><td>{b['min_clearance']:.3f}</td><td>{b['filter_on_pct']:.0f} %</td></tr>\n")

A, B = V["nominal_lrsf_m_worst_case"]["total"], V["log_mppi_lrsf_m_worst_case"]["total"]
P = S["pairs"]
sa, sb = SC["nominal_lrsf_m_worst_case"], SC["log_mppi_lrsf_m_worst_case"]

body = f"""<main>
{HUB % '0 0 14px'}
<h1>Stage 4 final report: least-restrictive safety filter (LRSF) on nominal MPPI and log-MPPI</h1>
<p class="sub">Written {NOW} · Step 8 full run set: 3 forests × 5 tasks × 6 variants = 90 runs · plan: <a href="stage4_step8_plan.html">Step 8 plan</a> · earlier steps: <a href="stage4_step7_density.html">Step 7</a>, <a href="stage4_margin_evaluation.html">margin design</a></p>

<h2 style="margin-top:18px">Status and decisions for you</h2>
<div class="card">
<ul>
<li><span class="tag ok">result</span> <b>With LRSF and the margins, both controllers reach the goal on all 15 tasks under the worst-case disturbance d*, with no collision</b> (30 of 30 filtered runs). The closest any filtered run came to an obstacle is {min(A['min_clearance_min'], B['min_clearance_min']):.3f} m; the typical closest approach is about 0.10 m (<a href="#tab1">Table 1</a>, <a href="#fig1">Figure 1</a>).</li>
<li><b>Without the filter, d* defeats both controllers:</b> the nominal MPPI collides on 15 of 15 tasks, log-MPPI on 3 of 15 (one per forest) and passes within 0.02 m of an obstacle on 7 more.</li>
<li><b>Price of the filter:</b> travel time under d* goes from about 1.1 s per metre of route (log-MPPI alone) to about 1.4 s per metre. The filter is on about {A['filter_on_pct']:.0f}–{B['filter_on_pct']:.0f} % of the steps (<a href="#tab2">Table 2</a>, <a href="#tab3">Table 3</a>).</li>
<li><b>Nominal MPPI + LRSF against log-MPPI + LRSF:</b> equally safe. log-MPPI + LRSF is faster on {15 - P['nominal_minus_log_time_s']['nominal_faster']} of 15 tasks (by about 7 s on those), but it has the one bad run (next point).</li>
<li><span class="tag warn">finding</span> <b>One slow run: log-MPPI + LRSF, forest seed 1, task 0, took 182 s instead of about 100 s.</b> It circled for {sb['stuck_s']:.0f} s in front of one narrow passage before passing; it stayed safe throughout (at least {sb['min_clr_in_box']:.2f} m). The filter guarantees safety, not progress (<a href="#s5">section 5</a>, <a href="#fig5">Figure 5</a>).</li>
<li><b>Time per control step with the filter:</b> median {A['ms_total_median']:.0f} ms (nominal) and {B['ms_total_median']:.0f} ms (log-MPPI), 95th percentile {A['ms_total_p95']:.0f} and {B['ms_total_p95']:.0f} ms, against a 50 ms period at 20 Hz (<a href="#tab4">Table 4</a>).</li>
<li><b>Limits of this evidence:</b> 15 tasks per variant, one obstacle density, simulation only. It is a pass on this test set, not a guarantee.</li>
</ul>
<p><span class="tag warn">uncommitted</span> Nothing from Stage 4 is committed.</p>
</div>
<div class="q"><b class="n">D1. Commit and push Stage 4?</b> Code, worlds, reports, summaries and figures; run logs (596 MB for Step 8) and videos stay out, as in Stage 3.</div>
<div class="q"><b class="n">D2. Is the slow run acceptable for Stage 4, or should I study it?</b> My recommendation: accept it and record it as a known limit. A cure (for example a filter that blends instead of switching, or letting the route planner react) is new design work.</div>
<div class="q"><b class="n">D3. Your two notes for later</b> are still open: (1) verify the worst-case disturbance thoroughly when training the value function; (2) retrain with a disc-shaped disturbance bound instead of a box.</div>

<h2 id="s1">1 · What was run</h2>
<div class="tw"><table class="kv">
<tr><td>Forests</td><td>3 forests, 50 m × 50 m, 600 obstacles each, minimum gap between obstacles 0.75 m, generator seeds 0, 1, 2. Occupied area {100 * S['worlds']['0']['occupied']:.1f} %, {100 * S['worlds']['1']['occupied']:.1f} %, {100 * S['worlds']['2']['occupied']:.1f} %.</td></tr>
<tr><td>Tasks</td><td>5 start–goal pairs per forest, route length 39–75 m. Goal radius 0.3 m. Collision when the true SDF ≤ 0.25 m.</td></tr>
<tr><td>Controllers</td><td>Nominal MPPI (does not see obstacles; follows the global route with a 2 m carrot) and log-MPPI (obstacle cost from the sensed window). 20 Hz.</td></tr>
<tr><td>Disturbance</td><td>None, or the worst-case disturbance d* = −0.1·sign(∇V) from the value function on the window sensed at that step (box bound 0.1 on x, y, θ, robot axes).</td></tr>
<tr><td>Filter</td><td>LRSF switch: apply the safe control when V ≤ 0.08 m (= δ_V 0.03 + δ_T 0.05). Sensed obstacles are thickened by δ_S, read online from the VAE decoding error of the current window (cap 0.10 m).</td></tr>
<tr><td>Variants</td><td>Per controller: alone without disturbance, alone under d*, with LRSF and margins under d*. 6 variants × 15 tasks = 90 runs, all finished.</td></tr>
<tr><td>Note on d*</td><td>In the runs without filter, d* comes from V on the plain sensed window; in the filtered runs it comes from V on the thickened window, the same V the filter uses.</td></tr>
</table></div>

<h2 id="s2">2 · Outcomes</h2>
<div class="tw"><table id="tab1">
<tr><th>Variant</th><th>Forest seed 0</th><th>Forest seed 1</th><th>Forest seed 2</th><th>Total: goal / collision / not arrived</th><th>Smallest clearance of any run [m]</th><th>Median closest approach [m]</th></tr>
{t1}</table></div>
<p style="font-size:.9rem;color:var(--muted)"><b style="color:var(--fg)">Table 1.</b> Outcomes of the 90 runs. Clearance = true SDF − 0.25 m at the robot; “closest approach” is its smallest value in a run. Three of the four collisions of the nominal MPPI without disturbance happen within 2 s of the start.</p>
{img(1, 'compare.png', 'Left: outcomes per variant over 15 tasks. Middle: closest approach of every run (red = the run ended in a collision). Right: time to the goal per metre of global route for the runs that arrive (bar = mean). <b>Conclusion:</b> the filter with margins turns 15 of 15 collisions (nominal MPPI) and 3 of 15 (log-MPPI) under d* into 15 of 15 arrivals, and lifts the closest approach from about 0.00–0.04 m to about 0.07–0.12 m; the cost is a longer travel time with a wider spread.')}
{img(2, 'maps_seed0.png', 'Forest seed 0, all 5 tasks for each of the 6 variants. Dotted: global route. Solid: driven path. Green dots: steps with the filter on. Red cross: collision. <b>Conclusion:</b> the filtered paths follow the same routes as the unfiltered ones; the filter acts in short stretches next to obstacles and not along the whole path.')}
{img(3, 'maps_seed1.png', 'Same as Figure 2 for forest seed 1. <b>Conclusion:</b> same picture; the long green stretch of log-MPPI + LRSF on task 0 (upper right of that panel) is the slow run of section 5.')}
{img(4, 'maps_seed2.png', 'Same as Figure 2 for forest seed 2. <b>Conclusion:</b> same picture on a third forest: every unfiltered nominal run under d* ends in a collision, every filtered run arrives.')}

<h2 id="s3">3 · Cost of the filter and comparison of the two filtered controllers</h2>
<div class="tw"><table id="tab2">
<tr><th>Variant</th><th>Runs that arrive</th><th>Mean time to goal [s]</th><th>Time per metre of route: mean [s/m]</th><th>median</th><th>worst</th><th>Mean speed [m/s]</th></tr>
{t2}</table></div>
<p style="font-size:.9rem;color:var(--muted)"><b style="color:var(--fg)">Table 2.</b> Travel performance of the runs that reach the goal. Mean time to goal is not comparable between rows with different numbers of arriving runs; time per metre of route is.</p>
<ul>
<li><b>Same task, both filtered controllers:</b> log-MPPI + LRSF is faster on {15 - P['nominal_minus_log_time_s']['nominal_faster']} of 15 tasks. Leaving out the slow run, it is 6.7 s faster on average; with it, the averages are equal ({A['time_goal_mean']:.1f} s and {B['time_goal_mean']:.1f} s).</li>
<li><b>Against the same controller without disturbance and without filter:</b> the filtered run under d* takes {P['nominal_lrsf_m_worst_case_time_ratio_vs_undisturbed']['mean']:.2f}× as long for the nominal MPPI (11 tasks where both arrive) and {P['log_mppi_lrsf_m_worst_case_time_ratio_vs_undisturbed']['mean']:.2f}× for log-MPPI (15 tasks; 1.29× without the slow run). Part of this is d* itself: log-MPPI alone under d* already takes 1.13 s/m against 1.02 s/m.</li>
</ul>
<div class="tw"><table id="tab3">
<tr><th>Variant</th><th>Filter on, share of steps (range over runs)</th><th>Switches per run</th><th>Median length of one “on” stretch</th><th>Longest “on” stretch</th><th>Mean change of the control while on (v, ω)</th><th>Thickening δ_S: median / 95 % / max</th><th>Smallest V of any run [m]</th></tr>
{t3}</table></div>
<p style="font-size:.9rem;color:var(--muted)"><b style="color:var(--fg)">Table 3.</b> Filter activity in the 30 filtered runs. V here is the value on the thickened window. The filter switches often and for very short stretches (median two control steps): it chatters around the threshold.</p>
{img(5, 'signals.png', 'Left: share of steps with V at or below a given value under d*, without filter (dashed) and with filter (solid); in the filtered runs V is the thickened one, the green dotted line is the threshold 0.08 m. Middle: the same for the true clearance. Right: share of steps with the filter on in each filtered run. <b>Conclusion:</b> the filter cuts off the low tail: without it V ≤ 0 on 3.5 % (nominal) and 1.4 % (log-MPPI) of the steps, with it on 0.18 % and 0.07 %, and the clearance never drops below 0.066 m. The filtered runs do not drive farther from obstacles overall (median clearance 0.36–0.37 m against 0.43–0.48 m); note the unfiltered curves include many runs that end early in a collision, so the two sets do not cover the same stretches of route.')}
<div class="callout"><b>V ≤ 0 still occurs in the filtered runs (smallest {min(A['V_min_min'], B['V_min_min']):+.3f} m) without a collision.</b> That V is computed on obstacles thickened by δ_S and is read against a 0.08 m threshold, so a slightly negative value still leaves real clearance; in these runs the true clearance at those moments stayed above 0.066 m. This is the margin doing its job, but it also shows the robot does get pushed past V = 0 between two control steps and window updates.</div>

<h2 id="s4">4 · Time per control step</h2>
<div class="tw"><table id="tab4">
<tr><th>Variant</th><th>Sense [ms]</th><th>MPPI [ms]</th><th>Encode [ms]</th><th>Value + gradient [ms]</th><th>Step total, median [ms]</th><th>95th percentile [ms]</th></tr>
{t4}</table></div>
<p style="font-size:.9rem;color:var(--muted)"><b style="color:var(--fg)">Table 4.</b> Median time of each piece, pooled over 15 runs per variant, on the Jetson AGX Orin. In the unfiltered rows the encode and value times are spent only to compute d* and the logged V; the controller alone needs sense + MPPI. In the filtered rows the encode time includes the online check of the VAE error (decode, compare, encode again).</p>
{img(6, 'timing.png', 'Stacked median time of each piece per control step for the 6 variants; black triangles: 95th percentile of the step total; red dashed: the 50 ms control period. <b>Conclusion:</b> the full filtered loop fits in the 20 Hz period with room to spare (31 and 36 ms median). The largest single addition of the filter is the online VAE check, which doubles the encode time from 7.5 to 16.4 ms. Apart from the first step of each run, 5 of about 114 000 filtered steps took longer than 50 ms.')}

<h2 id="s5">5 · The slow run: log-MPPI + LRSF, forest seed 1, task 0</h2>
<p>Both filtered controllers slow down at the same place, around (38.5, 40.5) m, where the route passes between a small round obstacle and a large one. The nominal MPPI + LRSF loses about 20 s there. log-MPPI + LRSF makes no progress along the route for {sb['stuck_s']:.0f} s: it approaches the passage, V falls to the threshold, the safe control turns it away, log-MPPI brings it back, and so on in loops. Its median V in that area is {sb['median_V_in_box']:.2f} m, exactly the threshold. It finally leaves by a different gap to the north. The true clearance never went below {sb['min_clr_in_box']:.2f} m.</p>
{img(7, 'slow_case.png', 'Left and middle: the two filtered runs in the 11 m × 11 m area around the passage (dotted: global route; green dots: filter on). Right: progress along the global route over time for both. <b>Conclusion:</b> the stand-still seen in the original dense forest returns here in a mild form: where the thickened obstacles leave a passage with V close to the threshold, the switching filter and the controller work against each other. Safety holds, progress is not guaranteed; here the robot got through after ' + f"{sb['stuck_s']:.0f}" + ' s.')}

<h2 id="s6">6 · Videos</h2>
<p>Left and middle: local view of each run (obstacles, route, sensing window, V &lt; 0 region in purple, robot green while the filter is on). Right: V and true clearance over time, and the two controls with the filter-on stretches shaded green.</p>
{vid(8, 0, 'log_mppi_worst_case_task2', 'log_mppi_lrsf_m_worst_case_task2', 'Video. Forest seed 0, task 2 under d*: log-MPPI alone (collides at 17 s) against log-MPPI + LRSF (arrives at 63 s). <b>Conclusion:</b> at the place where the unfiltered run is pushed into the obstacle, the filter switches on early enough to keep about 0.12 m.')}
{vid(9, 2, 'log_mppi_worst_case_task4', 'log_mppi_lrsf_m_worst_case_task4', 'Video. Forest seed 2, task 4 under d*: log-MPPI alone (collides at 15 s) against log-MPPI + LRSF (arrives at 76 s, filter on 29 % of the steps). <b>Conclusion:</b> the same on a second forest; this is one of the tasks with the heaviest filter use.')}
{vid(10, 0, 'nominal_worst_case_task0', 'nominal_lrsf_m_worst_case_task0', 'Video. Forest seed 0, task 0 under d*: nominal MPPI alone (collides at 4 s) against nominal MPPI + LRSF (arrives at 91 s). <b>Conclusion:</b> the filter alone is enough to take a controller that does not see obstacles along a 73 m route.')}
{vid(11, 1, 'nominal_lrsf_m_worst_case_task0', 'log_mppi_lrsf_m_worst_case_task0', 'Video. Forest seed 1, task 0 under d*: nominal MPPI + LRSF (106 s) against log-MPPI + LRSF (182 s), the slow run of section 5. <b>Conclusion:</b> from about 70 s the log-MPPI run loops in front of the passage with V at the threshold and the filter switching on and off.')}
{vid(12, 2, 'nominal_lrsf_m_worst_case_task1', 'log_mppi_lrsf_m_worst_case_task1', 'Video. Forest seed 2, task 1 under d*: the two filtered runs with the smallest clearance of the whole set (0.066 and 0.068 m). <b>Conclusion:</b> even the closest approaches of the filtered runs keep more than 6 cm; nominal + LRSF needs 77 s here, log-MPPI + LRSF 53 s.')}
{vid(13, 1, 'nominal_lrsf_m_worst_case_task4', 'log_mppi_lrsf_m_worst_case_task4', 'Video. Forest seed 1, task 4 under d*: both filtered controllers on a task with heavy filter use (24 % and 21 % of the steps). <b>Conclusion:</b> both arrive (97 s and 86 s) with the filter chattering in the tight parts.')}

<h2 id="s7">7 · Every filtered run</h2>
<div class="tw"><table id="tab5">
<tr><th>Forest seed</th><th>Task</th><th>Route [m]</th><th>Nominal alone, d*</th><th>log-MPPI alone, d*</th><th>Nominal + LRSF: time</th><th>closest [m]</th><th>filter on</th><th>log-MPPI + LRSF: time</th><th>closest [m]</th><th>filter on</th></tr>
{t5}</table></div>
<p style="font-size:.9rem;color:var(--muted)"><b style="color:var(--fg)">Table 5.</b> The 15 tasks under d*: outcome without filter, and time, closest approach and filter share with LRSF and margins. All 30 filtered runs reach the goal.</p>

<h2 id="s8">8 · Stage 4 in summary</h2>
<ol class="steps">
<li><b>Steps 1–2:</b> the worst-case disturbance and safe control from the value function were checked on boundary states and one obstacle (<a href="stage4_step1_report.html">Step 1</a>, <a href="stage4_step2_report.html">Step 2</a>).</li>
<li><b>Steps 3–4:</b> LRSF with a 0.005 m threshold in the dense forest (0.15 m gap) still collided under d*: nominal 5 of 5, log-MPPI 2 of 5. Causes: time step, VAE decoding error, value-net error (<a href="stage4_step3_report.html">Steps 3–4</a>).</li>
<li><b>Margins:</b> one margin per cause: thicken sensed obstacles by the online VAE error δ_S, threshold 0.08 m = δ_V 0.03 + δ_T 0.05 (<a href="stage4_margin_evaluation.html">margin design</a>, <a href="stage4_step5_trial.html">Step 5</a>).</li>
<li><b>Steps 6–7:</b> with these margins the 0.15 m forest is safe but not passable; the 0.75 m forest is the densest tested where the filtered controllers arrive (<a href="stage4_step6_sparse.html">Step 6</a>, <a href="stage4_step7_density.html">Step 7</a>).</li>
<li><b>Step 8 (this page):</b> 3 forests × 5 tasks: 30 of 30 filtered runs arrive without collision under d*; one slow run.</li>
</ol>
<p><b>Open points:</b> the two notes in D3; the rule for grid rounding (currently left to δ_S); progress is not guaranteed near passages with V at the threshold; the top-level README is not updated yet.</p>

<h2 id="s9">9 · Files and how to re-run</h2>
<pre>PY=~/Xinlei/venvs/asmppi/bin/python
results/stage4/step8_run.sh           # 90 runs, about 2.9 h; text output in results/stage4/step8_runs.txt
$PY scripts/s4_step8_summary.py       # results/stage4/step8/summary.json, Figures 1-6
$PY scripts/s4_step8_report.py        # this page
$PY scripts/s4_render_video.py A B --step step8/seed0 --world worlds/forest_gap075_seed0.json   # one video
results/stage4/step8/seed{{0,1,2}}/runs/*.json   # per-run summaries
results/stage4/step8/seed{{0,1,2}}/logs/*.pkl    # full per-step logs (Table 4 of the Step 8 plan), 596 MB, not for git</pre>
{HUB % '40px 0 0'}
</main></body></html>
"""
open(os.path.join(ROOT, "notes", "stage4_report.html"), "w").write(head + body)
print("wrote notes/stage4_report.html")
