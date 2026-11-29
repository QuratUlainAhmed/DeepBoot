"""Decision Sandbox: how ATS-T, ATS-I, AFE and AISS decide, on small hand-set inputs.

Every number on this page comes from the research code itself, run on sandbox
inputs (no simulation run is needed and the shared simulation is not touched):

  * speedup curves    : simulator.Job profiled with its own methods on fixed
                        placements, exactly the calls Job.step makes
                        (update_local_bsz -> get_throughput -> get_grad_stats ->
                        update_params), then Job.get_speedup_fn()
  * ATS-T             : dp.DeepBoot.allocate_elastic (group knapsack)
  * ATS-I reclaim     : infer_scheduler.InferScheduler._schedule_training_gpu
  * AFE / stop-resume : simulator.Job.calculate_rescale_time and
                        applications.APPLICATIONS_DELAY (the values Job.reallocate uses)
  * AISS              : simulator.calculate_protect_time and the pod-state rules
                        of Job.step / Cluster.update_infer_pod_status

The dashboard's read-only instrumentation wrappers are bypassed (originals are
bound via __wrapped__) so sandbox calls never appear in the live run's records.
The sandbox INPUTS (allocations, ages, restart counts) are hand-set and labelled.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import collections  # noqa: E402
import html  # noqa: E402
import types  # noqa: E402

import numpy as np  # noqa: E402
import pandas  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from dashboard.components import common, theme  # noqa: E402
from dashboard.components.gpu_cluster import cluster_html  # noqa: E402
from dashboard.data.paper_reference import TABLE1_RESTART_S  # noqa: E402
from dashboard.engine.sim_bridge import sim  # noqa: E402

import applications as apps_mod  # noqa: E402  (research module, read only)
import dp as dp_mod  # noqa: E402
import infer_scheduler as is_mod  # noqa: E402

ctl = common.page("ATS & AFE", "🧠")
ss = st.session_state

# ================================================================ sandbox data
NAMES = {"cifar10": "ResNet-18 · CIFAR-10", "bert": "BERT", "imagenet": "ResNet-50 · ImageNet",
         "yolov3": "YOLOv3", "deepspeech2": "DeepSpeech2", "ncf": "NCF"}
# ATS-T sandbox: (app, workers of previous allocation, age s, restarts). Hand-set inputs.
ATST_JOBS = [("cifar10", [0, 0], 150, 3), ("bert", [0, 0, 1, 1], 300, 6), ("imagenet", [1, 1, 2, 2], 600, 5),
             ("yolov3", [2, 2], 120, 2), ("deepspeech2", [], 60, 0)]
# ATS-I sandbox: 2 workers x 4 GPUs, fully used by 4 training jobs. Rows = jobs, cols = workers.
ATSI_JOBS = ["bert", "cifar10", "imagenet", "yolov3"]
ATSI_STATE = np.array([[2, 0], [2, 0], [0, 3], [0, 1]])
DELAY_PER_RESTART = 10  # dp.py allocate_elastic: `delay = 10`
MULTS = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]


def _orig(cls, name):
    """The unwrapped research method. Peels off EVERY instrumentation layer:
    Streamlit re-imports dashboard modules when their files change, which can run
    instrumentation.install() again and stack wrappers on the same class."""
    f = getattr(cls, name)
    while hasattr(f, "__wrapped__"):
        f = f.__wrapped__
    return f


@st.cache_resource(show_spinner="Profiling sandbox jobs with the simulator…")
def profiled_jobs():
    """Speedup functions from simulator.Job, profiled the way Job.step does it."""
    out = {}
    for app in NAMES:
        j = sim.Job(f"{app}-sandbox", sim.APPLICATIONS[app], 0)
        for p in ((1,), (2,), (4,), (4, 4), (4, 4, 4, 4)):
            j.update_local_bsz(p)
            nr = sum(p)
            bs = nr * j.atomic_bsz * (j.accum_steps + 1)
            step_t, sync_t = j.application.get_throughput(p, j.atomic_bsz)
            g2, gv = j.application.get_grad_stats(bs, j.epoch)
            j.update_params(len(p), nr, j.atomic_bsz, step_t, sync_t, g2, gv)
        app_o = j.application
        max_rep = min(max(2 * j.max_profiled_replicas, 1), 64, app_o.max_batch_size // app_o.min_local_bsz)
        if app == "ncf":
            max_rep = 1  # as Cluster.get_pollux_job_info
        out[app] = {"job": j, "speedup_fn": j.get_speedup_fn(), "max_replicas": max_rep}
    return out


def _placement(nodes) -> tuple:
    return tuple(collections.Counter(nodes).values())


# ---------------------------------------------------------------- ATS-T
def run_atst(total_gpus: int, mult: float, no_penalty: bool = False) -> dict:
    P = profiled_jobs()
    nodes = collections.Counter({n: min(4, total_gpus - 4 * n) for n in range((total_gpus + 3) // 4)})
    pol = dp_mod.DeepBoot()
    pol.total_gpus = nodes
    pol.max_value_dp = types.MethodType(_orig(dp_mod.DeepBoot, "max_value_dp"), pol)
    alloc_fn = types.MethodType(_orig(dp_mod.DeepBoot, "allocate_elastic"), pol)
    prev, jobs = {}, collections.OrderedDict()
    for app, workers, age, restarts in ATST_JOBS:
        kept = [w for w in workers if w in nodes]
        if kept:
            prev[app] = kept
        # Restart-cost multiplier m: passing age/m gives max(age-10·m·r,0)/(age+10·m),
        # i.e. exactly dp.py's factor with delay = 10·m s. no_penalty: factor -> 1.
        eff_age = 1e12 if no_penalty else age / mult
        jobs[app] = types.SimpleNamespace(num_restarts=restarts, age=eff_age,
                                          max_replicas=P[app]["max_replicas"], speedup_fn=P[app]["speedup_fn"])
    after = alloc_fn(prev, jobs, collections.Counter(nodes))
    rows = []
    for app, workers, age, restarts in ATST_JOBS:
        info = jobs[app]
        eff = age / mult
        factor = max(eff - restarts * DELAY_PER_RESTART, 0.0) / (eff + DELAY_PER_RESTART)
        b, a = len(workers), len(after.get(app, []))
        rows.append({"app": app, "name": NAMES[app], "before": b, "after": a, "age": age, "restarts": restarts,
                     "factor": factor, "before_nodes": workers, "after_nodes": list(after.get(app, [])),
                     "s_before": float(pol._get_speedup(info, b)) if b else 0.0,
                     "s_after": float(pol._get_speedup(info, a)) if a else 0.0})
    return {"rows": rows, "gpus": total_gpus, "mult": mult}


def classify(r, free_r) -> str:
    if r["after"] > r["before"]:
        return "up"
    if r["after"] < r["before"]:
        return "down"
    return "penalty" if free_r["after"] != r["before"] else "same"


# ---------------------------------------------------------------- ATS-I
@st.cache_data(show_spinner=False)
def run_atsi() -> dict:
    P = profiled_jobs()
    s = is_mod.InferScheduler()
    s._get_job_speedups = types.MethodType(_orig(is_mod.InferScheduler, "_get_job_speedups"), s)
    sched = types.MethodType(_orig(is_mod.InferScheduler, "_schedule_training_gpu"), s)
    s.job_vals = [types.SimpleNamespace(inference=False, speedup_fn=P[a]["speedup_fn"]) for a in ATSI_JOBS]
    s.num_training_jobs, s.num_nodes = ATSI_STATE.shape
    s.training_state = ATSI_STATE.copy()
    s.remain_infer_tasks, s.num_training_gpus = 1, int(ATSI_STATE.sum())
    s.update_state = np.zeros((1, s.num_nodes), dtype=int)
    s.curr_infer_job_id, s.best_cases = 0, []
    # Attributes the instrumentation wrapper of _schedule_training_gpu reads before
    # calling the original (instrumentation.py): job-name -> job dict, a parallel
    # "is training" mask, and node-key -> node dict. No _dash_rec is set, so the
    # wrapper records nothing for these sandbox calls.
    s._jobs = collections.OrderedDict(zip(ATSI_JOBS, s.job_vals))
    s.training = [True] * len(ATSI_JOBS)
    s._nodes = collections.OrderedDict((n, None) for n in range(s.num_nodes))
    base = s._get_job_speedups(ATSI_STATE[None, :, :])[0]
    sched()  # the real reclaim search
    pick = tuple(int(x) for x in np.argwhere(s.best_cases[-1] == 1)[0])
    cands = []
    for case, sp in zip(s.available_infer_state_space, s.curr_speedup):
        j, n = (int(x) for x in np.argwhere(case == 1)[0])
        cands.append({"app": ATSI_JOBS[j], "node": n, "total": float(np.sum(sp)), "own_before": float(base[j]),
                      "own_after": float(sp[j]), "pick": (j, n) == pick})
    return {"base": [float(x) for x in base], "base_total": float(np.sum(base)), "cands": cands,
            "pick": {"app": ATSI_JOBS[pick[0]], "node": pick[1]}}


# ---------------------------------------------------------------- AFE
RESIZES = {"Shrink (8 → 4 GPUs)": ((4, 4), (4,)), "Grow (4 → 8 GPUs)": ((4,), (4, 4)),
           "Move (4 GPUs to new workers)": ((4,), (2, 2))}


def resize_delay(app: str, kind: str, afe: bool) -> int:
    if not afe:
        return int(apps_mod.APPLICATIONS_DELAY[app])  # Job.reallocate, AFE off
    origin, current = RESIZES[kind]
    return int(profiled_jobs()[app]["job"].calculate_rescale_time(origin, current))


# ======================================================================== CSS
_CSS = """
<style>
.sb-sub {color:__MUTED__; margin:-12px 0 6px;}
.pipe-wrap {overflow-x:auto;}
.pipe-svg {width:100%; min-width:760px; height:auto; font-family:'Inter','Segoe UI',sans-serif;}
.pipe-svg .nd rect {fill:rgba(255,255,255,0.03); stroke:rgba(148,163,184,.28); stroke-width:1.2; transition:all .4s;}
.pipe-svg .nd .t1 {fill:__TEXT__; font-size:15px; font-weight:600;}
.pipe-svg .nd .t2 {fill:__MUTED__; font-size:11.5px;}
.pipe-svg .nd.on rect {stroke:__CYAN__; stroke-width:2.2; fill:rgba(56,189,248,.10); filter:url(#glow);}
.pipe-svg .nd.on2 rect {stroke:__TEAL__; stroke-width:2.2; fill:rgba(45,212,191,.12); filter:url(#glow);}
.pipe-svg .nd.fail rect {stroke:rgba(251,113,133,.65); stroke-dasharray:5 4; fill:rgba(251,113,133,.05);}
.pipe-svg .nd.fail .t1 {fill:#fda4af;}
.pipe-svg .nd.dim {opacity:.28;}
.pipe-svg .eg {fill:none; stroke:rgba(148,163,184,.35); stroke-width:1.6; transition:all .4s;}
.pipe-svg .eg.on {stroke:__CYAN__; stroke-width:2.6; stroke-dasharray:7 5; animation:sb-flow 0.9s linear infinite;}
.pipe-svg .eg.dim {opacity:.18;}
@keyframes sb-flow {to {stroke-dashoffset:-12;}}
.trace ol {margin:4px 0 0 18px; padding:0;}
.trace li {margin:4px 0; color:__TEXT__; font-size:.92rem;}
.trace li b {color:__CYAN__;} .trace li .ok {color:__TEAL__; font-weight:600;} .trace li .no {color:#fda4af; font-weight:600;}
.pod-row {display:flex; align-items:center; gap:8px; margin:6px 0; flex-wrap:wrap;}
.pod-name {font:600 .82rem ui-monospace,Menlo,monospace; color:__TEXT__; width:150px;}
.pod-st {padding:4px 11px; border-radius:999px; font-size:.76rem; font-weight:700; letter-spacing:.04em;
  color:__MUTED__; border:1px solid rgba(148,163,184,.2); background:rgba(255,255,255,.02);}
.pod-st.done {color:__TEAL__; border-color:rgba(45,212,191,.35);}
.pod-st.on {color:#06121f; border-color:transparent; box-shadow:0 0 12px rgba(56,189,248,.5);}
.pod-st.on.RUNNING {background:__INFERENCE__;} .pod-st.on.PROTECT {background:__PROTECT__;}
.pod-st.on.SLEEP {background:__SLEEP__; color:__TEXT__;} .pod-st.on.COLD {background:__CYAN__;}
.pod-live {font-size:.78rem; color:__MUTED__;}
.sb-now {color:__TEXT__; font-size:.92rem; margin:2px 0 6px;}
.sb-now b {color:__TEAL__;}
</style>
"""
for _k, _v in {"__MUTED__": theme.MUTED, "__TEXT__": theme.TEXT, "__CYAN__": theme.CYAN, "__TEAL__": theme.TEAL,
               "__INFERENCE__": theme.INFERENCE, "__PROTECT__": theme.PROTECT, "__SLEEP__": theme.SLEEP}.items():
    _CSS = _CSS.replace(_k, _v)
st.markdown(_CSS, unsafe_allow_html=True)

st.title("Decision Sandbox")
st.markdown('<div class="sb-sub">Poke the real DeepBoot schedulers with small inputs and see exactly why '
            f'they decide what they decide. {theme.badge("proto")}</div>', unsafe_allow_html=True)

t_pipe, t_atst, t_atsi, t_afe, t_aiss = st.tabs(
    ["🧭 Decision pipeline", "📦 ATS-T knapsack", "🎯 ATS-I victim", "⏱️ AFE stopwatch", "♻️ AISS warm pods"])


# ===================================================== Tab 1: decision pipeline
NODES = {  # id: x, y, w, h, title, subtitle
    "event": (20, 135, 150, 70, "Cluster event", ""),
    "atst": (240, 25, 230, 70, "ATS-T", "60 s group knapsack"),
    "atsi": (240, 135, 230, 70, "ATS-I", "3-tier inference cascade"),
    "aiss": (240, 245, 230, 70, "AISS", "warm pod cache"),
    "t1": (520, 135, 150, 70, "① Empty GPU", "free slot?"),
    "t2": (700, 135, 150, 70, "② Sleeping pod", "idle warm pod?"),
    "t3": (880, 135, 190, 70, "③ Reclaim", "from training"),
    "afe": (880, 25, 190, 70, "AFE", "fast elastic resize"),
    "reuse": (520, 245, 250, 70, "Warm reuse", "no cold start"),
}
EDGES = {"e-atst": "M170,170 C205,170 205,60 240,60", "e-atsi": "M170,170 L240,170",
         "e-aiss": "M170,170 C205,170 205,280 240,280", "atst-afe": "M470,60 L880,60",
         "atsi-t1": "M470,170 L520,170", "t1-t2": "M670,170 L700,170", "t2-t3": "M850,170 L880,170",
         "t3-afe": "M975,135 L975,95", "aiss-reuse": "M470,280 L520,280"}
SCENARIOS = {
    "rebalance": {"label": "⏱️ 60s Training Rebalance", "event": "60 s tick",
                  "nodes": {"event": "on", "atst": "on", "afe": "on2"}, "edges": ["e-atst", "atst-afe"]},
    "burst": {"label": "⚡ Inference Burst (Cluster Full)", "event": "Inference burst",
              "nodes": {"event": "on", "atsi": "on", "t1": "fail", "t2": "fail", "t3": "on", "afe": "on2"},
              "edges": ["e-atsi", "atsi-t1", "t1-t2", "t2-t3", "t3-afe"]},
    "repeat": {"label": "♻️ Repeat Inference Request", "event": "Repeat request",
               "nodes": {"event": "on", "aiss": "on", "reuse": "on2"}, "edges": ["e-aiss", "aiss-reuse"]},
}


def pipeline_svg(scn) -> str:
    s = SCENARIOS.get(scn)
    parts = ['<svg class="pipe-svg" viewBox="0 0 1090 330" xmlns="http://www.w3.org/2000/svg">'
             '<defs><filter id="glow" x="-30%" y="-30%" width="160%" height="160%">'
             '<feGaussianBlur stdDeviation="4" result="b"/><feMerge><feMergeNode in="b"/>'
             '<feMergeNode in="SourceGraphic"/></feMerge></filter>'
             f'<marker id="ah" markerWidth="9" markerHeight="9" refX="7" refY="4.5" orient="auto">'
             f'<path d="M0,0 L9,4.5 L0,9 z" fill="{theme.MUTED}"/></marker>'
             f'<marker id="ahon" markerWidth="9" markerHeight="9" refX="7" refY="4.5" orient="auto">'
             f'<path d="M0,0 L9,4.5 L0,9 z" fill="{theme.CYAN}"/></marker></defs>']
    for eid, d in EDGES.items():
        cls = "on" if s and eid in s["edges"] else ("dim" if s else "")
        parts.append(f'<path class="eg {cls}" d="{d}" marker-end="url(#{"ahon" if cls == "on" else "ah"})"/>')
    for nid, (x, y, w, h, t1, t2) in NODES.items():
        state = (s["nodes"].get(nid, "dim") if s else "")
        if nid == "event" and s:
            t2 = s["event"]
        if state == "fail":
            t1 += "  ✗"
        parts.append(f'<g class="nd {state}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14"/>'
                     f'<text class="t1" x="{x + w / 2}" y="{y + 31}" text-anchor="middle">{html.escape(t1)}</text>'
                     f'<text class="t2" x="{x + w / 2}" y="{y + 51}" text-anchor="middle">{html.escape(t2)}</text></g>')
    parts.append("</svg>")
    return '<div class="pipe-wrap">' + "".join(parts) + "</div>"


def trace_steps(scn) -> list:
    if scn == "rebalance":
        g, m = ss.get("atst_gpus", 16), ss.get("atst_mult", 1.0)
        res, free = run_atst(g, m), run_atst(g, m, no_penalty=True)
        steps = [f"The 60 s training tick fires: ATS-T sees <b>{len(res['rows'])} training jobs</b> and "
                 f"<b>{g} GPUs</b> not held by inference (inputs of the ATS-T tab)."]
        fac = ", ".join(f"{r['name']} <b>{r['factor']:.2f}</b>" for r in res["rows"])
        steps.append(f"Any option that changes a job's GPU count is worth SPEEDUP × restart factor: {fac}.")
        for r, fr in zip(res["rows"], free["rows"]):
            k = classify(r, fr)
            if k == "penalty":
                steps.append(f"{r['name']} <span class='ok'>stays at {r['before']} GPUs</span>: without the restart "
                             f"penalty the knapsack would give it {fr['after']}.")
            elif k in ("up", "down"):
                steps.append(f"{r['name']} {'grows' if k == 'up' else 'shrinks'} <b>{r['before']} → {r['after']}</b> GPUs "
                             f"(SPEEDUP {r['s_before']:.2f} → {r['s_after']:.2f}).")
        resized = [r for r in res["rows"] if r["after"] != r["before"] and r["after"] > 0 and r["before"] > 0]
        for r in resized[:3]:
            o, c = _placement(r["before_nodes"]), _placement(r["after_nodes"])
            on = int(profiled_jobs()[r["app"]]["job"].calculate_rescale_time(o, c))
            off = int(apps_mod.APPLICATIONS_DELAY[r["app"]])
            steps.append(f"AFE resizes {r['name']}: pause <span class='ok'>{on} s</span> "
                         f"(stop-resume would pause {off} s).")
        if not resized:
            steps.append("No running job changed size, so AFE has nothing to speed up this tick.")
        for r in [r for r in res["rows"] if r["before"] == 0 and r["after"] > 0][:2]:
            steps.append(f"{r['name']} starts for the first time: it pays its full start delay "
                         f"({int(apps_mod.FIRST_DELAY[r['app']])} s) with or without AFE.")
        return steps
    if scn == "burst":
        res = run_atsi()
        pk = res["pick"]
        cands = sorted(res["cands"], key=lambda c: -c["total"])
        listing = ", ".join(f"{NAMES[c['app']]} on W{c['node']} → <b>{c['total']:.2f}</b>" for c in cands)
        pc = next(c for c in cands if c["pick"])
        on = int(profiled_jobs()[pk["app"]]["job"].calculate_rescale_time(
            (int(ATSI_STATE[ATSI_JOBS.index(pk['app'])].sum()),), (int(ATSI_STATE[ATSI_JOBS.index(pk['app'])].sum()) - 1,)))
        off = int(apps_mod.APPLICATIONS_DELAY[pk["app"]])
        return [f"An inference request needs <b>1 GPU</b>; all {int(ATSI_STATE.sum())} GPUs are held by "
                f"{len(ATSI_JOBS)} training jobs (inputs of the ATS-I tab).",
                "① Empty GPU? <span class='no'>none</span>.",
                "② Sleeping inference pod? <span class='no'>none</span>.",
                f"③ ATS-I tries taking 1 GPU from each (job, worker) and keeps the highest total SPEEDUP: {listing}.",
                f"It reclaims from <span class='ok'>{NAMES[pk['app']]} on W{pk['node']}</span>: that job only drops "
                f"{pc['own_before']:.2f} → {pc['own_after']:.2f}, the smallest loss in the cluster.",
                f"AFE shrinks {NAMES[pk['app']]}: pause <span class='ok'>{on} s</span> (stop-resume would pause {off} s)."]
    if scn == "repeat":
        cold = int(apps_mod.APPLICATIONS_DELAY["infer-yolov3"])
        p0, p1 = sim.calculate_protect_time({"cache_times": 0}), sim.calculate_protect_time({"cache_times": 1})
        return ["A YOLOv3 request arrives. A YOLOv3 pod finished its last request and is in <b>PROTECT</b> (warm).",
                "AISS: the request takes that pod before ATS-I runs, so no new container starts.",
                f"Cold start avoided: <span class='ok'>{cold} s</span> (the simulator's YOLOv3 inference start delay).",
                f"The pod's protect window restarts, longer after a reuse: {p0} s → <b>{p1} s</b>."]
    return []


with t_pipe:
    ss.setdefault("pipe_scn", None)
    bc = st.columns(4)
    for col, (key, sc) in zip(bc, SCENARIOS.items()):
        col.button(sc["label"], use_container_width=True, key=f"scn_{key}",
                   type="primary" if ss["pipe_scn"] == key else "secondary",
                   on_click=ss.__setitem__, args=("pipe_scn", key))
    bc[3].button("🔄 Reset", use_container_width=True, key="scn_reset",
                 on_click=ss.__setitem__, args=("pipe_scn", None))
    scn = ss["pipe_scn"]
    st.markdown(pipeline_svg(scn), unsafe_allow_html=True)
    if scn is None:
        st.markdown(theme.glass_card("Pick a scenario to light up the path an event takes through DeepBoot.",
                                     title="Decision trace", accent=theme.CYAN), unsafe_allow_html=True)
    else:
        items = "".join(f"<li>{s}</li>" for s in trace_steps(scn))
        st.markdown(theme.glass_card(f'<div class="trace"><ol>{items}</ol></div>',
                                     title=f"Decision trace · {SCENARIOS[scn]['label'].split(' ', 1)[1]}",
                                     accent=theme.TEAL), unsafe_allow_html=True)
    with st.expander("Implementation & paper reference"):
        st.markdown(
            "- **Routing.** At every 60 s tick the training policy runs (`dp.py` `DeepBoot.optimize` → "
            "`allocate_elastic` + `max_value_dp`). Between ticks, inference arrivals go to "
            "`InferScheduler.ATSI_infer_schedule`: `_schedule_empty_or_sleep_gpu` (empty, then SLEEP GPUs), then "
            "`_schedule_training_gpu` (reclaim). Paper: Alg. 1–2 (ATS-T), Alg. 3 (ATS-I).\n"
            "- **Warm reuse comes first.** A request whose app has a PROTECT/SLEEP pod takes it inside `Job.step` "
            "(simulator.py), before ATS-I is involved. AISS=1 keeps finished pods in PROTECT; AISS=0 deletes them.\n"
            "- **AFE** is modelled as a smaller rescale delay (`Job.calculate_rescale_time`, `FIRST_DELAY`/"
            "`NEXT_DELAY` in applications.py); with AFE off `Job.reallocate` uses `APPLICATIONS_DELAY`. The paper's "
            "Redis-synchronised elastic restart (Sec. V) is not simulated step by step.\n"
            "- **Trace numbers** come from the same sandbox inputs as the other tabs, run through the real "
            "methods. The 'restart factor' shown is dp.py's formula max(age − 10·r, 0)/(age + 10), recomputed "
            "for display.")
        st.markdown(theme.badge("paperonly") + " AFE's state-sync steps are paper-described only.",
                    unsafe_allow_html=True)


# ====================================================== Tab 2: ATS-T knapsack
with t_atst:
    c1, c2 = st.columns(2)
    gpus = c1.slider("Available GPUs", 4, 64, 16, key="atst_gpus")
    mult = c2.select_slider("Restart cost multiplier", MULTS, value=1.0, key="atst_mult",
                            format_func=lambda m: f"{m:g}×")
    res, free = run_atst(gpus, mult), run_atst(gpus, mult, no_penalty=True)
    kinds = [classify(r, fr) for r, fr in zip(res["rows"], free["rows"])]
    color = {"up": theme.TEAL, "down": theme.ROSE, "penalty": theme.VIOLET, "same": theme.TRAINING}
    label = {"up": "grew", "down": "shrank", "penalty": "kept · restart cost", "same": "kept"}
    names = [r["name"] for r in res["rows"]]
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Before", x=names, y=[r["before"] for r in res["rows"]],
                         marker_color="rgba(148,163,184,0.35)", text=[r["before"] for r in res["rows"]],
                         textposition="outside"))
    fig.add_trace(go.Bar(name="After ATS-T", x=names, y=[r["after"] for r in res["rows"]],
                         marker_color=[color[k] for k in kinds],
                         text=[f"{r['after']} · {label[k]}" for r, k in zip(res["rows"], kinds)],
                         textposition="outside"))
    fig.update_layout(barmode="group", height=360 * theme.visual_scale(), yaxis_title="GPUs",
                      legend=dict(orientation="h", y=1.12), margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    n_pen, n_up, n_dn = kinds.count("penalty"), kinds.count("up"), kinds.count("down")
    st.markdown(f'<div class="sb-now"><b>{n_up}</b> grew · <b>{n_dn}</b> shrank · '
                f'<b>{n_pen}</b> kept their size only because restarting costs more than it gains.</div>',
                unsafe_allow_html=True)
    with st.expander("How this is computed"):
        st.dataframe(pandas.DataFrame([{
            "job": r["name"], "GPUs before": r["before"], "GPUs after": r["after"],
            "without penalty": fr["after"], "age (s)": r["age"], "restarts": r["restarts"],
            "restart factor": round(r["factor"], 3), "SPEEDUP before": round(r["s_before"], 2),
            "SPEEDUP after": round(r["s_after"], 2)} for r, fr in zip(res["rows"], free["rows"])]),
            hide_index=True, use_container_width=True)
        st.caption("Real solver: dp.DeepBoot.allocate_elastic (group knapsack via max_value_dp). Sandbox inputs "
                   "(allocations, ages, restarts) are hand-set; speedup curves are simulator.Job profiles at epoch 0. "
                   "The multiplier m is applied by passing age/m, which equals dp.py's penalty with delay = 10·m s. "
                   "'Without penalty' reruns the same solver with the factor at 1. If fewer GPUs exist than the "
                   "previous allocation used, allocations on missing workers are dropped before solving.")


# ======================================================== Tab 3: ATS-I victim
with t_atsi:
    res = run_atsi()
    pk = res["pick"]
    guess = ss.get("atsi_guess")
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        alloc = {a: [n for n in range(ATSI_STATE.shape[1]) for _ in range(int(ATSI_STATE[i, n]))]
                 for i, a in enumerate(ATSI_JOBS)}
        snap = {"allocations": alloc, "pods": {}, "rescaling": []}
        if guess:
            n = pk["node"]
            alloc = {k: list(v) for k, v in alloc.items()}
            alloc[pk["app"]].remove(n)
            alloc["inference-burst"] = [n]
            snap = {"allocations": alloc, "pods": {"inference-burst": {"status": "RUNNING", "app": "infer",
                                                                         "curr_job": "burst"}}, "rescaling": []}
        st.markdown(cluster_html(snap, ATSI_STATE.shape[1], 4, focus={pk["app"]} if guess else set()),
                    unsafe_allow_html=True)
        st.markdown(f'<div class="sb-now">{"After ATS-I: the request runs on the reclaimed GPU." if guess else "Cluster full. An inference request needs 1 GPU: which training job should give one up?"}</div>',
                    unsafe_allow_html=True)
    with right:
        bc = st.columns(2)
        for i, a in enumerate(ATSI_JOBS):
            n = int(np.argmax(ATSI_STATE[i]))
            bc[i % 2].button(f"Take from {NAMES[a]} · {int(ATSI_STATE[i].sum())} GPU", key=f"guess_{a}",
                             use_container_width=True, type="primary" if guess == a else "secondary",
                             disabled=guess is not None, on_click=ss.__setitem__, args=("atsi_guess", a))
        if guess:
            cands = sorted(res["cands"], key=lambda c: c["total"])
            g = next(c for c in res["cands"] if c["app"] == guess)
            pc = next(c for c in res["cands"] if c["pick"])
            cols = [theme.TEAL if c["pick"] else (theme.VIOLET if c["app"] == guess else "rgba(148,163,184,0.35)")
                    for c in cands]
            fig = go.Figure(go.Bar(
                y=[f"{NAMES[c['app']]} · W{c['node']}" for c in cands], x=[c["total"] for c in cands],
                orientation="h", marker_color=cols,
                text=[f"{c['total']:.2f}" + ("  ← ATS-I" if c["pick"] else "") + ("  ← you" if c["app"] == guess and not c["pick"] else "")
                      for c in cands], textposition="outside"))
            fig.add_vline(x=res["base_total"], line_dash="dot", line_color=theme.MUTED,
                          annotation_text=f"before: {res['base_total']:.2f}", annotation_position="top")
            lo = min(c["total"] for c in cands)
            fig.update_layout(height=260 * theme.visual_scale(), xaxis_title="Total cluster SPEEDUP kept",
                              xaxis_range=[lo * 0.9, res["base_total"] * 1.08], margin=dict(l=10, r=10, t=30, b=10))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            if guess == pk["app"]:
                st.markdown(f'<div class="sb-now"><b>You matched ATS-I.</b> Taking from {NAMES[guess]} keeps '
                            f'{pc["total"]:.2f} of {res["base_total"]:.2f}.</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="sb-now">You kept {g["total"]:.2f}; ATS-I picked <b>{NAMES[pk["app"]]}</b> '
                            f'and kept {pc["total"]:.2f} (+{pc["total"] - g["total"]:.2f}).</div>', unsafe_allow_html=True)
            st.button("↺ Try again", key="atsi_again", on_click=ss.pop, args=("atsi_guess", None))
    with st.expander("How this is computed"):
        st.dataframe(pandas.DataFrame([{"take 1 GPU from": NAMES[c["app"]], "worker": c["node"],
                                        "its SPEEDUP before": round(c["own_before"], 3),
                                        "its SPEEDUP after": round(c["own_after"], 3),
                                        "total SPEEDUP kept": round(c["total"], 3), "ATS-I pick": c["pick"]}
                                       for c in res["cands"]]), hide_index=True, use_container_width=True)
        st.caption("Real search: infer_scheduler.InferScheduler._schedule_training_gpu enumerates every feasible "
                   "(training job, worker) GPU, scores each remaining cluster with _get_job_speedups and keeps the "
                   "argmax of total SPEEDUP (= the minimum ΔSPEEDUP of paper Alg. 3). The allocation is hand-set; "
                   "speedup curves are simulator.Job profiles at epoch 0.")


# ======================================================== Tab 4: AFE stopwatch
with t_afe:
    c1, c2, c3 = st.columns([1.1, 1, 1.4])
    app = c1.selectbox("Model", ["cifar10", "bert", "imagenet", "yolov3"], format_func=NAMES.get, key="afe_app")
    n_ev = c2.slider("Resize events", 1, 15, 5, key="afe_n")
    kind = c3.radio("Resize type", list(RESIZES), horizontal=False, key="afe_kind")
    WINDOW = 3600
    d0, d1 = resize_delay(app, kind, False), resize_delay(app, kind, True)
    stall = {"Stop-resume (AFE=0)": n_ev * d0, "DeepBoot elastic (AFE=1)": n_ev * d1}
    ys = list(stall)
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Training", y=ys, x=[max(WINDOW - stall[y], 0) for y in ys], orientation="h",
                         marker_color=theme.TRAINING, text=[f"{max(WINDOW - stall[y], 0):,} s" for y in ys],
                         textposition="inside"))
    fig.add_trace(go.Bar(name="Stalled while resizing", y=ys, x=[stall[y] for y in ys], orientation="h",
                         marker_color=theme.ROSE, text=[f"{stall[y]:,} s" for y in ys], textposition="outside"))
    fig.update_layout(barmode="stack", height=250 * theme.visual_scale(), xaxis_title="Seconds in one hour of training",
                      xaxis_range=[0, WINDOW * 1.05], legend=dict(orientation="h", y=1.25),
                      margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.markdown(f'<div class="sb-now">{n_ev} × {kind.split(" (")[0].lower()}: <b>{n_ev * (d0 - d1):,} s</b> of '
                f'training time saved ({d0} s → {d1} s per resize).</div>', unsafe_allow_html=True)
    with st.expander("How this is computed"):
        st.markdown(f"- **AFE=0** pause per resize = `APPLICATIONS_DELAY['{app}']` = **{d0} s** (Job.reallocate).\n"
                    f"- **AFE=1** pause = `Job.calculate_rescale_time(origin, current)` = **{d1} s**: shrink → "
                    f"`NEXT_DELAY` ({apps_mod.NEXT_DELAY[app]} s); grow → NEXT + (FIRST − NEXT)·added/new; "
                    f"same size on new workers → `FIRST_DELAY` ({apps_mod.FIRST_DELAY[app]} s), no saving.\n"
                    "- Training time = one hour minus the pauses (illustrative window; the real simulator also pauses "
                    "for the first start, not counted here).")
        st.markdown(theme.badge("paper") + " Paper Table I restart time (stop-resume s, AFE s), for comparison:",
                    unsafe_allow_html=True)
        st.dataframe(pandas.DataFrame([{"model": k, "stop-resume (s)": v[0], "AFE (s)": v[1]}
                                       for k, v in TABLE1_RESTART_S.items()]), hide_index=True,
                     use_container_width=True)
        st.caption("The simulator's stop-resume delays are lower than the paper's measurements (e.g. ImageNet "
                   "35 s vs 149.5 s).")


# ======================================================= Tab 5: AISS warm pods
SAME_MODEL = "yolov3"
NEW_MODELS = ["bert", "cifar10", "imagenet", "deepspeech2", "ncf"]


def aiss_state():
    return ss.setdefault("aiss", {"pods": [], "paid": 0, "saved": 0, "hits": 0, "next": 0, "last": None, "deleted": 0})


def fire(model: str, aiss_on: bool) -> None:
    s = aiss_state()
    cold = int(apps_mod.APPLICATIONS_DELAY[f"infer-{model}"])
    warm = [p for p in s["pods"] if p["model"] == model and (p["status"] == "SLEEP" or (p["status"] == "PROTECT" and aiss_on))]
    if warm:  # Job.step: reuse the warm pod with the most cache hits
        p = max(warm, key=lambda x: x["cache"])
        p["cache"] = 0 if p["status"] == "SLEEP" else p["cache"] + 1
        p["live"] = sim.calculate_protect_time({"cache_times": p["cache"]})
        p["status"] = "RUNNING"
        s["saved"] += cold
        s["hits"] += 1
        s["last"] = f"{NAMES[model]} request reused warm pod <b>{p['name']}</b>: {cold} s cold start avoided."
        return
    k = 1 + sum(1 for p in s["pods"] if p["model"] == model)
    name = f"{model}-pod{k}"
    s["pods"].append({"name": name, "model": model, "status": "RUNNING", "live": 30, "cache": 0, "cold": True})
    s["paid"] += cold
    s["last"] = f"No warm {NAMES[model]} pod: new pod {name} paid a <b>{cold} s</b> cold start."


def advance(seconds: int, aiss_on: bool) -> None:
    s = aiss_state()
    done = [p for p in s["pods"] if p["status"] == "RUNNING"]
    for p in done:  # request finishes within the interval (Cluster.update_infer_pod_status)
        if aiss_on:
            p["status"], p["live"] = "PROTECT", sim.calculate_protect_time({"cache_times": p["cache"]})
        else:
            p["status"] = "DELETED"
    if not aiss_on:
        s["deleted"] += len(done)
        s["pods"] = [p for p in s["pods"] if p["status"] != "DELETED"]
    for _ in range(seconds):
        for p in s["pods"]:
            if p["status"] in ("PROTECT", "SLEEP"):
                if p["live"] > 0:
                    p["live"] -= 1
                else:
                    p["status"], p["cache"] = "SLEEP", 0
    s["last"] = (f"{seconds} s idle: finished pods {'stay warm (PROTECT, then SLEEP)' if aiss_on else 'were deleted (AISS off)'}.")


# Button callbacks run before the script, so no st.rerun() is needed (a mid-script
# rerun would reset widgets on later tabs). AISS on/off is read from its toggle.
def _on_fire_same() -> None:
    fire(SAME_MODEL, ss.get("aiss_on", True))


def _on_fire_new() -> None:
    s = aiss_state()
    fire(NEW_MODELS[s["next"] % len(NEW_MODELS)], ss.get("aiss_on", True))
    s["next"] += 1


def _on_advance() -> None:
    advance(30, ss.get("aiss_on", True))


def pod_row(p) -> str:
    order = ["COLD", "RUNNING", "PROTECT", "SLEEP"]
    cur = order.index(p["status"])
    chips = []
    for i, stt in enumerate(order):
        cls = "on " + stt if i == cur else ("done" if i < cur or (stt == "COLD" and p["cold"]) else "")
        chips.append(f'<span class="pod-st {cls}">{stt}</span>')
    live = f'protect {p["live"]} s left · reuses {p["cache"]}' if p["status"] == "PROTECT" else (
        "warm, GPU reclaimable" if p["status"] == "SLEEP" else "serving")
    return (f'<div class="pod-row"><span class="pod-name">{p["name"]}</span>'
            + '<span style="color:rgba(148,163,184,.4)">→</span>'.join(chips)
            + f'<span class="pod-live">{live}</span></div>')


with t_aiss:
    s = aiss_state()
    top = st.columns([1, 1, 1, 0.8, 0.9])
    aiss_on = top[4].toggle("AISS on", value=True, key="aiss_on")
    nxt_model = NEW_MODELS[s["next"] % len(NEW_MODELS)]
    top[0].button(f"🎯 Same-model request ({NAMES[SAME_MODEL]})", use_container_width=True, key="aiss_same",
                  on_click=_on_fire_same)
    top[1].button(f"🆕 New-model request ({NAMES[nxt_model]})", use_container_width=True, key="aiss_new",
                  on_click=_on_fire_new)
    top[2].button("⏳ Advance 30 s idle", use_container_width=True, key="aiss_adv", on_click=_on_advance)
    top[3].button("↺ Reset", use_container_width=True, key="aiss_reset", on_click=ss.pop, args=("aiss", None))
    left, right = st.columns([2.2, 1], gap="large")
    with left:
        if s["pods"]:
            st.markdown("".join(pod_row(p) for p in s["pods"]), unsafe_allow_html=True)
        else:
            st.markdown('<div class="pod-row"><span class="pod-name">no pods yet</span>'
                        '<span class="pod-st on COLD">COLD</span><span class="pod-live">the first request of a model '
                        'always pays a cold start</span></div>', unsafe_allow_html=True)
        if s["last"]:
            st.markdown(f'<div class="sb-now">{s["last"]}</div>', unsafe_allow_html=True)
    with right:
        st.metric("Cold-start seconds saved", f"{s['saved']} s", help="Sum of the start delays warm reuses avoided.")
        m1, m2 = st.columns(2)
        m1.metric("Paid", f"{s['paid']} s")
        m2.metric("Warm hits", s["hits"])
    with st.expander("How this is computed"):
        st.markdown(
            "- Cold-start delay per model = `APPLICATIONS_DELAY['infer-<model>']` "
            + ", ".join(f"{NAMES[m]} {apps_mod.APPLICATIONS_DELAY['infer-' + m]} s" for m in [SAME_MODEL] + NEW_MODELS) + ".\n"
            f"- Protect window = `calculate_protect_time` = min(30 + 15·reuses, 120) s × protect scale "
            f"(now {sim.PROTECT_TIMES:g}): reuses 0 → {sim.calculate_protect_time({'cache_times': 0})} s, "
            f"1 → {sim.calculate_protect_time({'cache_times': 1})} s, 2 → {sim.calculate_protect_time({'cache_times': 2})} s.\n"
            "- Rules mirrored from `Job.step` / `Cluster.update_infer_pod_status`: a request reuses a PROTECT pod "
            "(AISS on) or a SLEEP pod; reuse from PROTECT adds a cache hit, from SLEEP resets it; when the protect "
            "window runs out the pod goes to SLEEP. With AISS off a finished pod is deleted.\n"
            "- Simplifications: each request finishes within the next 30 s step; a SLEEP pod whose GPU is taken by "
            "ATS-I (and then removed) is not modelled here.")
