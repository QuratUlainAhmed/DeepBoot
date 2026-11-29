"""DeepBoot Interactive Scheduling Simulator — Home / simulation setup.

Run from the repository root:
    conda activate deepboot-dash
    streamlit run dashboard/app.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st  # noqa: E402

from dashboard.components import common, theme  # noqa: E402
from dashboard.data import paper_reference  # noqa: E402
from dashboard.engine import state_manager  # noqa: E402
from dashboard.engine.sim_bridge import POLICY_LABELS, SimConfig  # noqa: E402
from dashboard.engine.workload_manager import describe, load_workload, reduced_scenario  # noqa: E402


ARCHITECTURE_STAGES = [
    {
        "name": "Training job arrival",
        "kind": "training",
        "simple": "A submitted training job joins the simulator's workload.",
        "purpose": "The simulator observes training arrivals from workload rows or dashboard submissions. An arrival is an event; it does not guarantee that the job receives GPUs immediately.",
        "inputs": "Training workload row: application, submission time, and job parameters.",
        "outputs": "A training job in the simulation, eligible for allocation when its scheduler runs.",
        "flags": "No dedicated arrival flag. The selected workload/scenario controls which recorded arrivals exist.",
        "operation": "Arrival → waiting job",
        "source": "simulator.py: Cluster.event_update; dashboard/engine/simulation_controller.py: inject",
    },
    {
        "name": "ATS-T · training GPU allocation",
        "kind": "scheduling",
        "simple": "The training scheduler chooses how many GPUs jobs can use.",
        "purpose": "With the DeepBoot `dp` policy, ATS-T uses elastic allocation and a group-knapsack optimization based on job value/speedup and restart penalty. It runs on training scheduling ticks, not on every event.",
        "inputs": "Active training jobs, candidate GPU allocations, and resources not held by inference pods.",
        "outputs": "Updated training allocations; a changed allocation can cause a modeled rescale delay.",
        "flags": "`--policy dp` selects ATS-T; `--interval` controls training ticks. Other policies use their own training scheduler.",
        "operation": "Job options → value/knapsack → allocation",
        "source": "dp.py: DeepBoot.optimize, allocate_elastic, max_value_dp; simulator.py: Cluster.event_update",
    },
    {
        "name": "Inference request arrival",
        "kind": "inference",
        "simple": "An inference request enters the workload and may wait for a placement.",
        "purpose": "Arrivals are distinct from scheduling: a request can be pending until an inference scheduling path is invoked and suitable resources are found.",
        "inputs": "Inference workload row: application, arrival time, and request/job parameters.",
        "outputs": "A new inference job, either awaiting placement or subsequently served.",
        "flags": "The selected workload/scenario supplies arrivals; `--INFER_SCHEDULER` selects how inference scheduling is triggered.",
        "operation": "Request → pending",
        "source": "simulator.py: Cluster.event_update; dashboard/engine/simulation_controller.py: _describe_step",
    },
    {
        "name": "ATS-I · inference scheduling",
        "kind": "scheduling",
        "simple": "When its scheduling path runs, inference is placed using available or reclaimable resources.",
        "purpose": "ATS-I considers empty GPUs, then SLEEP-pod GPUs, then may reclaim training GPU capacity according to the implementation's remaining-SPEEDUP criterion. This is conditional; not every scheduler event follows this path.",
        "inputs": "Waiting inference requests, current allocations, and inference pod states.",
        "outputs": "Inference placement, possible training allocation changes, or a request that remains queued.",
        "flags": "`--INFER_SCHEDULER 1` enables the between-tick inference path; `--random_allocate 1` selects RANDOM instead of ATS-I; `--ARYL 1` enables worker-level reclaim. For Pollux, disabling the separate path lets its policy optimize on each event.",
        "operation": "Empty GPU → SLEEP pod → possible training reclaim",
        "source": "infer_scheduler.py: InferScheduler.ATSI_infer_schedule; dashboard/components/job_cards.py: ATS-I branch description",
    },
    {
        "name": "AFE · training rescale delay",
        "kind": "resource",
        "simple": "If a training allocation changes, the simulator models the delay before training resumes.",
        "purpose": "AFE changes the modeled rescale-delay calculation. It is relevant only when an allocation change requiring rescaling occurs; it is not a scheduler and does not run on every event.",
        "inputs": "A training allocation change and its origin/current placement.",
        "outputs": "A rescale delay; training progress pauses while that delay counts down.",
        "flags": "`--AFE 1` enables the AFE first/next delay model; with AFE off, the stop-resume baseline delay model is used.",
        "operation": "Allocation change → delay model → training resumes",
        "source": "simulator.py: Job.reallocate, Job.calculate_rescale_time",
    },
    {
        "name": "AISS · inference pod lifecycle",
        "kind": "inference",
        "simple": "Finished inference pods may remain warm for reuse or be removed.",
        "purpose": "AISS governs the finished-pod lifecycle and warm-reuse opportunity. Pod states and expiration determine whether a pod is reusable or its GPU capacity can be reclaimed.",
        "inputs": "Inference completion, pod status, reuse requests, and protection time.",
        "outputs": "A pod in a lifecycle state, a same-application warm reuse, or pod removal.",
        "flags": "`--AISS 1` retains finished pods for warm reuse; `--AISS 0` deletes finished pods. `--protect_times` affects the protection lifetime.",
        "operation": "RUNNING → PROTECT → SLEEP / reuse / removal",
        "source": "simulator.py: update_infer_pod_status, Job.step; dashboard/engine/simulation_controller.py: _pod_events",
    },
    {
        "name": "GPU cluster · simulator execution",
        "kind": "cluster",
        "simple": "The simulator advances jobs and resource state on its simulated clock.",
        "purpose": "The cluster model applies allocations, progresses training/inference jobs, and records events and metrics. It is a simulation—not a claim about physical GPU identities or hardware execution.",
        "inputs": "Current job states, allocations, pod lifecycle, and simulated time.",
        "outputs": "Updated progress/resource state, events, completion times, and dashboard metrics.",
        "flags": "`--min-nodes`, `--num-gpus`, workload/scenario, and scheduler settings define the simulated environment.",
        "operation": "State + allocations → simulated progress → events/metrics",
        "source": "simulator.py: Cluster and Job; dashboard/engine/simulation_controller.py",
    },
]

SCENARIOS = {
    "A training job arriving": {
        "stages": [0, 1, 4, 6],
        "summary": "The job becomes eligible for allocation. At a training tick, the configured training policy may assign GPUs; if an existing training allocation changes, the selected rescale-delay model applies.",
        "caveat": "The arrival itself does not establish a particular GPU count or guarantee an immediate scheduler run.",
    },
    "An inference request arriving while GPUs are occupied": {
        "stages": [2, 3, 5, 6],
        "summary": "The request enters the workload. When inference scheduling runs, ATS-I considers available paths, including SLEEP-pod capacity. If it cannot place the request, it can remain queued; allocation depends on the actual state and configuration.",
        "caveat": "This overview does not know the request's actual placement. A running simulation's recorded events are shown on the other dashboard pages.",
    },
    "An inference request requiring GPU reclamation": {
        "stages": [2, 3, 4, 6],
        "summary": "If the ATS-I path reaches training reclamation, it evaluates reclaim candidates using the implementation's remaining-SPEEDUP criterion. A resulting training allocation change can incur the configured rescale delay.",
        "caveat": "Reclamation is a possible branch, not an outcome promised for every request. This is an illustrative path, not a scheduler decision.",
    },
    "An inference pod being reused or entering another lifecycle state": {
        "stages": [2, 5, 3, 6],
        "summary": "A same-application request may reuse a warm pod when the lifecycle state permits it. Otherwise a pod can age from PROTECT to SLEEP, be removed, or have its GPU capacity reclaimed, depending on state and flags.",
        "caveat": "The exact transition depends on simulated events, AISS, and protection lifetime; no pod identity or current transition is assumed here.",
    },
}

RELATED_STAGES = {
    0: {1},
    1: {0, 3, 4, 6},
    2: {3, 5},
    3: {1, 2, 4, 5, 6},
    4: {1, 3, 6},
    5: {2, 3, 6},
    6: {1, 3, 4, 5},
}


def _select_architecture_stage(stage_index: int) -> None:
    st.session_state["architecture_stage"] = ARCHITECTURE_STAGES[stage_index]["name"]


ctl = common.page("Home", "🛰️")

PALETTE = {
    "training": "#3B82F6",
    "inference": "#A855F7",
    "scheduling": "#F59E0B",
    "resource": "#34D399",
    "cluster": "#22D3EE",
}

st.markdown(
    """
    <style>
    .home-lead {color:#94A3B8; font-size:1rem; margin:-6px 0 18px; max-width:860px;}
    .arch-pipeline {display:grid; grid-template-columns:repeat(7,minmax(110px,1fr)); gap:8px;
      margin:6px 0 14px; overflow-x:auto; padding:2px 2px 8px;}
    .arch-stage {min-height:88px; border:1px solid #334155; border-radius:10px; padding:11px 11px;
      background:rgba(15,23,42,.7); transition:border-color .18s ease,opacity .18s ease;}
    .arch-stage.active {border-color:var(--stage); box-shadow:0 0 0 1px var(--stage);}
    .arch-stage.related {border-color:#475569;}
    .arch-stage.dim {opacity:.45;}
    .arch-stage .arch-no {font:600 .66rem ui-monospace,monospace; color:#94A3B8; letter-spacing:.08em;}
    .arch-stage .arch-name {font-weight:650; color:#F1F5F9; font-size:.84rem; line-height:1.3; margin-top:6px;}
    .arch-detail {border:1px solid #334155; border-radius:12px; background:rgba(15,23,42,.6);
      padding:16px 20px; margin:4px 0 10px;}
    .arch-detail .arch-eyebrow {color:var(--stage); font-weight:700; font-size:.72rem; letter-spacing:.09em; text-transform:uppercase;}
    .arch-detail .arch-simple {color:#E2E8F0; font-size:1rem; margin:6px 0 8px;}
    .arch-detail .arch-copy {color:#CBD5E1; font-size:.88rem; line-height:1.55;}
    .arch-operation {display:inline-block; border:1px solid rgba(148,163,184,.2); background:rgba(30,41,59,.65);
      border-radius:8px; padding:6px 10px; color:#E2E8F0; font:.78rem ui-monospace,monospace; margin-top:10px;}
    .scenario-note {border:1px solid rgba(34,211,238,.25); background:rgba(8,47,73,.24); border-radius:10px;
      padding:12px 15px; color:#CBD5E1; font-size:.88rem; line-height:1.5;}
    @media(max-width:900px) {.arch-pipeline {grid-template-columns:repeat(4,minmax(120px,1fr));}}
    @media(max-width:560px) {.arch-pipeline {grid-template-columns:repeat(2,minmax(120px,1fr));}}
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------ header + current simulation
st.title("DeepBoot Interactive Scheduling Simulator")
st.markdown(
    '<div class="home-lead">Runs the unmodified DeepBoot research simulator one scheduling step at a time '
    "and shows what it decides.</div>",
    unsafe_allow_html=True,
)

cur = state_manager.controller()
d = describe(cur.initial_workload)
st.markdown(f"**Current simulation:** {state_manager.store()['scenario'].get('label', '—')}")
m = st.columns(4)
m[0].metric("Training jobs", f"{d['training']:,}")
m[1].metric("Inference requests", f"{d['inference']:,}")
m[2].metric("Last arrival", f"{d['last_arrival_s']:,} s")
m[3].metric("Scheduler", cur.cfg.policy)
if cur.cfg.policy == "pollux":
    st.info("Pollux's NSGA-II is unseeded and takes ≈1 s per decision, so runs are slower and not bit-reproducible.")
with st.expander("Equivalent command line"):
    st.code(cur.cfg.cli_flags(), language="bash")

tab_setup, tab_arch, tab_about = st.tabs(["⚙️ Set up a simulation", "🧭 How DeepBoot works", "ℹ️ About"])

# ------------------------------------------------------------------ tab 1: setup
with tab_setup:
    with st.form("setup"):
        c1, c2, c3 = st.columns(3)
        policy = c1.selectbox("Training scheduler", list(POLICY_LABELS), format_func=POLICY_LABELS.get,
                              help="--policy")
        scale = c2.selectbox("Workload", ["small", "middle", "large"])
        mode = c3.radio("Scenario", ["Reduced (interactive)", "Full trace"], horizontal=True,
                        help="Reduced keeps real rows only: the first N training jobs plus inference arrivals in a window. "
                             "A full small trace takes about 11–35 min of wall time.")

        with st.expander("Scheduler flags"):
            f1, f2 = st.columns(2)
            afe = f1.toggle("AFE", value=False, help="--AFE 1: use the AFE rescale-delay model (applications.FIRST/NEXT_DELAY)")
            aiss = f1.toggle("AISS", value=True, help="--AISS 1: keep finished inference pods in PROTECT for warm reuse")
            aryl = f1.toggle("Aryl worker-level reclaim", value=False, help="--ARYL 1")
            infer_path = f2.radio("Inference allocation", ["ATS-I", "RANDOM"], horizontal=True,
                                  help="--random_allocate 0 (ATS-I) or 1 (RANDOM)")
            protect = f2.select_slider("Protection scale", [0.0, 1.0, 2.0, 4.0], value=1.0, help="--protect_times")
            pollux_atsi = f2.toggle("Pollux only: use ATS-I between ticks", value=False,
                                    help="--INFER_SCHEDULER 1. Off = NSGA-II also schedules inference on every event (as in E05). "
                                         "Ignored for other policies.")

        with st.expander("Reduced scenario size"):
            r1, r2, r3 = st.columns(3)
            n_tr = r1.slider("Training jobs", 2, 40, 8)
            win = r2.slider("Inference window (s)", 300, 7200, 1800, step=300)
            ex_img = r3.toggle("Exclude ImageNet (≈10 h jobs)", value=True)

        go = st.form_submit_button("Create simulation", type="primary")
        st.caption("Creating a simulation replaces the current one for everyone on this server.")

    if go:
        base = load_workload(scale)
        if mode.startswith("Reduced"):
            w = reduced_scenario(base, n_tr, win, ("imagenet",) if ex_img else ())
            label = f"Reduced {scale}.csv ({n_tr} training, inference ≤ {win} s)"
        else:
            w = base
            label = f"Full {scale}.csv trace"
        infer_sched = int(pollux_atsi) if policy == "pollux" else 1
        cfg = SimConfig(policy=policy, AFE=int(afe), AISS=int(aiss), ARYL=int(aryl),
                        random_allocate=int(infer_path == "RANDOM"), protect_times=float(protect),
                        INFER_SCHEDULER=infer_sched, REPAIR_TRAIN=0 if policy == "pollux" else 1,
                        workload=f"{scale}.csv" if mode.startswith("Full") else f"reduced-{scale}.csv")
        state_manager.new_simulation(w, cfg, {"label": label, "base": scale})
        st.rerun()

# ------------------------------------------------------------------ tab 2: architecture explorer
with tab_arch:
    st.caption("Pick a stage to see what it does. Stages are conditional: not every event passes through all of them.")
    stage_names = [stage["name"] for stage in ARCHITECTURE_STAGES]
    if st.session_state.get("architecture_stage") not in stage_names:
        st.session_state["architecture_stage"] = stage_names[0]
    selected_stage_name = st.radio("Architecture stage", stage_names, horizontal=True,
                                   key="architecture_stage", label_visibility="collapsed")
    stage_index = stage_names.index(selected_stage_name)
    selected_stage = ARCHITECTURE_STAGES[stage_index]

    active_scenario_name = st.session_state.get("architecture_scenario", next(iter(SCENARIOS)))
    active_scenario = SCENARIOS.get(active_scenario_name, {}).get("stages", [])
    connected_stages = RELATED_STAGES[stage_index]
    cards = []
    for index, stage in enumerate(ARCHITECTURE_STAGES):
        if index == stage_index:
            emphasis = "active"
        elif index in active_scenario or index in connected_stages:
            emphasis = "related"
        else:
            emphasis = "dim"
        cards.append(
            f'<div class="arch-stage {emphasis}" style="--stage:{PALETTE[stage["kind"]]}">'
            f'<div class="arch-no">STAGE {index + 1:02d}</div>'
            f'<div class="arch-name">{stage["name"]}</div></div>'
        )
    st.markdown('<div class="arch-pipeline">' + "".join(cards) + "</div>", unsafe_allow_html=True)

    st.markdown(
        f'<div class="arch-detail" style="--stage:{PALETTE[selected_stage["kind"]]}">'
        f'<div class="arch-eyebrow">{selected_stage["kind"]} · stage {stage_index + 1} of {len(ARCHITECTURE_STAGES)}</div>'
        f'<h3 style="margin:5px 0 0;color:#F8FAFC">{selected_stage["name"]}</h3>'
        f'<div class="arch-simple">{selected_stage["simple"]}</div>'
        f'<div class="arch-copy">{selected_stage["purpose"]}</div>'
        f'<div class="arch-operation">{selected_stage["operation"]}</div>'
        "</div>",
        unsafe_allow_html=True,
    )
    with st.expander("Inputs, outputs, flags and source code"):
        st.markdown(
            f"**Inputs:** {selected_stage['inputs']}\n\n"
            f"**Outputs:** {selected_stage['outputs']}\n\n"
            f"**Configuration:** {selected_stage['flags']}\n\n"
            f"**Implementation:** `{selected_stage['source']}`"
        )

    nav_prev, _, nav_next = st.columns([1, 4, 1])
    nav_prev.button("← Previous", disabled=stage_index == 0, on_click=_select_architecture_stage,
                    args=(max(0, stage_index - 1),), use_container_width=True)
    nav_next.button("Next →", disabled=stage_index == len(ARCHITECTURE_STAGES) - 1,
                    on_click=_select_architecture_stage,
                    args=(min(len(ARCHITECTURE_STAGES) - 1, stage_index + 1),), use_container_width=True)

    with st.expander("Walk through a scenario"):
        scenario_name = st.selectbox("Scenario", list(SCENARIOS), key="architecture_scenario")
        scenario = SCENARIOS[scenario_name]
        st.session_state["architecture_scenario_stages"] = scenario["stages"]
        st.markdown(
            f'<div class="scenario-note"><b>Illustrative path, not a live scheduler decision</b><br>'
            f'{scenario["summary"]}<br><span style="color:#94A3B8">{scenario["caveat"]}</span></div>',
            unsafe_allow_html=True,
        )
        st.caption("The stages in this scenario are highlighted in the row above.")

# ------------------------------------------------------------------ tab 3: about
with tab_about:
    st.markdown("Every result in the dashboard carries a badge that says where it came from:")
    st.markdown(theme.badge("paper") + theme.badge("repo") + theme.badge("proto") + theme.badge("paperonly"),
                unsafe_allow_html=True)
    st.caption("Paper values are read from figures. Repository experiments are the team's retained runs. "
               "Prototype results are runs made in this app.")
    st.markdown("**Pages**")
    st.markdown(
        "1. **Cluster Overview**: the 16×4 GPU grid, current or replayed.\n"
        "2. **Job Management**: submit training and inference jobs; queues and status.\n"
        "3. **Interactive Simulation**: play, pause, step, run-until; event timeline.\n"
        "4. **ATS & AFE**: the inside of each decision (knapsack, reclaim search, rescale delay, pod lifecycle).\n"
        "5. **Performance Analytics**: metrics of this run or any repository experiment.\n"
        "6. **Experiment Comparison**: E01–E08, ablations, and paper figure values.")
    with st.expander("Known caveats of this reproduction"):
        for c in paper_reference.KNOWN_CAVEATS:
            st.markdown(f"- {c}")