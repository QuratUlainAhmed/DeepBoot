# CLAUDE.md: DeepBoot dashboard redesign

This file is for work inside `dashboard/`. It takes priority over the research-audit instructions in the root `Claude.md` whenever the task is about the dashboard.

## Goal

Turn the dashboard into an **interactive explainer** of the DeepBoot paper for a live class demo. It sits alongside our slide deck, which already covers the results, so the dashboard must not repeat it. It should show, using the real simulator, what happens to a job, how ATS and AFE decide, and what our two improvements change.

Audience: classmates and instructors who have not read the paper. Rule: **show, don't tell**.

## Hard constraints

- Python 3.8, Streamlit 1.38, Plotly 7.1 (see `requirements-dashboard.txt`). Do not add dependencies without asking.
- **Never edit research files** outside `dashboard/` (`simulator.py`, `dp.py`, `infer_scheduler.py`, `applications.py`, `reclaim_priority.py`, `cost_model.py`, …). Drive them through `dashboard/engine/` as now.
- Everything shown must come from the real simulator, the repository's result files, or paper values clearly labelled as such. No invented numbers. Keep the provenance badges (`theme.badge`).
- Keep `pytest dashboard/tests` passing; update `tests/test_pages.py` when pages are renamed or merged.
- Work **one page at a time**. After each page: run the app, tell me what to check, then stop for my feedback.

## Text rules (every page)

- One sentence under the title saying what the page shows.
- At most one short "what's happening now" line beside a visual.
- Everything technical (formulas, code references, line numbers, CLI flags, tables of raw fields) goes into `st.expander`, `st.popover` or a hover tooltip, closed by default.
- No caption longer than one line on the main view. No code line references outside expanders.
- Config flags are shown once, in the sidebar, not repeated in page headers.

## Visual style

Match our presentation deck: dark background `#07090f`, accents cyan `#38bdf8` → violet `#a78bfa`, teal `#2dd4bf` for positive changes, Inter font, rounded glass cards. Put colours in `components/theme.py` only. GPU state colours must stay consistent on every page.

## Target structure: 5 pages

Page 4 (Our Improvements) is ON HOLD. Do not build it, and do not add SIZE_AWARE / cost_profile settings to SimConfig or sim_bridge.

| # | File | Question it answers | Built from |
|---|---|---|---|
| Home | `app.py` | Why does DeepBoot exist? | rewrite current Home |
| 1 | `pages/1_Follow_a_Job.py` | What happens when I submit a request? | merge Interactive Simulation + Cluster Overview + Job Management |
| 2 | `pages/2_How_ATS_Decides.py` | Who gets the GPUs? | ATS tabs of current ATS & AFE page |
| 3 | `pages/3_How_AFE_Saves_Time.py` | What does a resize cost? | AFE + AISS tabs of current ATS & AFE page |
| 4 | `pages/4_Our_Improvements.py` | What did we fix? | new |

Remove `5_Performance_Analytics.py` and `6_Experiment_Comparison.py`; the slides cover results. Keep `data/experiment_loader.py`, because page 4 uses it.

### Home: Overview

- Animated two-cluster picture: training cluster full with a queue, inference cluster half idle.
- Day/night slider: inference GPUs go idle at night.
- "Turn on DeepBoot" toggle: idle inference GPUs are lent to training and the queue shrinks. An illustrative animation is fine here; label it "illustration".
- Four cards (ATS-T, ATS-I, AFE, AISS), one line each, each linking to its page (`st.page_link`).
- Simulation setup moves to the sidebar of page 1. No setup form on Home.

### Page 1: Follow a Job (core page, real simulator)

- Left: submit a training job (model) or inference requests (model, duration, count). Setup options for the scenario go in the sidebar or an `st.dialog`.
- Top: pipeline bar Arrived → Waiting → Scheduler decides → Got GPUs → Running → Rescaling → Finished; the followed job's stage glows.
- Centre: 16 × 4 GPU grid (existing `components/gpu_cluster.py`); the followed job's GPUs are outlined and pulse on change; clicking a GPU shows its owner and why.
- Right: one "what just happened" sentence in plain language, from `job_cards.step_story`.
- Controls: Play, Pause, Next step, Reset, speed; "Follow my job" auto-pauses when something happens to it; a rewind slider over stored snapshots.
- Event log, raw tables and worker details go into closed expanders.

### Page 2: How ATS Decides

- Tab ATS-T: per job, GPUs before vs after a decision (bars plus arrows), one-line reason each.
- Tab ATS-I: 3-step path (empty GPU → sleeping pod → take from training) with the branch actually taken lit; for a reclaim, candidates ranked by SPEEDUP lost, chosen one highlighted.
- A decision timeline slider over real recorded decisions (`ctl.decisions`).
- "Try it yourself": before revealing a reclaim decision, the viewer clicks the job they would take a GPU from, then sees ATS-I's choice and why.

### Page 3: How AFE Saves Time

- Pick a model; two timelines for the same resize, without AFE (long pause) and with AFE (short pause), using the delay tables the simulator actually uses.
- Running total of restart time lost in the current run, AFE off vs on (from events).
- AISS pod lifecycle as an animated state diagram with live counts.
- Note in an expander: `dp.py` still assumes a fixed 10 s restart delay when deciding.

### Page 4: Our Improvements (one tab per limitation: problem → fix → proof)

Our docs: `docs/LIMITATION_1_SIZE_AWARE_RECLAIM.md`, `docs/LIMITATION_2_COST_PROFILES.md`. Saved full runs: `experiment/results/improvements/runs/`.

Tab "Protecting big jobs" (Limitation 1, `--SIZE_AWARE`, `reclaim_priority.py`):
- Problem: chart of the share of training JCT and restarts per model (ImageNet 45%, ~238 restarts each).
- Fix: sliders α, β, γ, λ; a live table of current training jobs with their protection score P (`reclaim_priority.protection_scores`).
- Proof: button "Run original vs improved" on a reduced scenario (~10 s each), both columns side by side (per-model JCT, restarts); plus the saved full-run results, labelled as full `small.csv` runs.
- `SimConfig` / `sim_bridge.apply_globals` need the new globals `SIZE_AWARE`, `SA_ALPHA`, `SA_BETA`, `SA_GAMMA`, `SA_LAMBDA`, and `infer_scheduler.size_aware` etc. set the way `Cluster.__init__` does.

Tab "Realistic restart costs" (Limitation 2, `--cost_profile`, `cost_model.py`):
- Problem: simulator vs paper-measured restart time per model (`tools/validate_costs.py` logic; ImageNet 35 s vs 149.5 s).
- Fix: profile picker (`experiment/cost_profiles/*.json`) and a restart-cost scale slider; apply with `cost_model.apply_profile`, reset with `cost_model.reset()` before every new simulation.
- Proof: chart of AFE's benefit by profile (original −8.4% JCT, paper −14.2%), from the saved runs.
- Label hypothetical profiles "not measured" everywhere.

## Interactivity toolkit (Streamlit 1.38)

`st.fragment(run_every=…)` for playback without full reruns; `st.dialog` for submit/setup forms; `st.popover` for details; `st.plotly_chart(on_select="rerun")` for clickable GPUs and bars; `st.page_link` for navigation; CSS animations in `theme.py` for pulses and transitions; `st.session_state` for "follow my job", the quiz and demo mode.

Add a sidebar **Demo mode** toggle (default on): hides expanders' technical content and enlarges visuals.

## Definition of done for each page

1. The page renders with no exceptions; `pytest dashboard/tests -q` passes.
2. Main view fits a 1080p screen without scrolling past one screen-height for its key visual.
3. No main-view text block longer than two lines.
4. Every number traceable to the simulator, a result file, or a labelled paper value.
