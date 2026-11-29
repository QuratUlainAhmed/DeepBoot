"""DeepBoot dashboard: Home / Overview ("Why does DeepBoot exist?").

An ILLUSTRATION of the paper's motivation, not simulator output: a training
cluster that is full with a waiting queue next to an inference cluster whose
load follows the time of day. "Turn on DeepBoot" lends idle inference GPUs to
queued training jobs. Real simulator runs live on the other pages.

Run from the repository root:
    bash dashboard/run.sh
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st  # noqa: E402

from dashboard.components import common, theme  # noqa: E402

common.page("Home", "🛰️")  # page config, theme, sidebar (incl. Demo mode toggle)

# ------------------------------------------------------------- illustration
# Illustrative numbers only (labelled "Illustration" on the panel). They show
# the shape of the paper's motivation: inference load is diurnal, training
# demand is not. They are not measurements and not simulator output.
GPUS_PER_CLUSTER = 32
GPUS_PER_JOB = 4
RUNNING_JOBS = [f"J{i}" for i in range(1, GPUS_PER_CLUSTER // GPUS_PER_JOB + 1)]   # J1..J8 fill training
QUEUED_JOBS = [f"J{i}" for i in range(9, 17)]                                       # J9..J16 wait
HOURS = ["06:00", "09:00", "12:00", "15:00", "18:00", "21:00", "00:00", "03:00"]
INFERENCE_BUSY = {"06:00": 16, "09:00": 27, "12:00": 30, "15:00": 28,
                  "18:00": 24, "21:00": 15, "00:00": 7, "03:00": 4}
NIGHT = {"21:00", "00:00", "03:00", "06:00"}

_CSS = """
<style>
.home-sub {color:__MUTED__; font-size:1.02rem; margin:-10px 0 10px;}
.ill {background:__GLASS_BG__; border:1px solid __GLASS_BORDER__; border-radius:16px; padding:12px 16px 10px;}
.ill-top {display:flex; justify-content:space-between; align-items:center; margin-bottom:8px; gap:10px; flex-wrap:wrap;}
.ill-now {color:__TEXT__; font-size:.92rem;}
.ill-now b {color:__TEAL__;}
.ill-row {display:flex; align-items:stretch; gap:14px; flex-wrap:wrap;}
.ill-queue {width:92px; display:flex; flex-direction:column; gap:4px;}
.ill-cap {font-size:.7rem; font-weight:700; letter-spacing:.07em; text-transform:uppercase; color:__MUTED__; margin-bottom:4px;}
.ill-chip {font:600 .7rem ui-monospace,Menlo,monospace; padding:3px 7px; border-radius:7px; color:__TEXT__;
  background:rgba(59,130,246,.14); border:1px dashed __TRAINING__; animation:ill-wait 2.2s ease-in-out infinite;}
.ill-chip.gone {background:rgba(45,212,191,.10); border:1px solid __BORROWED__; color:__BORROWED__;
  animation:ill-slide .8s ease-out 1 both;}
.ill-cluster {flex:1 1 250px; max-width:400px;}
.ill-grid {display:grid; grid-template-columns:repeat(8,1fr); gap:4px;}
.ill-gpu {aspect-ratio:1/1; max-height:34px; border-radius:6px; display:flex; align-items:center; justify-content:center;
  font:600 .6rem ui-monospace,Menlo,monospace; color:#0b1220; transition:background-color .5s;}
.ill-gpu.trn {background:__TRAINING__;}
.ill-gpu.inf {background:__INFERENCE__;}
.ill-gpu.idle {background:__IDLE__; box-shadow:inset 0 0 0 1px rgba(148,163,184,.16);}
.ill-gpu.bor {background:__BORROWED__; animation:ill-pop .7s ease-out 1 both;}
.ill-mid {display:flex; flex-direction:column; justify-content:center; align-items:center; min-width:60px;
  color:__BORROWED__; font-size:.72rem; font-weight:600; text-align:center;}
.ill-mid .arr {font-size:1.5rem; line-height:1; animation:ill-flow 1.4s ease-in-out infinite;}
.ill-mid.off {color:rgba(148,163,184,.35);} .ill-mid.off .arr {animation:none;}
.ill-legend {display:flex; gap:14px; flex-wrap:wrap; margin-top:8px; font-size:.76rem; color:__MUTED__;}
.ill-legend i {display:inline-block; width:10px; height:10px; border-radius:3px; margin-right:5px; vertical-align:-1px;}
@keyframes ill-wait {50% {opacity:.55;}}
@keyframes ill-slide {0% {transform:translateX(0); opacity:1;} 100% {transform:translateX(10px); opacity:.45;}}
@keyframes ill-pop {0% {transform:scale(.5); filter:brightness(1.8);} 70% {transform:scale(1.08);} 100% {transform:scale(1); filter:none;}}
@keyframes ill-flow {0%,100% {transform:translateX(4px);} 50% {transform:translateX(-4px);}}
[data-testid="column"] .db-card, [data-testid="stColumn"] .db-card {min-height:96px;}
</style>
"""
_TOKENS = {
    "__MUTED__": theme.MUTED, "__TEXT__": theme.TEXT, "__TEAL__": theme.TEAL,
    "__GLASS_BG__": theme.GLASS_BG, "__GLASS_BORDER__": theme.GLASS_BORDER,
    "__TRAINING__": theme.TRAINING, "__INFERENCE__": theme.INFERENCE,
    "__BORROWED__": theme.BORROWED, "__IDLE__": theme.IDLE,
}
for _k, _v in _TOKENS.items():
    _CSS = _CSS.replace(_k, _v)
st.markdown(_CSS, unsafe_allow_html=True)

# ------------------------------------------------------------------- header
st.title("DeepBoot")
st.markdown('<div class="home-sub">Inference GPUs sit idle at night while training jobs wait in a queue: '
            "DeepBoot lends the idle ones to training.</div>", unsafe_allow_html=True)

c_time, c_toggle = st.columns([3, 1], vertical_alignment="bottom")
hour = c_time.select_slider(
    "Time of day", options=HOURS, value="12:00",
    format_func=lambda h: f"{'🌙' if h in NIGHT else '☀️'} {h}", key="home_hour")
deepboot_on = c_toggle.toggle("Turn on DeepBoot", value=False, key="home_deepboot")

# ------------------------------------------------------------- derive state
busy = INFERENCE_BUSY[hour]
idle = GPUS_PER_CLUSTER - busy
started = min(len(QUEUED_JOBS), idle // GPUS_PER_JOB) if deepboot_on else 0
borrowed = started * GPUS_PER_JOB
still_idle = idle - borrowed
waiting = len(QUEUED_JOBS) - started

if deepboot_on and started:
    now = (f"{idle} of {GPUS_PER_CLUSTER} inference GPUs are idle → <b>{started} queued job"
           f"{'s' if started != 1 else ''} start on borrowed GPUs</b>; {waiting} still waiting.")
elif deepboot_on:
    now = f"Inference is busy ({busy}/{GPUS_PER_CLUSTER} GPUs): nothing to lend, all {waiting} jobs keep waiting."
else:
    now = f"{idle} inference GPUs sit idle while {waiting} training jobs wait for a free GPU."


def _cells(kind_labels):
    return "".join(f'<div class="ill-gpu {k}">{lbl}</div>' for k, lbl in kind_labels)


training_cells = [("trn", RUNNING_JOBS[i // GPUS_PER_JOB] if i % GPUS_PER_JOB == 0 else "")
                  for i in range(GPUS_PER_CLUSTER)]
inference_cells = ([("inf", "") for _ in range(busy)]
                   + [("bor", QUEUED_JOBS[i // GPUS_PER_JOB] if i % GPUS_PER_JOB == 0 else "") for i in range(borrowed)]
                   + [("idle", "") for _ in range(still_idle)])
queue_chips = "".join(
    f'<div class="ill-chip{" gone" if i < started else ""}">{j}{" →" if i < started else ""}</div>'
    for i, j in enumerate(QUEUED_JOBS))
mid_cls = "ill-mid" if borrowed else "ill-mid off"
mid_txt = f"{borrowed} GPUs<br>lent" if borrowed else "no<br>lending"


def _legend(items):
    return "".join(f'<span><i style="background:{c}"></i>{t}</span>' for c, t in items)


panel = (
    '<div class="ill">'
    f'<div class="ill-top"><div class="ill-now">{now}</div><div>{theme.badge("illus")}</div></div>'
    '<div class="ill-row">'
    f'<div class="ill-queue"><div class="ill-cap">Waiting</div>{queue_chips}</div>'
    f'<div class="ill-cluster"><div class="ill-cap">Training cluster · {GPUS_PER_CLUSTER} GPUs · full</div>'
    f'<div class="ill-grid">{_cells(training_cells)}</div></div>'
    f'<div class="{mid_cls}"><div class="arr">⟵</div>{mid_txt}</div>'
    f'<div class="ill-cluster"><div class="ill-cap">Inference cluster · {GPUS_PER_CLUSTER} GPUs · '
    f'{busy} serving</div><div class="ill-grid">{_cells(inference_cells)}</div></div>'
    '</div>'
    '<div class="ill-legend">'
    + _legend([(theme.TRAINING, "Training"), (theme.INFERENCE, "Inference serving"),
               (theme.BORROWED, "Borrowed by training"), (theme.IDLE, "Idle")])
    + '</div></div>'
)
st.markdown(panel, unsafe_allow_html=True)

# -------------------------------------------------------------------- cards
PAGES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pages")


def _page(*candidates):
    """First page file that exists (the redesigned pages are built one at a time)."""
    for c in candidates:
        if os.path.exists(os.path.join(PAGES_DIR, c)):
            return f"pages/{c}"
    return None


ATS_PAGE = _page("2_How_ATS_Decides.py", "4_ATS_AFE_Visualization.py")
AFE_PAGE = _page("3_How_AFE_Saves_Time.py", "4_ATS_AFE_Visualization.py")
CARDS = [
    ("ATS-T", "Decides how many GPUs each training job gets, weighing speed-up against restart cost.",
     theme.TRAINING, ATS_PAGE, "How ATS decides"),
    ("ATS-I", "Places each inference request: a free GPU first, then a sleeping pod, then one taken back from training.",
     theme.INFERENCE, ATS_PAGE, "How ATS decides"),
    ("AFE", "Shortens the pause when a training job grows or shrinks, so lending GPUs stays cheap.",
     theme.BORROWED, AFE_PAGE, "How AFE saves time"),
    ("AISS", "Keeps finished inference pods warm so repeat requests skip the cold start.",
     theme.PROTECT, AFE_PAGE, "How AFE saves time"),
]

cols = st.columns(4)
for col, (name, line, accent, target, link_label) in zip(cols, CARDS):
    with col:
        st.markdown(theme.glass_card(line, title=name, accent=accent), unsafe_allow_html=True)
        if target:
            st.page_link(target, label=f"{link_label} →")
