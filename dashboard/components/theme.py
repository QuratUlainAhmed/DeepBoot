"""Single source of colours, CSS, Plotly styling and demo-mode state.

Visual style follows the presentation deck (see dashboard/CLAUDE.md):
dark #07090f background, cyan #38bdf8 -> violet #a78bfa accents, teal
#2dd4bf for positive changes, Inter font, rounded glass cards.

Public API
----------
inject_theme()          page CSS + sidebar Demo-mode toggle (call once per page)
apply()                 backwards-compatible alias of inject_theme()
demo_mode()             True while the sidebar Demo-mode toggle is on
show_technical()        not demo_mode(): gate for technical expanders
visual_scale()          1.3 in demo mode, else 1.0 (multiply chart heights)
glass_card(body, ...)   HTML string for a glass card
badge(kind)             HTML provenance badge (paper / repo / proto / paperonly)
legend_html()           HTML legend of the GPU state colours
TRAINING, INFERENCE, BORROWED, IDLE, PROTECT, SLEEP, RESCALING
                        GPU state colours; COLORS / LABELS map simulator
                        categories onto them for every page.
"""
from __future__ import annotations

import html
from typing import Optional

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# ----------------------------------------------------------------- palette
BG = "#07090f"
SURFACE = "#0c1019"            # sidebar
CYAN = "#38bdf8"
VIOLET = "#a78bfa"
TEAL = "#2dd4bf"               # positive changes
ROSE = "#fb7185"               # negative changes
TEXT = "#e2e8f0"
MUTED = "#94a3b8"
GRID = "rgba(148,163,184,0.14)"
GLASS_BG = "rgba(255,255,255,0.03)"
GLASS_BORDER = "rgba(56,189,248,0.2)"
ACCENT_GRADIENT = f"linear-gradient(90deg, {CYAN}, {VIOLET})"

# --------------------------------------------- GPU state colours (all pages)
TRAINING = "#3b82f6"   # GPU held by a training job
INFERENCE = "#f59e0b"  # GPU serving an inference request (pod RUNNING)
BORROWED = TEAL        # inference-side GPU lent to training (DeepBoot's core idea)
IDLE = "#1e2533"       # free GPU
PROTECT = VIOLET       # warm inference pod in its protect window (AISS)
SLEEP = "#5b6b82"      # warm inference pod, reclaimable (AISS)
RESCALING = "#93c5fd"  # training GPU paying a modelled rescale delay

# Simulator categories used by gpu_cluster.py / charts.py / pages.
# The simulator has no "borrowed" category of its own (GPUs have no
# inference/training identity in simulator.py); BORROWED is reserved for
# visuals that explicitly show lending, e.g. the Home illustration.
COLORS = {
    "idle": IDLE,
    "training": TRAINING,
    "training_rescaling": RESCALING,
    "inference_running": INFERENCE,
    "inference_protect": PROTECT,
    "inference_sleep": SLEEP,
    "borrowed": BORROWED,
    "paper": MUTED,
    "repo": CYAN,
    "prototype": TEAL,
    "grid": GRID,
    "text": TEXT,
    "muted": MUTED,
}
LABELS = {
    "idle": "Idle",
    "training": "Training",
    "training_rescaling": "Training (rescale delay)",
    "inference_running": "Inference RUNNING",
    "inference_protect": "Inference PROTECT (warm, reserved)",
    "inference_sleep": "Inference SLEEP (warm, reclaimable)",
}
SERIES = [CYAN, VIOLET, TEAL, INFERENCE, TRAINING, "#f472b6", ROSE, "#facc15", MUTED]

# ----------------------------------------------------------- Plotly template
_tpl = go.layout.Template(pio.templates["plotly_dark"])
_tpl.layout.paper_bgcolor = "rgba(0,0,0,0)"
_tpl.layout.plot_bgcolor = "rgba(255,255,255,0.02)"
_tpl.layout.font = dict(family="Inter, Segoe UI, sans-serif", color=TEXT, size=12)
_tpl.layout.colorway = SERIES
_tpl.layout.xaxis = dict(gridcolor=GRID, zerolinecolor=GRID)
_tpl.layout.yaxis = dict(gridcolor=GRID, zerolinecolor=GRID)
_tpl.layout.margin = dict(l=10, r=10, t=40, b=10)
_tpl.layout.hoverlabel = dict(bgcolor="#111827", bordercolor=CYAN, font=dict(family="Inter, sans-serif"))
pio.templates["deepboot"] = _tpl
pio.templates.default = "deepboot"

# -------------------------------------------------------------------- CSS
# Plain string with __TOKEN__ placeholders (avoids escaping every CSS brace).
_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

/* ---- base ---- */
html, body, .stApp, [data-testid="stAppViewContainer"] {background:__BG__; color:__TEXT__;}
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button,
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {font-family:'Inter', 'Segoe UI', system-ui, sans-serif;}
.block-container {padding-top:1.6rem; max-width:1500px;}
h1, h2, h3 {letter-spacing:-0.015em;}
h1 {background:__ACCENT__; -webkit-background-clip:text; background-clip:text; color:transparent !important;}
[data-testid="stSidebar"] {background:__SURFACE__; border-right:1px solid __GLASS_BORDER__;}
a {color:__CYAN__;}

/* ---- hide Streamlit chrome (keep the header so the sidebar toggle works) ---- */
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stStatusWidget"],
[data-testid="stToolbar"] {visibility:hidden; height:0;}
header[data-testid="stHeader"] {background:transparent;}

/* ---- primary buttons: cyan -> violet instead of Streamlit red ---- */
[data-testid="baseButton-primary"], [data-testid="baseButton-primaryFormSubmit"],
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"],
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {
  background:__ACCENT__ !important; border:0 !important; color:#06121f !important; font-weight:600;
  border-radius:10px; box-shadow:0 4px 18px rgba(56,189,248,0.18); transition:filter .2s, transform .1s;}
[data-testid="baseButton-primary"]:hover, [data-testid="baseButton-primaryFormSubmit"]:hover,
.stButton > button[kind="primary"]:hover {filter:brightness(1.12);}
[data-testid="baseButton-primary"]:active, .stButton > button[kind="primary"]:active {transform:translateY(1px);}
[data-testid="baseButton-secondary"], .stButton > button[kind="secondary"] {
  background:__GLASS_BG__; border:1px solid __GLASS_BORDER__; border-radius:10px; color:__TEXT__;}
[data-testid="baseButton-secondary"]:hover, .stButton > button[kind="secondary"]:hover {
  border-color:__CYAN__; color:__CYAN__;}

/* ---- glass surfaces ---- */
.db-card, [data-testid="stMetric"], [data-testid="stExpander"] details, div[data-testid="stForm"] {
  background:__GLASS_BG__; border:1px solid __GLASS_BORDER__; border-radius:14px;
  backdrop-filter:blur(8px); -webkit-backdrop-filter:blur(8px);}
.db-card {padding:14px 16px; margin-bottom:10px;}
.db-card .db-card-title {font-size:.78rem; font-weight:700; letter-spacing:.06em; text-transform:uppercase;
  color:var(--acc, __CYAN__); margin-bottom:4px;}
.db-card .db-card-body {color:__TEXT__; font-size:.92rem;}
[data-testid="stMetric"] {padding:10px 14px;}
div[data-testid="stMetricValue"] {font-size:1.5rem;}
.stTabs [data-baseweb="tab-highlight"] {background:__ACCENT__;}
.stTabs [aria-selected="true"] {color:__CYAN__ !important;}

/* ---- provenance badges ---- */
.db-badge {display:inline-block; padding:2px 9px; border-radius:999px; font-size:0.74rem;
  font-weight:600; margin-right:6px; border:1px solid rgba(148,163,184,.3);}
.db-paper {background:rgba(148,163,184,.12); color:#cbd5e1;}
.db-repo {background:rgba(56,189,248,.12); color:#7dd3fc; border-color:rgba(56,189,248,.35);}
.db-proto {background:rgba(45,212,191,.12); color:#5eead4; border-color:rgba(45,212,191,.35);}
.db-paperonly {background:rgba(244,114,182,.12); color:#f9a8d4; border-color:rgba(244,114,182,.35);}
.db-illus {background:rgba(167,139,250,.12); color:#c4b5fd; border-color:rgba(167,139,250,.35);}

.db-legend span {display:inline-flex; align-items:center; margin-right:14px; font-size:0.82rem; color:#cbd5e1;}
.db-legend i {width:12px; height:12px; border-radius:3px; margin-right:6px; display:inline-block;}
.db-mono {font-family:ui-monospace, SFMono-Regular, Menlo, monospace; font-size:0.8rem; color:#cbd5e1;}

/* ---- status header ---- */
.db-status {display:flex; flex-wrap:wrap; gap:10px 18px; align-items:center; margin:-4px 0 6px 0; color:__MUTED__; font-size:.88rem;}
.db-status b {color:__TEXT__; font-weight:600;}
.db-pill {padding:3px 10px; border-radius:999px; font-weight:700; font-size:.78rem; letter-spacing:.04em; text-transform:uppercase;}
.db-pill.ready {background:rgba(148,163,184,.16); color:#cbd5e1;}
.db-pill.running {background:rgba(45,212,191,.14); color:#5eead4; box-shadow:0 0 0 1px rgba(45,212,191,.35) inset;}
.db-pill.paused {background:rgba(250,204,21,.12); color:#fde68a;}
.db-pill.completed {background:rgba(56,189,248,.14); color:#7dd3fc;}
.db-pill.error {background:rgba(244,63,94,.16); color:#fda4af;}
.db-pill.running::before {content:"●  "; animation:db-blink 1.2s infinite;}
@keyframes db-blink {50% {opacity:.25;}}

/* ---- GPU cluster grid ---- */
.db-cluster {display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:10px; margin:4px 0 6px 0;}
@media (max-width:900px) {.db-cluster {grid-template-columns:repeat(2,minmax(0,1fr));}}
.worker {border:1px solid rgba(56,189,248,.12); border-radius:12px; padding:7px 8px 8px; background:__GLASS_BG__; transition:border-color .4s;}
.worker.busy {border-color:__GLASS_BORDER__;}
.w-head {display:flex; justify-content:space-between; font-size:.74rem; color:__MUTED__; margin-bottom:5px;}
.w-head b {color:#cbd5e1; font-family:ui-monospace,Menlo,monospace; letter-spacing:.03em;}
.w-slots {display:grid; gap:5px; grid-template-columns:repeat(4,1fr);}
.w-slots.g2 {grid-template-columns:repeat(2,1fr);} .w-slots.g8 {grid-template-columns:repeat(4,1fr);}
.gpu {height:var(--gpu-h, 38px); border-radius:7px; display:flex; align-items:center; justify-content:center; overflow:hidden;
  font-size:.66rem; font-family:ui-monospace,Menlo,monospace; color:#0b1220; font-weight:600;
  transition:background-color .6s ease, box-shadow .6s ease, height .3s; cursor:default; position:relative;}
.gpu span {white-space:nowrap; overflow:hidden; text-overflow:ellipsis; padding:0 3px;}
.gpu.idle {background:__IDLE__; box-shadow:inset 0 0 0 1px rgba(148,163,184,.14);}
.gpu.trn {background:__TRAINING__;}
.gpu.rsc {background:repeating-linear-gradient(135deg,__RESCALING__ 0 6px,#60a5fa 6px 12px);}
.gpu.inf {background:__INFERENCE__;}
.gpu.bor {background:__BORROWED__;}
.gpu.pro {background:__PROTECT__; color:#1e1b4b;}
.gpu.slp {background:repeating-linear-gradient(135deg,__SLEEP__ 0 5px,#4b5a70 5px 10px); color:__TEXT__;}
.gpu.focus {box-shadow:0 0 0 2px #f8fafc, 0 0 14px rgba(56,189,248,.55); animation:db-pulse 1.6s ease-in-out infinite;}
.gpu.chg-in {animation:db-in .9s ease-out 1;}
.gpu.chg-state {animation:db-state 1.1s ease-out 1;}
@keyframes db-pulse {0%,100% {box-shadow:0 0 0 2px #f8fafc, 0 0 8px rgba(56,189,248,.35);}
  50% {box-shadow:0 0 0 2px #f8fafc, 0 0 20px rgba(167,139,250,.75);}}
@keyframes db-in {0% {transform:scale(.55); opacity:.2; filter:brightness(1.8);} 60% {transform:scale(1.06);} 100% {transform:scale(1); opacity:1; filter:none;}}
@keyframes db-state {0%,40% {filter:brightness(1.7) saturate(1.3);} 100% {filter:none;}}
.w-lost {margin-top:5px; font-size:.66rem; color:#fda4af; font-family:ui-monospace,Menlo,monospace; animation:db-fade 2.5s ease-out 1 forwards;}
@keyframes db-fade {0% {opacity:1;} 100% {opacity:.55;}}

/* ---- story cards ---- */
.db-story {border:1px solid __GLASS_BORDER__; border-left:4px solid var(--acc,__CYAN__); border-radius:14px; padding:12px 16px;
  background:__GLASS_BG__; margin-bottom:10px;}
.db-story.main {padding:16px 18px; background:linear-gradient(90deg, rgba(56,189,248,.07), rgba(167,139,250,.04));}
.db-story .tag {font-size:.7rem; font-weight:700; letter-spacing:.06em; text-transform:uppercase; color:var(--acc,__CYAN__);}
.db-story .ttl {font-size:1.02rem; font-weight:600; color:#f1f5f9; margin:2px 0 6px;}
.db-story.main .ttl {font-size:1.2rem;}
.db-story .kv {display:grid; grid-template-columns:max-content 1fr; gap:3px 14px; font-size:.84rem; color:#cbd5e1;}
.db-story .kv i {font-style:normal; color:__MUTED__;}
.db-story .note {font-size:.76rem; color:__MUTED__; margin-top:7px;}
.db-story code, .db-delta code {background:rgba(51,65,85,.6); color:__TEXT__; padding:0 4px; border-radius:4px; font-size:.78rem;}
.acc-blue {--acc:__TRAINING__;} .acc-lblue {--acc:__RESCALING__;} .acc-amber {--acc:__INFERENCE__;} .acc-purple {--acc:__PROTECT__;}
.acc-cyan {--acc:__CYAN__;} .acc-green {--acc:__TEAL__;} .acc-teal {--acc:__TEAL__;} .acc-violet {--acc:__VIOLET__;} .acc-grey {--acc:__MUTED__;}
.db-delta {display:flex; flex-wrap:wrap; gap:6px 16px; font-size:.8rem; color:__MUTED__; margin:2px 0 10px;}
.db-delta b {color:__TEXT__;} .db-delta .it {white-space:nowrap;} .db-delta .up {color:__TEAL__;} .db-delta .dn {color:#fda4af;}
</style>
"""

# Extra CSS while Demo mode is on: hide technical expanders, enlarge visuals.
# Expanders are where dashboard/CLAUDE.md puts all technical content, so in demo
# mode they are hidden. Pages that need an expander visible in demo mode should
# gate it with show_technical() instead of relying on this CSS.
_DEMO_CSS = """
<style>
[data-testid="stExpander"] {display:none !important;}
.stApp {font-size:1.06rem;}
.gpu {--gpu-h:54px; font-size:.78rem;}
.w-head {font-size:.86rem;}
.db-story .ttl {font-size:1.18rem;} .db-story.main .ttl {font-size:1.42rem;}
.db-story .kv {font-size:.96rem;}
div[data-testid="stMetricValue"] {font-size:2rem;}
.db-legend span {font-size:.95rem;}
.db-legend i {width:15px; height:15px;}
</style>
"""

_TOKENS = {
    "__BG__": BG, "__SURFACE__": SURFACE, "__TEXT__": TEXT, "__MUTED__": MUTED,
    "__CYAN__": CYAN, "__VIOLET__": VIOLET, "__TEAL__": TEAL, "__ACCENT__": ACCENT_GRADIENT,
    "__GLASS_BG__": GLASS_BG, "__GLASS_BORDER__": GLASS_BORDER,
    "__TRAINING__": TRAINING, "__INFERENCE__": INFERENCE, "__BORROWED__": BORROWED,
    "__IDLE__": IDLE, "__PROTECT__": PROTECT, "__SLEEP__": SLEEP, "__RESCALING__": RESCALING,
}


def _render(css: str) -> str:
    for token, value in _TOKENS.items():
        css = css.replace(token, value)
    return css


CSS = _render(_CSS)
DEMO_CSS = _render(_DEMO_CSS)

# --------------------------------------------------------------- demo mode
_DEMO_KEY = "demo_mode"            # persistent value (survives page switches)
_DEMO_WIDGET = "_demo_mode_toggle"  # widget key (Streamlit drops it off-page)


def demo_mode() -> bool:
    """True while Demo mode is on (default True)."""
    return bool(st.session_state.get(_DEMO_KEY, True))


def show_technical() -> bool:
    """Gate for technical content: `if theme.show_technical(): with st.expander(...)`."""
    return not demo_mode()


def visual_scale() -> float:
    """Multiplier for chart / grid heights: larger visuals in demo mode."""
    return 1.3 if demo_mode() else 1.0


def _sync_demo() -> None:
    st.session_state[_DEMO_KEY] = st.session_state[_DEMO_WIDGET]


def demo_mode_toggle() -> bool:
    """Render the sidebar Demo-mode toggle and return its value."""
    st.session_state.setdefault(_DEMO_KEY, True)
    st.sidebar.toggle(
        "Demo mode", value=st.session_state[_DEMO_KEY], key=_DEMO_WIDGET, on_change=_sync_demo,
        help="On: hides technical details and enlarges visuals for presenting. Off: shows expanders with formulas, code references and raw tables.",
    )
    return demo_mode()


# ------------------------------------------------------------------ entry
def inject_theme() -> None:
    """Apply the dashboard theme and render the sidebar Demo-mode toggle."""
    st.markdown(CSS, unsafe_allow_html=True)
    if demo_mode_toggle():
        st.markdown(DEMO_CSS, unsafe_allow_html=True)


def apply() -> None:
    """Backwards-compatible alias (components/common.py calls theme.apply())."""
    inject_theme()


# ---------------------------------------------------------------- helpers
_BADGES = {
    "paper": "Paper (approx.)",
    "repo": "Repository experiment",
    "proto": "Prototype run",
    "paperonly": "Paper-described, not implemented",
    "illus": "Illustration",
}


def badge(kind: str) -> str:
    """HTML provenance badge. kind: paper | repo | proto | paperonly | illus."""
    return f'<span class="db-badge db-{kind}">{_BADGES[kind]}</span>'


def glass_card(body_html: str, title: Optional[str] = None, accent: Optional[str] = None) -> str:
    """HTML string for a rounded glass card. `body_html` is inserted as-is
    (caller is responsible for escaping user text); `title` is escaped.
    `accent` is a CSS colour for the title, e.g. theme.TEAL."""
    style = f' style="--acc:{accent}"' if accent else ""
    head = f'<div class="db-card-title">{html.escape(title)}</div>' if title else ""
    return f'<div class="db-card"{style}>{head}<div class="db-card-body">{body_html}</div></div>'


def legend_html() -> str:
    items = "".join(f'<span><i style="background:{COLORS[k]}"></i>{v}</span>' for k, v in LABELS.items())
    return f'<div class="db-legend">{items}</div>'
