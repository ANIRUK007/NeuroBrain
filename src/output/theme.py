"""
src/output/theme.py
══════════════════════════════════════════════════════════════
Visual system for the Neuro Idea Grader console.

Design direction — "acquisition console"
────────────────────────────────────────
The app is an instrument, so it is styled like one. The ground is the
deep blue-slate of a scanner room rather than pure black, panel labels
are set in condensed uppercase like equipment silkscreen, and every
number is monospaced so columns of readings align.

Region intensity uses the *hot* colormap that neuroimaging software has
used for activation overlays for decades (dark maroon → crimson →
orange → amber). Regions are told apart by position and label, the way
they are on a real activation map, not by six arbitrary hues.

Basal Ganglia is the one exception: it is an inverted axis (a low score
is the good outcome), so it is drawn on a cool ramp to signal that it
does not belong to the same "more is better" scale.

Type: IBM Plex, commissioned for engineering and scientific contexts.
  Plex Sans Condensed — panel labels, silkscreen caps
  Plex Sans          — reading copy
  Plex Mono          — every measured value
"""

from __future__ import annotations

# ── Palette ─────────────────────────────────────────────────────────

VOID    = "#0B1016"   # scanner-room ground
PANEL   = "#121A24"   # instrument panel
PANEL_2 = "#0F1620"   # recessed panel
RULE    = "#1E2A38"   # hairline
RULE_HI = "#2B3B4E"   # emphasised hairline
INK     = "#DDE6F0"   # primary text
INK_DIM = "#8FA3B8"   # secondary text
INK_MUT = "#5C6F84"   # labels, units

# fMRI hot colormap — activation intensity
HOT_STOPS = [
    (0.00, (42,  10,  24)),
    (0.25, (122, 18,  48)),
    (0.50, (217, 58,  43)),
    (0.75, (242, 113, 39)),
    (1.00, (255, 194, 75)),
]

# Cool ramp — the inverted (suppression) axis
COOL_STOPS = [
    (0.00, (11,  42,  51)),
    (0.50, (27,  127, 148)),
    (1.00, (59,  201, 219)),
]

AMBER = "#FFC24B"
CYAN  = "#3BC9DB"
CRIM  = "#D93A2B"

# Status lamps for the pipeline signal chain
LAMP = {
    "active"  : "#4ADE80",
    "fallback": "#FFC24B",
    "skipped" : "#3E4C5C",
    "failed"  : "#F2564B",
}


def ramp(stops, t: float) -> tuple[int, int, int]:
    """Sample a colour ramp at t ∈ [0,1]."""
    t = max(0.0, min(1.0, float(t)))
    for i in range(len(stops) - 1):
        a, ca = stops[i]
        b, cb = stops[i + 1]
        if a <= t <= b:
            f = 0.0 if b == a else (t - a) / (b - a)
            return tuple(round(ca[j] + (cb[j] - ca[j]) * f) for j in range(3))
    return stops[-1][1]


def hot(score: float) -> str:
    r, g, b = ramp(HOT_STOPS, score / 100.0)
    return f"#{r:02x}{g:02x}{b:02x}"


def cool(score: float) -> str:
    r, g, b = ramp(COOL_STOPS, score / 100.0)
    return f"#{r:02x}{g:02x}{b:02x}"


def region_color(region: str, score: float) -> str:
    """Hot ramp for the five 'more is better' regions, cool for basal."""
    return cool(score) if region == "basal" else hot(score)


# Below this point the ramp is darker than the panel it sits on, so text
# painted with the true value becomes unreadable. Fills keep the honest
# colour; glyphs get the floored one.
TEXT_FLOOR = 42


def region_text_color(region: str, score: float) -> str:
    """Region colour clamped to stay legible on the dark ground."""
    return region_color(region, max(float(score), TEXT_FLOOR))


def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha:.3f})"


# ── Global stylesheet ───────────────────────────────────────────────

FONT_IMPORT = (
    "@import url('https://fonts.googleapis.com/css2?"
    "family=IBM+Plex+Mono:wght@400;500;600&"
    "family=IBM+Plex+Sans:wght@400;500;600&"
    "family=IBM+Plex+Sans+Condensed:wght@600;700&display=swap');"
)

SANS  = "'IBM Plex Sans', system-ui, -apple-system, sans-serif"
COND  = "'IBM Plex Sans Condensed', 'IBM Plex Sans', system-ui, sans-serif"
MONO  = "'IBM Plex Mono', ui-monospace, 'SF Mono', Menlo, monospace"


def stylesheet() -> str:
    return f"""
<style>
{FONT_IMPORT}

:root {{
  --void: {VOID};  --panel: {PANEL};  --panel-2: {PANEL_2};
  --rule: {RULE};  --rule-hi: {RULE_HI};
  --ink: {INK};    --ink-dim: {INK_DIM};  --ink-mut: {INK_MUT};
  --amber: {AMBER}; --cyan: {CYAN}; --crim: {CRIM};
  --sans: {SANS}; --cond: {COND}; --mono: {MONO};
}}

/* ── Ground ─────────────────────────────────────────────── */
.stApp {{
  background:
    radial-gradient(1100px 620px at 22% -8%, #16212E 0%, transparent 62%),
    var(--void);
  color: var(--ink);
  font-family: var(--sans);
}}
.block-container {{ padding: 1.6rem 2.2rem 5rem; max-width: 1500px; }}
#MainMenu, footer, header [data-testid="stDecoration"] {{ visibility: hidden; }}

/* ── Silkscreen panel labels ────────────────────────────── */
.eyebrow {{
  font-family: var(--cond);
  font-size: .68rem; font-weight: 700;
  letter-spacing: .22em; text-transform: uppercase;
  color: var(--ink-mut);
  display: flex; align-items: center; gap: .7rem;
  margin: 0 0 .75rem;
}}
.eyebrow::after {{
  content: ""; flex: 1; height: 1px;
  background: linear-gradient(90deg, var(--rule-hi), transparent);
}}

.panel {{
  background: var(--panel);
  border: 1px solid var(--rule);
  border-radius: 4px;
  padding: 1.1rem 1.2rem;
}}
.panel-recessed {{
  background: var(--panel-2);
  border: 1px solid var(--rule);
  border-radius: 3px;
}}

/* Every measured value is monospaced so columns align. */
.num {{ font-family: var(--mono); font-variant-numeric: tabular-nums; }}

/* ── Masthead ───────────────────────────────────────────── */
.masthead {{
  display: flex; align-items: baseline; justify-content: space-between;
  gap: 1.5rem; flex-wrap: wrap;
  border-bottom: 1px solid var(--rule-hi);
  padding-bottom: .85rem; margin-bottom: 1.4rem;
}}
.masthead h1 {{
  font-family: var(--cond); font-weight: 700;
  font-size: 2.15rem; letter-spacing: .06em; text-transform: uppercase;
  margin: 0; color: var(--ink); line-height: 1;
}}
.masthead .sub {{
  font-family: var(--mono); font-size: .72rem;
  color: var(--ink-mut); letter-spacing: .04em; margin-top: .4rem;
}}
.masthead .rule-tick {{ color: var(--amber); }}

/* ── Status strip ───────────────────────────────────────── */
.strip {{
  display: flex; gap: 0; flex-wrap: wrap;
  border: 1px solid var(--rule); border-radius: 4px;
  background: var(--panel); overflow: hidden; margin-bottom: 1.5rem;
}}
.strip-cell {{
  padding: .6rem 1.15rem; border-right: 1px solid var(--rule);
  min-width: 118px;
}}
.strip-cell:last-child {{ border-right: none; }}
.strip-k {{
  font-family: var(--cond); font-size: .6rem; font-weight: 600;
  letter-spacing: .18em; text-transform: uppercase; color: var(--ink-mut);
}}
.strip-v {{
  font-family: var(--mono); font-size: 1.02rem; font-weight: 500;
  color: var(--ink); margin-top: .15rem; font-variant-numeric: tabular-nums;
}}

/* ── Region readout rows ────────────────────────────────── */
.readout {{ border-top: 1px solid var(--rule); }}
.rrow {{
  display: grid;
  /* min-width:0 on the flexible track stops the value column from being
     squeezed until "/100" wraps onto its own line. */
  grid-template-columns: 44px minmax(0, 1fr) minmax(56px, 104px) 76px;
  align-items: center; gap: .7rem;
  padding: .6rem .2rem;
  border-bottom: 1px solid var(--rule);
}}
.rcode {{
  font-family: var(--mono); font-size: .78rem; font-weight: 600;
  letter-spacing: .04em;
}}
.rname {{ font-size: .84rem; color: var(--ink); min-width: 0; }}
.rname small {{
  display: block; color: var(--ink-mut); font-size: .68rem;
  font-family: var(--mono); letter-spacing: .02em; margin-top: .1rem;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}}
.rbar {{
  height: 9px; background: #0A1119;
  border: 1px solid var(--rule); border-radius: 1px;
  position: relative; overflow: hidden;
}}
.rbar i {{
  position: absolute; inset: 0 auto 0 0; display: block;
  border-radius: 0;
}}
/* Tick marks at 25 / 50 / 75 — reading a gauge, not a progress bar. */
.rbar u {{
  position: absolute; top: 0; bottom: 0; width: 1px;
  background: rgba(255,255,255,.14);
}}
.rval {{
  font-family: var(--mono); font-size: .98rem; font-weight: 500;
  text-align: right; font-variant-numeric: tabular-nums;
  white-space: nowrap;
}}
.rval s {{
  font-size: .62rem; color: var(--ink-mut); text-decoration: none;
  white-space: nowrap;
}}

.flag {{
  font-family: var(--cond); font-size: .58rem; font-weight: 700;
  letter-spacing: .14em; text-transform: uppercase;
  padding: .1rem .38rem; border-radius: 2px; margin-left: .45rem;
  vertical-align: .12em;
}}
.flag-weak {{ background: rgba(242,86,75,.16);  color: #F2564B; border: 1px solid rgba(242,86,75,.4); }}
.flag-str  {{ background: rgba(255,194,75,.14); color: var(--amber); border: 1px solid rgba(255,194,75,.4); }}
.flag-inv  {{ background: rgba(59,201,219,.12); color: var(--cyan);  border: 1px solid rgba(59,201,219,.35); }}

/* ── Grade block ────────────────────────────────────────── */
.grade {{
  display: flex; align-items: flex-end; gap: 1.1rem;
  padding: .9rem 0 0; margin-top: .3rem;
  border-top: 1px solid var(--rule-hi);
}}
.grade-mark {{
  font-family: var(--cond); font-weight: 700; font-size: 3.6rem;
  line-height: .82; letter-spacing: -.01em;
}}
.grade-meta .k {{
  font-family: var(--cond); font-size: .6rem; font-weight: 600;
  letter-spacing: .18em; text-transform: uppercase; color: var(--ink-mut);
}}
.grade-meta .v {{
  font-family: var(--mono); font-size: 1.5rem; color: var(--ink);
  font-variant-numeric: tabular-nums; line-height: 1.1;
}}

/* ── Signal chain (the pipeline activation report) ──────── */
.chain {{
  display: flex; align-items: stretch; gap: 0;
  overflow-x: auto; padding: .2rem 0 .4rem;
}}
.chain-node {{
  position: relative; flex: 1 1 0; min-width: 128px;
  padding: .85rem .9rem .8rem;
  background: var(--panel); border: 1px solid var(--rule);
  border-right: none;
}}
.chain-node:last-child {{ border-right: 1px solid var(--rule); }}
.chain-node::after {{
  content: ""; position: absolute; right: -5px; top: 50%;
  width: 9px; height: 9px; margin-top: -4.5px;
  border-right: 1px solid var(--rule-hi);
  border-bottom: 1px solid var(--rule-hi);
  transform: rotate(-45deg);
  background: var(--void); z-index: 2;
}}
.chain-node:last-child::after {{ display: none; }}
.chain-k {{
  font-family: var(--cond); font-size: .6rem; font-weight: 700;
  letter-spacing: .18em; text-transform: uppercase; color: var(--ink-mut);
  margin-bottom: .45rem;
}}
.chain-lamps {{ display: flex; gap: 4px; flex-wrap: wrap; margin-bottom: .5rem; }}
.lamp {{
  width: 9px; height: 9px; border-radius: 50%;
  border: 1px solid rgba(0,0,0,.5); flex: none;
}}
.chain-n {{
  font-family: var(--mono); font-size: .7rem; color: var(--ink-dim);
  font-variant-numeric: tabular-nums;
}}

/* ── Stage cards ────────────────────────────────────────── */
.stage {{
  display: grid; grid-template-columns: 14px 1fr auto;
  gap: .8rem; align-items: start;
  padding: .7rem .9rem;
  border: 1px solid var(--rule); border-radius: 3px;
  background: var(--panel); margin-bottom: .4rem;
}}
.stage.child {{ margin-left: 1.6rem; background: var(--panel-2); }}
.stage-dot {{ width: 9px; height: 9px; border-radius: 50%; margin-top: .3rem; }}
.stage-name {{
  font-family: var(--cond); font-size: .92rem; font-weight: 600;
  letter-spacing: .05em; text-transform: uppercase; color: var(--ink);
}}
.stage-desc {{ font-size: .76rem; color: var(--ink-mut); margin-top: .12rem; }}
.stage-reason {{
  font-size: .76rem; color: var(--ink-dim); margin-top: .4rem;
  padding-left: .65rem; border-left: 2px solid var(--rule-hi);
  line-height: 1.5;
}}
.stage-reason.warn {{ border-left-color: var(--amber); color: #E9C77E; }}
.stage-reason.err  {{ border-left-color: var(--crim);  color: #F0A79F; }}
.stage-right {{ text-align: right; }}
.stage-status {{
  font-family: var(--cond); font-size: .6rem; font-weight: 700;
  letter-spacing: .16em; text-transform: uppercase;
}}
.stage-ms {{
  font-family: var(--mono); font-size: .68rem; color: var(--ink-mut);
  font-variant-numeric: tabular-nums; margin-top: .15rem;
}}
.kv {{
  display: flex; flex-wrap: wrap; gap: .3rem .45rem; margin-top: .55rem;
}}
.kv span {{
  font-family: var(--mono); font-size: .67rem;
  background: #0A1119; border: 1px solid var(--rule);
  border-radius: 2px; padding: .13rem .4rem; color: var(--ink-dim);
}}
.kv span b {{ color: var(--ink); font-weight: 500; }}

/* ── Benchmarks ─────────────────────────────────────────── */
.bench {{
  display: grid; grid-template-columns: 1fr auto;
  gap: .3rem 1rem; align-items: center;
  padding: .62rem .8rem; border: 1px solid var(--rule);
  border-radius: 3px; background: var(--panel); margin-bottom: .4rem;
}}
.bench-name {{ font-size: .86rem; font-weight: 500; color: var(--ink); }}
.bench-tag  {{ font-size: .71rem; color: var(--ink-mut); grid-column: 1; }}
.bench-sim  {{
  font-family: var(--mono); font-size: 1.05rem; text-align: right;
  grid-row: 1 / span 2; align-self: center;
  font-variant-numeric: tabular-nums;
}}
.bench-sim s {{ display:block; font-size:.58rem; color: var(--ink-mut);
  text-decoration:none; font-family: var(--cond); letter-spacing:.14em; }}
.bench-out {{
  font-family: var(--mono); font-size: .68rem; grid-column: 1;
}}

/* ── Prose blocks ───────────────────────────────────────── */
.prose {{
  font-size: .87rem; line-height: 1.65; color: var(--ink-dim);
}}
.prose strong {{ color: var(--ink); font-weight: 600; }}
.prose ol, .prose ul {{ padding-left: 1.15rem; margin: .4rem 0; }}
.prose li {{ margin-bottom: .45rem; }}
.prose p {{ margin: .4rem 0; }}

.source-tag {{
  display: inline-flex; align-items: center; gap: .4rem;
  font-family: var(--cond); font-size: .6rem; font-weight: 700;
  letter-spacing: .16em; text-transform: uppercase;
  padding: .2rem .5rem; border-radius: 2px; margin-bottom: .7rem;
}}

/* ── Math table ─────────────────────────────────────────── */
.math {{ width: 100%; border-collapse: collapse; }}
.math th {{
  font-family: var(--cond); font-size: .58rem; font-weight: 700;
  letter-spacing: .16em; text-transform: uppercase; color: var(--ink-mut);
  text-align: right; padding: .35rem .5rem; border-bottom: 1px solid var(--rule-hi);
}}
.math th:first-child {{ text-align: left; }}
.math td {{
  font-family: var(--mono); font-size: .78rem; padding: .35rem .5rem;
  text-align: right; border-bottom: 1px solid var(--rule);
  color: var(--ink-dim); font-variant-numeric: tabular-nums;
}}
.math td:first-child {{
  text-align: left; font-family: var(--sans); color: var(--ink);
}}
.math tr.total td {{
  border-bottom: none; border-top: 1px solid var(--rule-hi);
  color: var(--ink); font-weight: 600; padding-top: .5rem;
}}

/* ── Streamlit widget overrides ─────────────────────────── */
[data-testid="stSidebar"] {{
  background: #0A0F15; border-right: 1px solid var(--rule);
}}
[data-testid="stSidebar"] .block-container {{ padding-top: 1.4rem; }}

.stTextArea textarea {{
  background: var(--panel-2) !important;
  border: 1px solid var(--rule) !important;
  border-radius: 3px !important;
  color: var(--ink) !important;
  font-family: var(--sans) !important;
  font-size: .92rem !important;
  line-height: 1.6 !important;
}}
.stTextArea textarea:focus {{
  border-color: var(--amber) !important;
  box-shadow: 0 0 0 1px rgba(255,194,75,.28) !important;
}}
.stTextArea textarea::placeholder {{ color: #4A5C70 !important; }}

.stButton > button {{
  background: var(--panel); color: var(--ink);
  border: 1px solid var(--rule-hi); border-radius: 3px;
  font-family: var(--cond); font-weight: 600;
  letter-spacing: .14em; text-transform: uppercase; font-size: .74rem;
  padding: .5rem 1rem; transition: background .14s ease, border-color .14s ease;
}}
.stButton > button:hover {{
  border-color: var(--amber); color: var(--amber); background: #16202B;
}}
.stButton > button:focus-visible {{
  outline: 2px solid var(--amber); outline-offset: 2px;
}}
.stButton > button[kind="primary"] {{
  background: var(--amber); color: #14100A; border-color: var(--amber);
}}
.stButton > button[kind="primary"]:hover {{
  background: #FFD37A; color: #14100A; border-color: #FFD37A;
}}
/* A dimmed amber reads as a muddy olive, so disabled drops the fill
   entirely rather than fading it. */
.stButton > button:disabled,
.stButton > button[kind="primary"]:disabled,
.stButton > button[kind="primary"]:disabled:hover {{
  background: var(--panel-2) !important;
  border-color: var(--rule) !important;
  color: #4A5C70 !important;
  opacity: 1 !important;
  cursor: not-allowed;
}}

[data-testid="stFileUploader"] section {{
  background: var(--panel-2); border: 1px dashed var(--rule-hi);
  border-radius: 3px; padding: .7rem;
}}
[data-testid="stFileUploader"] section:hover {{ border-color: var(--amber); }}
[data-testid="stFileUploader"] small {{ color: var(--ink-mut); }}

[data-testid="stExpander"] details {{
  background: var(--panel); border: 1px solid var(--rule);
  border-radius: 3px;
}}
[data-testid="stExpander"] summary {{
  font-family: var(--cond); letter-spacing: .1em; text-transform: uppercase;
  font-size: .74rem; font-weight: 600; color: var(--ink-dim);
}}
[data-testid="stExpander"] summary:hover {{ color: var(--amber); }}

.stTabs [data-baseweb="tab-list"] {{
  gap: 0; border-bottom: 1px solid var(--rule-hi); background: transparent;
}}
.stTabs [data-baseweb="tab"] {{
  font-family: var(--cond); font-weight: 600; font-size: .76rem;
  letter-spacing: .14em; text-transform: uppercase;
  color: var(--ink-mut); background: transparent;
  padding: .55rem 1.05rem; border-radius: 0;
}}
.stTabs [aria-selected="true"] {{ color: var(--amber) !important; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: var(--amber); }}

.stRadio label, .stCheckbox label, .stSelectbox label,
.stTextArea label, .stSlider label {{
  font-family: var(--cond) !important; font-size: .66rem !important;
  font-weight: 600 !important; letter-spacing: .16em !important;
  text-transform: uppercase !important; color: var(--ink-mut) !important;
}}
.stCheckbox p, .stRadio p {{
  font-family: var(--sans) !important; font-size: .82rem !important;
  letter-spacing: 0 !important; text-transform: none !important;
  color: var(--ink-dim) !important;
}}

[data-testid="stMetricValue"] {{ font-family: var(--mono); }}
hr {{ border-color: var(--rule); }}

/* Streamlit paints alerts with its own blue/amber tints; override the
   inner container too or the default background wins. */
[data-testid="stAlert"],
[data-testid="stAlertContainer"],
[data-testid="stNotification"] {{
  background: var(--panel) !important;
  border: 1px solid var(--rule) !important;
  border-left: 2px solid var(--rule-hi) !important;
  border-radius: 3px !important;
  color: var(--ink-dim) !important;
  box-shadow: none !important;
}}
[data-testid="stAlert"] p,
[data-testid="stAlertContainer"] p {{
  color: var(--ink-dim) !important; font-size: .84rem;
}}
[data-testid="stAlertContentWarning"],
[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) {{
  border-left-color: var(--amber) !important;
}}
[data-testid="stAlertContentError"],
[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) {{
  border-left-color: var(--crim) !important;
}}

/* Run status panel */
[data-testid="stStatusWidget"], [data-testid="stExpanderDetails"] {{
  background: transparent;
}}

/* Quality floor: motion, focus, small screens. */
@media (prefers-reduced-motion: reduce) {{
  *, *::before, *::after {{
    animation-duration: .001ms !important;
    transition-duration: .001ms !important;
  }}
}}
@media (max-width: 820px) {{
  .block-container {{ padding: 1rem 1rem 3rem; }}
  .masthead h1 {{ font-size: 1.6rem; }}
  .rrow {{ grid-template-columns: 44px 1fr 62px; }}
  .rrow .rbar {{ display: none; }}
  .chain-node {{ min-width: 108px; }}
}}
</style>
"""
