"""
src/output/app.py
══════════════════════════════════════════════════════════════
Neuro Idea Grader — acquisition console.

Submit an idea as text, audio or video; the app runs the encoder →
fusion → scoring → summary pipeline and reports two things side by
side:

  1. the activation readout — which of the 6 brain regions the idea lit
  2. the pipeline report    — which parts of the system actually ran,
                              which were skipped, and why

Run locally:
    streamlit run src/output/app.py

Run in Docker:
    streamlit run src/output/app.py --server.port=8501 --server.address=0.0.0.0
"""

from __future__ import annotations

import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

st.set_page_config(
    page_title="Neuro Idea Grader",
    page_icon="◉",
    layout="wide",
    initial_sidebar_state="expanded",
)

from src.output.analysis import analyse, REGIONS, REGION_LABELS   # noqa: E402
from src.output.brain_map import brain_map_svg                    # noqa: E402
from src.output.pipeline_trace import (                           # noqa: E402
    STATUS_META, ACTIVE, SKIPPED, FALLBACK, FAILED,
)
from src.output import theme                                      # noqa: E402
from src.output.theme import (                                    # noqa: E402
    LAMP, region_color, region_text_color, rgba,
)


def render_svg(svg: str) -> None:
    """
    Show an SVG.

    Streamlit sanitises both `st.markdown` and `st.html` and drops <svg>
    outright, which left the activation map blank. Inlining the markup as
    a base64 data URI on an <img> survives sanitisation and still scales
    with its column.
    """
    import base64
    b64 = base64.b64encode(svg.strip().encode("utf-8")).decode("ascii")
    html(f'<img src="data:image/svg+xml;base64,{b64}" '
         f'alt="Brain activation map" '
         f'style="width:100%;height:auto;display:block"/>')


def html(markup: str) -> None:
    """
    Render raw markup.

    `st.markdown(..., unsafe_allow_html=True)` runs the string through a
    sanitiser that strips <svg>, which silently blanked the activation
    map. `st.html` renders inline without sanitising, so the page's own
    stylesheet still applies (unlike components.html, which iframes).
    """
    if hasattr(st, "html"):
        st.html(markup)
    else:                                   # Streamlit < 1.33
        st.markdown(markup, unsafe_allow_html=True)


def md_to_html(text: str) -> str:
    """
    Render markdown to HTML so it can live inside a styled block.

    `st.markdown` would render the summary in its own container, outside
    the .prose wrapper, so the LLM's numbered list lost its styling.
    """
    if not text:
        return ""
    try:
        from markdown_it import MarkdownIt
        return MarkdownIt().render(text)
    except ImportError:
        import html as _html
        return "<p>" + _html.escape(text).replace("\n\n", "</p><p>") \
                                          .replace("\n", "<br/>") + "</p>"


html(theme.stylesheet())


# ── Region presentation ─────────────────────────────────────────────

REGION_META = {
    "dmn"         : ("DMN", "Creativity / novelty",  "default mode network"),
    "ecn"         : ("ECN", "Feasibility / logic",   "executive control network"),
    "san"         : ("SAN", "Emotional hook",        "salience network"),
    "striatum"    : ("STR", "Dopamine / want",       "striatum · reward"),
    "hippocampus" : ("HIP", "Memorability",          "hippocampus"),
    "basal"       : ("BAS", "Repetitiveness",        "basal ganglia · low is better"),
}

EXAMPLES = {
    "Original & vivid":
        "A pill that lets you pick what you dream about, so you rehearse a "
        "skill all night and wake up better at it.",
    "Solid but derivative":
        "A food delivery app that uses AI and blockchain to give customers a "
        "seamless next-generation dining experience.",
    "Concrete mechanism":
        "Warehouse pickers wear a wrist band that buzzes when they reach for "
        "the wrong bin. It reads the shelf tag over UWB, so it works without "
        "line of sight and cuts mispicks before they happen.",
}

GROUP_ORDER = [
    ("env",     "Environment"),
    ("encode",  "Encoders"),
    ("fuse",    "Fusion"),
    ("score",   "Scoring"),
    ("explain", "Explanation"),
]


# ════════════════════════════════════════════════════════════
# RENDER HELPERS
# ════════════════════════════════════════════════════════════

def eyebrow(text: str) -> None:
    html(f'<div class="eyebrow">{text}</div>')


def status_strip(result: dict) -> None:
    trace  = result["trace"]
    counts = trace.counts()
    meta   = result.get("summary_meta", {})
    mods   = result.get("modalities", [])

    cells = [
        ("Grade",       result["grade"]),
        ("Overall",     f"{result['overall']:.1f}"),
        ("Inputs",      " · ".join(mods) or "none"),
        ("Parts active", f"{counts.get(ACTIVE, 0)} / {len(trace.stages)}"),
        ("Skipped",     str(counts.get(SKIPPED, 0))),
        ("Issues",      str(counts.get(FALLBACK, 0) + counts.get(FAILED, 0))),
        ("Summary by",  meta.get("source", "—")),
        ("Run time",    f"{trace.total_ms() / 1000:.1f}s"),
    ]
    markup = '<div class="strip">'
    for k, v in cells:
        markup += (f'<div class="strip-cell"><div class="strip-k">{k}</div>'
                   f'<div class="strip-v">{v}</div></div>')
    html(markup + "</div>")


def region_readout(result: dict) -> None:
    scores    = result["scores"]
    weakest   = result["weakest"]
    strongest = result["strongest"]

    rows = '<div class="readout">'
    for key in REGIONS:
        score = float(scores[key])
        code, label, sub = REGION_META[key]
        color = region_color(key, score)          # honest fill
        ink   = region_text_color(key, score)     # legible glyph

        flag = ""
        if key == "basal":
            flag = '<span class="flag flag-inv">inverted</span>'
        elif key == weakest:
            flag = '<span class="flag flag-weak">weakest</span>'
        elif key == strongest:
            flag = '<span class="flag flag-str">strongest</span>'

        ticks = "".join(f'<u style="left:{p}%"></u>' for p in (25, 50, 75))
        rows += f"""
<div class="rrow">
  <div class="rcode" style="color:{ink}">{code}</div>
  <div class="rname">{label}{flag}<small>{sub}</small></div>
  <div class="rbar">{ticks}
    <i style="width:{score:.1f}%;background:linear-gradient(90deg,
       {rgba(color, .55)}, {color})"></i>
  </div>
  <div class="rval" style="color:{ink}">{score:.1f}<s>/100</s></div>
</div>"""
    html(rows + "</div>")


def grade_block(result: dict) -> None:
    color = region_text_color("dmn", result["overall"])
    html(f"""
<div class="grade">
  <div class="grade-mark" style="color:{color}">{result['grade']}</div>
  <div class="grade-meta">
    <div class="k">Overall virality</div>
    <div class="v">{result['overall']:.1f}<span
      style="font-size:.8rem;color:var(--ink-mut)"> / 100</span></div>
  </div>
</div>""")


def signal_chain(trace) -> None:
    """The pipeline drawn as an instrument signal path with status lamps."""
    markup = '<div class="chain">'
    for gk, glabel in GROUP_ORDER:
        members = [s for s in trace.stages if s.group == gk]
        if not members:
            continue
        lamps = "".join(
            f'<i class="lamp" style="background:{LAMP.get(s.status, "#3E4C5C")}'
            f'{";box-shadow:0 0 6px " + LAMP[s.status] if s.status in (ACTIVE, FAILED) else ""}"'
            f' title="{s.name}: {s.status}"></i>'
            for s in members
        )
        n_on = sum(1 for s in members if s.status in (ACTIVE, FALLBACK))
        markup += (f'<div class="chain-node"><div class="chain-k">{glabel}</div>'
                   f'<div class="chain-lamps">{lamps}</div>'
                   f'<div class="chain-n">{n_on}/{len(members)} on</div></div>')
    html(markup + "</div>")


def stage_cards(trace, status_filter: str) -> None:
    shown = 0
    for gk, glabel in GROUP_ORDER:
        members = [s for s in trace.stages if s.group == gk]
        if status_filter == "Active only":
            members = [s for s in members if s.status == ACTIVE]
        elif status_filter == "Skipped only":
            members = [s for s in members if s.status == SKIPPED]
        elif status_filter == "Issues only":
            members = [s for s in members if s.status in (FALLBACK, FAILED)]
        if not members:
            continue

        eyebrow(glabel)
        for s in members:
            shown += 1
            meta   = STATUS_META.get(s.status, STATUS_META[SKIPPED])
            lamp   = LAMP.get(s.status, "#3E4C5C")
            child  = " child" if s.parent else ""
            name   = s.name.replace("└ ", "")

            reason_cls = ("err" if s.status == FAILED else
                          "warn" if s.status == FALLBACK else "")
            reason = (f'<div class="stage-reason {reason_cls}">{s.reason}</div>'
                      if s.reason else "")
            desc = (f'<div class="stage-desc">{s.description}</div>'
                    if s.description else "")

            chips = ""
            for k, v in list(s._detail.items())[:6]:
                chips += f"<span>{k} <b>{v}</b></span>"
            for k, v in list(s._metrics.items())[:6]:
                val = f"{v:.3f}" if isinstance(v, float) else v
                chips += f"<span>{k} <b>{val}</b></span>"
            chips = f'<div class="kv">{chips}</div>' if chips else ""

            html(f"""
<div class="stage{child}">
  <div class="stage-dot" style="background:{lamp}"></div>
  <div>
    <div class="stage-name">{name}</div>{desc}{reason}{chips}
  </div>
  <div class="stage-right">
    <div class="stage-status" style="color:{lamp}">{meta['label']}</div>
    <div class="stage-ms">{s.duration_ms:.0f} ms</div>
  </div>
</div>""")

    if shown == 0:
        st.caption("No stages match this filter.")


def signals_table(trace) -> None:
    """Every intermediate signal each active part produced."""
    any_shown = False
    for s in trace.stages:
        if not s._signals:
            continue
        any_shown = True
        with st.expander(f"{s.name.replace('└ ', '')} — "
                         f"{len(s._signals)} signals", expanded=False):
            rows = ""
            for k, v in s._signals.items():
                if isinstance(v, dict):
                    v = "  ".join(f"{kk}={vv}" for kk, vv in v.items())
                elif isinstance(v, float):
                    v = f"{v:.4f}"
                rows += (f"<tr><td>{k}</td>"
                         f"<td style='color:var(--ink)'>{v}</td></tr>")
            html(
                f'<table class="math"><thead><tr><th>Signal</th>'
                f'<th>Value</th></tr></thead><tbody>{rows}</tbody></table>')
    if not any_shown:
        st.caption("No signals recorded for this run.")


def score_math(result: dict) -> None:
    rows = ""
    for t in result.get("overall_terms", []):
        note  = " <s style='color:var(--cyan)'>inverted</s>" if t["inverted"] else ""
        color = region_text_color(t["region"], t["score"])
        rows += (
            f"<tr><td>{t['label']}{note}</td>"
            f"<td style='color:{color}'>{t['used_value']:.1f}</td>"
            f"<td>× {t['weight']:.2f}</td>"
            f"<td style='color:var(--ink)'>{t['points']:.2f}</td></tr>"
        )
    rows += (f"<tr class='total'><td>Overall</td><td></td><td></td>"
             f"<td>{result['overall']:.1f}</td></tr>")
    html(
        f'<table class="math"><thead><tr><th>Region</th><th>Value used</th>'
        f'<th>Weight</th><th>Points</th></tr></thead>'
        f'<tbody>{rows}</tbody></table>')
    st.caption("Repetitiveness is inverted before weighting — a low score "
               "adds points, because an unoriginal idea should not be rewarded.")


def modality_contributions(result: dict) -> None:
    contrib = result.get("contributions", {})
    weights = result.get("effective_weights", {})
    if not contrib:
        st.caption("Only one modality ran, so there is nothing to compare.")
        return

    mods = result.get("modalities", [])
    head = "".join(f"<th>{m}</th>" for m in mods)
    rows = ""
    for r in REGIONS:
        cells = ""
        for m in mods:
            w = weights.get(r, {}).get(m)
            c = contrib.get(r, {}).get(m)
            cells += (f"<td>{c:.1f}<s style='color:var(--ink-mut)'>"
                      f" ({w:.0%})</s></td>" if c is not None else "<td>—</td>")
        rows += (f"<tr><td>{REGION_LABELS[r]}</td>{cells}"
                 f"<td style='color:var(--ink)'>{result['scores'][r]:.1f}</td></tr>")
    html(
        f'<table class="math"><thead><tr><th>Region</th>{head}'
        f'<th>Fused</th></tr></thead><tbody>{rows}</tbody></table>')
    st.caption("Points each modality contributed to the fused score, with its "
               "renormalised weight in brackets.")


def benchmarks(result: dict) -> None:
    for b in result.get("benchmarks", []):
        good  = any(tok in b["outcome"] for tok in ("$", "B", "users"))
        color = theme.AMBER if good else theme.CRIM
        html(f"""
<div class="bench">
  <div class="bench-name">{b['name']}</div>
  <div class="bench-sim" style="color:{region_text_color('dmn', b['similarity'])}">
    {b['similarity']:.0f}<s>match</s></div>
  <div class="bench-tag">{b['tagline']}</div>
  <div class="bench-out" style="color:{color}">{b['outcome']}</div>
</div>""")


def summary_block(result: dict) -> None:
    meta   = result.get("summary_meta", {})
    live   = meta.get("status") == "active"
    color  = LAMP[ACTIVE] if live else LAMP[FALLBACK]
    label  = (f"Written by {meta.get('model')}" if live
              else "Rule-based fallback")

    bits = []
    if meta.get("latency_ms"):
        bits.append(f"{meta['latency_ms']:.0f} ms")
    if (meta.get("tokens") or {}).get("total"):
        bits.append(f"{meta['tokens']['total']} tokens")
    tail = "  ·  ".join(bits)

    html(
        f'<div class="source-tag" style="color:{color};'
        f'background:{rgba(color, .1)};border:1px solid {rgba(color, .35)}">'
        f'● {label}{"  ·  " + tail if tail else ""}</div>')
    if not live and meta.get("reason"):
        html(
            f'<div class="stage-reason warn" style="margin-bottom:.8rem">'
            f'{meta["reason"]}</div>')

    html(f'<div class="prose">{md_to_html(result.get("summary", ""))}</div>')


def export_payload(result: dict) -> dict:
    return {
        "generated_at" : datetime.now().isoformat(timespec="seconds"),
        "idea"         : result.get("idea_text", ""),
        "grade"        : result["grade"],
        "overall"      : result["overall"],
        "scores"       : result["scores"],
        "weakest"      : result["weakest"],
        "strongest"    : result["strongest"],
        "modalities"   : result.get("modalities", []),
        "per_modality" : result.get("per_modality", {}),
        "fusion_weights": result.get("effective_weights", {}),
        "contributions": result.get("contributions", {}),
        "overall_terms": result.get("overall_terms", []),
        "benchmarks"   : result.get("benchmarks", []),
        "interpretation": result.get("interpretation", ""),
        "summary"      : result.get("summary", ""),
        "summary_meta" : result.get("summary_meta", {}),
        "pipeline"     : result["trace"].as_dict(),
    }


# ════════════════════════════════════════════════════════════
# SIDEBAR
# ════════════════════════════════════════════════════════════

def sidebar() -> dict:
    with st.sidebar:
        html(
            '<div style="font-family:var(--cond);font-size:1.3rem;'
            'font-weight:700;letter-spacing:.1em;text-transform:uppercase;'
            'color:var(--ink)">Neuro Idea<br>Grader</div>'
            '<div style="font-family:var(--mono);font-size:.66rem;'
            'color:var(--ink-mut);margin-top:.35rem;letter-spacing:.04em">'
            'v3.0 · 6-region activation model</div>'
        )
        html("<div style='height:1.3rem'></div>")

        eyebrow("Pipeline")
        st.caption("Each switch changes which parts run — and shows up in the "
                   "pipeline report.")

        use_wav2vec2 = st.checkbox(
            "wav2vec2 speech embeddings", value=False,
            help="Deep audio model. Slower, and downloads ~360 MB the first "
                 "time. Off means audio is scored from librosa features only.")
        use_clip = st.checkbox(
            "CLIP frame embeddings", value=False,
            help="Deep video model. Slower, and downloads ~340 MB the first "
                 "time. Off means video is scored from OpenCV features only.")
        use_bridge = st.checkbox(
            "Probe EEG bridge model", value=True,
            help="Report the trained EEG model's status and metrics.")
        use_mistral = st.checkbox(
            "Mistral improvement summary", value=True,
            help="Off falls back to deterministic rule-based tips — no API "
                 "call, no key needed.")

        html("<div style='height:.8rem'></div>")
        eyebrow("Regions")
        for key in REGIONS:
            code, label, sub = REGION_META[key]
            c = theme.CYAN if key == "basal" else theme.AMBER
            html(
                f'<div style="display:flex;gap:.6rem;align-items:baseline;'
                f'padding:.2rem 0;font-size:.78rem">'
                f'<span class="num" style="color:{c};font-weight:600;'
                f'font-size:.72rem;width:30px">{code}</span>'
                f'<span style="color:var(--ink-dim)">{label}</span></div>')

        html("<div style='height:1rem'></div>")
        if st.session_state.get("history"):
            eyebrow("This session")
            for h in reversed(st.session_state["history"][-6:]):
                html(
                    f'<div style="font-family:var(--mono);font-size:.7rem;'
                    f'color:var(--ink-mut);padding:.15rem 0">'
                    f'<span style="color:{region_text_color("dmn", h["overall"])}">'
                    f'{h["grade"]:<2}</span> {h["overall"]:>5.1f}  '
                    f'{h["idea"][:26]}…</div>')

    return {
        "use_wav2vec2": use_wav2vec2,
        "use_clip"    : use_clip,
        "use_bridge"  : use_bridge,
        "use_mistral" : use_mistral,
    }


# ════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════

def main() -> None:
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("idea_text", "")
    st.session_state.setdefault("result", None)

    opts = sidebar()

    html("""
<div class="masthead">
  <div>
    <h1>Neuro Idea Grader</h1>
    <div class="sub">Which brain regions does your idea light up
      <span class="rule-tick">—</span> and which parts of the pipeline ran</div>
  </div>
</div>""")

    # ── Input ────────────────────────────────────────────────
    col_text, col_media = st.columns([2.1, 1], gap="large")

    with col_text:
        eyebrow("Your idea")
        idea_text = st.text_area(
            "Idea", height=150, key="idea_text",
            label_visibility="collapsed",
            placeholder="Describe the idea in one to five sentences. Say what "
                        "the problem is, how it works, and who it is for — the "
                        "encoder reads mechanism and specificity, not adjectives.",
        )
        ex_cols = st.columns(len(EXAMPLES))
        for (name, text), col in zip(EXAMPLES.items(), ex_cols):
            with col:
                if st.button(name, use_container_width=True, key=f"ex_{name}"):
                    st.session_state["idea_text"] = text
                    st.rerun()

    with col_media:
        eyebrow("Optional inputs")
        audio_file = st.file_uploader(
            "Voice pitch", type=["wav", "mp3", "m4a", "ogg", "flac"],
            help="Adds the audio encoder — pitch, energy, tempo, prosody.")
        video_file = st.file_uploader(
            "Demo video", type=["mp4", "avi", "mov", "mkv", "webm"],
            help="Adds the video encoder — brightness, motion, scene cuts.")

    html("<div style='height:.7rem'></div>")
    run = st.button("Analyse idea", type="primary", use_container_width=True,
                    disabled=not idea_text.strip())

    if not idea_text.strip() and st.session_state["result"] is None:
        st.info("Enter an idea above, or load one of the examples, to start.")
        return

    # ── Run ──────────────────────────────────────────────────
    if run:
        tmp_paths = []
        audio_path = video_path = None
        for f, bucket in ((audio_file, "audio"), (video_file, "video")):
            if f is None:
                continue
            tmp = tempfile.NamedTemporaryFile(
                delete=False, suffix=Path(f.name).suffix)
            tmp.write(f.read())
            tmp.close()
            tmp_paths.append(tmp.name)
            if bucket == "audio":
                audio_path = tmp.name
            else:
                video_path = tmp.name

        status = st.status("Starting pipeline…", expanded=True)
        try:
            result = analyse(
                idea_text,
                audio_path   = audio_path,
                video_path   = video_path,
                use_wav2vec2 = opts["use_wav2vec2"],
                use_clip     = opts["use_clip"],
                use_bridge   = opts["use_bridge"],
                use_mistral  = opts["use_mistral"],
                progress     = lambda m: status.write(m),
            )
        except Exception as exc:                        # noqa: BLE001
            status.update(label="Pipeline failed", state="error")
            st.error(f"The run could not finish: {exc}")
            return
        finally:
            for p in tmp_paths:
                Path(p).unlink(missing_ok=True)

        status.update(label="Pipeline finished", state="complete",
                      expanded=False)
        st.session_state["result"] = result
        st.session_state["history"].append({
            "grade": result["grade"], "overall": result["overall"],
            "idea": idea_text,
        })

    result = st.session_state["result"]
    if result is None:
        return

    # ── Results ──────────────────────────────────────────────
    html("<div style='height:1.4rem'></div>")
    status_strip(result)

    problems = result["trace"].problems()
    if problems:
        names = ", ".join(p.name.replace("└ ", "") for p in problems)
        st.warning(f"{len(problems)} part(s) did not run at full strength: "
                   f"{names}. See the Pipeline tab for the reason.")

    col_map, col_read = st.columns([1, 1.15], gap="large")
    with col_map:
        eyebrow("Activation map")
        render_svg(brain_map_svg(result["scores"]))
    with col_read:
        eyebrow("Region readout")
        region_readout(result)
        grade_block(result)

    html("<div style='height:1.6rem'></div>")

    tab_pipe, tab_score, tab_bench, tab_sum, tab_raw = st.tabs([
        "Pipeline", "Score breakdown", "Nearest ideas",
        "How to improve", "Raw report",
    ])

    with tab_pipe:
        eyebrow("Signal path")
        signal_chain(result["trace"])
        st.caption("Each lamp is one part of the pipeline. Green ran, amber "
                   "ran degraded, grey was skipped, red failed.")

        html("<div style='height:1rem'></div>")
        left, right = st.columns([1, 2.4], gap="large")
        with left:
            status_filter = st.radio(
                "Show", ["Everything", "Active only", "Skipped only",
                         "Issues only"], key="stage_filter")
        with right:
            stage_cards(result["trace"], status_filter)

        html("<div style='height:1rem'></div>")
        eyebrow("Measured signals")
        st.caption("The raw features each active part produced, before they "
                   "were turned into region scores.")
        signals_table(result["trace"])

    with tab_score:
        c1, c2 = st.columns([1, 1], gap="large")
        with c1:
            eyebrow("How the overall score was built")
            score_math(result)
        with c2:
            eyebrow("What each input contributed")
            modality_contributions(result)
        html("<div style='height:1rem'></div>")
        eyebrow("Reading")
        html(f'<div class="prose">{result["interpretation"]}</div>')

    with tab_bench:
        eyebrow("Closest known profiles")
        st.caption("Nearest ideas by Euclidean distance across all six region "
                   "scores. Matching a success is not a prediction of one.")
        benchmarks(result)

    with tab_sum:
        eyebrow("Where to put the work")
        summary_block(result)

    with tab_raw:
        eyebrow("Full report")
        payload = export_payload(result)
        st.download_button(
            "Download report as JSON",
            data=json.dumps(payload, indent=2),
            file_name=f"neuro-report-{datetime.now():%Y%m%d-%H%M%S}.json",
            mime="application/json",
        )
        st.code(json.dumps(payload, indent=2), language="json")


if __name__ == "__main__":
    main()
