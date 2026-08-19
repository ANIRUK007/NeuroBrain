"""
src/output/app.py
══════════════════════════════════════════════════════════════
Neuro Idea Grader — acquisition console.

Submit an idea as text, audio or video; the app runs the encoder →
fusion → scoring → summary pipeline and shows the activation readout —
which of the 6 brain regions the idea lit — plus how the score was
built and where to put the work next.

Run locally:
    streamlit run src/output/app.py

Run in Docker:
    streamlit run src/output/app.py --server.port=8501 --server.address=0.0.0.0
"""

from __future__ import annotations

import sys
import tempfile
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
from src.output.pipeline_trace import ACTIVE, FALLBACK             # noqa: E402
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



# ════════════════════════════════════════════════════════════
# RENDER HELPERS
# ════════════════════════════════════════════════════════════

def eyebrow(text: str) -> None:
    html(f'<div class="eyebrow">{text}</div>')


def status_strip(result: dict) -> None:
    mods = result.get("modalities", [])

    cells = [
        ("Grade",       result["grade"]),
        ("Overall",     f"{result['overall']:.1f}"),
        ("Inputs",      " · ".join(mods) or "none"),
        ("Weakest",     REGION_LABELS[result["weakest"]]),
        ("Strongest",   REGION_LABELS[result["strongest"]]),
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


def score_contribution(result: dict) -> None:
    """
    What actually drove the grade — as a ranked list of contributions,
    not a formula. The literal weights are one click away for anyone who
    wants them, but they aren't the headline: a coach doesn't open with
    the rubric, they open with what to fix.
    """
    terms   = sorted(result.get("overall_terms", []),
                     key=lambda t: t["points"], reverse=True)
    max_pts = max((t["points"] for t in terms), default=1) or 1

    rows = ""
    for t in terms:
        color = region_text_color(t["region"], t["score"])
        pct   = max(4, t["points"] / max_pts * 100)
        note  = " (low is good)" if t["inverted"] else ""
        rows += f"""
<div class="contrib-row">
  <div class="contrib-label">{t['label']}<span class="contrib-note">{note}</span></div>
  <div class="contrib-bar"><i style="width:{pct:.0f}%;background:{color}"></i></div>
  <div class="contrib-pts" style="color:{color}">{t['points']:.1f}<s>pts</s></div>
</div>"""
    html(f'<div class="contrib">{rows}</div>')

    with st.expander("Show the exact weighting"):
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
        st.caption("Repetitiveness is inverted before weighting — a low "
                   "score adds points, because an unoriginal idea "
                   "shouldn't be rewarded.")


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


# ════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════

# No sidebar — every run probes the full pipeline (bridge model, Mistral)
# and encodes any media the user attaches. wav2vec2/CLIP stay off by
# default since they are slow multi-hundred-MB downloads on first use.
DEFAULT_OPTS = {
    "use_wav2vec2": False,
    "use_clip"    : False,
    "use_bridge"  : True,
    "use_mistral" : True,
}


def reset_form() -> None:
    """
    Clear the idea, uploads and result so the tool is ready to run again.

    idea_text can't be written directly here: by the time this runs (a
    button click, handled after the text_area above it already drew in
    this same script pass) Streamlit forbids mutating a widget-bound
    session_state key. `_clear_idea` defers that clear to the top of the
    next run, before the text_area is instantiated.
    """
    st.session_state["_clear_idea"] = True
    st.session_state["result"] = None
    # File uploaders have no clear() call — remounting under a new key
    # is the only way to drop a previously selected file.
    st.session_state["uploader_epoch"] = st.session_state.get("uploader_epoch", 0) + 1


def main() -> None:
    st.session_state.setdefault("idea_text", "")
    st.session_state.setdefault("result", None)
    st.session_state.setdefault("uploader_epoch", 0)
    if st.session_state.pop("_clear_idea", False):
        st.session_state["idea_text"] = ""
    epoch = st.session_state["uploader_epoch"]

    opts = DEFAULT_OPTS

    html("""
<div class="masthead">
  <div>
    <h1>Neuro Idea Grader</h1>
    <div class="sub">Which brain regions does your idea light up
      <span class="rule-tick">—</span> and where to put the work next</div>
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

    with col_media:
        eyebrow("Optional inputs")
        audio_file = st.file_uploader(
            "Voice pitch", type=["wav", "mp3", "m4a", "ogg", "flac"],
            help="Adds the audio encoder — pitch, energy, tempo, prosody.",
            key=f"audio_{epoch}")
        video_file = st.file_uploader(
            "Demo video", type=["mp4", "avi", "mov", "mkv", "webm"],
            help="Adds the video encoder — brightness, motion, scene cuts.",
            key=f"video_{epoch}")

    html("<div style='height:.7rem'></div>")

    if st.session_state["result"] is not None:
        col_run, col_reset = st.columns([3, 1], gap="medium")
        with col_run:
            run = st.button("Re-analyse", use_container_width=True,
                            disabled=not idea_text.strip())
        with col_reset:
            if st.button("New idea", use_container_width=True):
                reset_form()
                st.rerun()
    else:
        run = st.button("Analyse idea", type="primary", use_container_width=True,
                        disabled=not idea_text.strip())

    if not idea_text.strip() and st.session_state["result"] is None:
        html("""
<div class="panel empty-state">
  <div class="prose">
    <strong>See what an idea actually communicates before you pitch it.</strong>
    Describe it above and this reads it the way an audience does —
    across novelty, logic, emotional pull, desire, memorability and
    originality — and tells you the one thing most worth fixing first.
  </div>
  <ul class="prose">
    <li>A grade and a region-by-region breakdown, not a single vague score</li>
    <li>The weakest spot named specifically, so you know where to spend your next edit</li>
    <li>Rewrite suggestions tied to that weak spot, not generic advice</li>
  </ul>
</div>""")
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

        status = st.status("Reading your idea…", expanded=True)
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
            status.update(label="Couldn't finish the analysis", state="error")
            st.error(f"Something went wrong partway through: {exc}")
            return
        finally:
            for p in tmp_paths:
                Path(p).unlink(missing_ok=True)

        status.update(label="Analysis complete", state="complete",
                      expanded=False)
        st.session_state["result"] = result
        # Without this, the CTA row above (already drawn earlier in this
        # same run, before `result` existed) would keep reading "Analyse
        # idea" instead of flipping to "Re-analyse" / "New idea" until
        # the user's next unrelated interaction.
        st.rerun()

    result = st.session_state["result"]
    if result is None:
        return

    # ── Results ──────────────────────────────────────────────
    html("<div style='height:1.4rem'></div>")
    status_strip(result)

    col_map, col_read = st.columns([1, 1.15], gap="large")
    with col_map:
        eyebrow("Activation map")
        render_svg(brain_map_svg(result["scores"]))
    with col_read:
        eyebrow("Region readout")
        region_readout(result)
        grade_block(result)

    html("<div style='height:1.6rem'></div>")

    tab_score, tab_sum = st.tabs(["Score breakdown", "How to improve"])

    with tab_score:
        mods = result.get("modalities", [])
        if len(mods) > 1:
            c1, c2 = st.columns([1, 1], gap="large")
            with c1:
                eyebrow("What drove the grade")
                score_contribution(result)
            with c2:
                eyebrow("What each input contributed")
                modality_contributions(result)
        else:
            eyebrow("What drove the grade")
            score_contribution(result)
        html("<div style='height:1rem'></div>")
        eyebrow("Reading")
        html(f'<div class="prose">{result["interpretation"]}</div>')

    with tab_sum:
        eyebrow("Where to put the work")
        summary_block(result)


if __name__ == "__main__":
    main()
