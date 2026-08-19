"""
src/output/brain_map.py
══════════════════════════════════════════════════════════════
Lateral-view activation map.

Drawn the way neuroimaging software draws one: a sagittal brain
silhouette — frontal pole left, occipital right, temporal lobe below
the Sylvian notch, cerebellum and brainstem beneath — with regions of
interest placed at roughly their anatomical positions. Each region is a
soft blob on the *hot* colormap whose brightness tracks its activation
score. Regions are told apart by where they sit and what they are
labelled, the way they are on a real activation map, not by six
arbitrary hues.

Basal Ganglia uses the cool ramp because it is an inverted axis: a low
score is the good outcome, so it must not read on the same scale.
"""

from __future__ import annotations

from src.output.theme import (
    region_color, region_text_color, rgba, INK_MUT, RULE_HI,
)

# key, code, cx, cy, rx, ry — lateral view, anterior (frontal pole) left
REGION_SITES = [
    ("ecn",         "ECN", 158, 130, 46, 31),
    ("dmn",         "DMN", 256,  92, 52, 31),
    ("san",         "SAN", 250, 176, 39, 26),
    ("basal",       "BAS", 176, 194, 37, 24),
    ("striatum",    "STR", 242, 234, 39, 24),
    ("hippocampus", "HIP", 318, 232, 40, 24),
]

# Cortical silhouette: frontal pole left, occipital right, with the
# temporal lobe read as the bulge along the inferior margin. The Sylvian
# fissure is drawn as an internal line rather than cut into the
# outline — at this size a notch reads as damage, a line reads as a brain.
CORTEX = (
    "M 96 182 "
    "C 92 122, 132 68, 196 58 "
    "C 262 46, 336 62, 374 106 "
    "C 406 144, 410 196, 388 226 "
    "C 368 252, 336 264, 306 262 "
    "C 288 282, 252 292, 216 282 "
    "C 172 268, 132 236, 110 206 "
    "C 100 196, 94 190, 96 182 Z"
)

CEREBELLUM = (
    "M 302 260 "
    "C 340 254, 378 268, 380 296 "
    "C 382 320, 350 334, 320 328 "
    "C 296 322, 288 292, 300 268 Z"
)

BRAINSTEM = (
    "M 258 276 "
    "C 256 302, 262 324, 272 340 "
    "L 296 332 "
    "C 284 316, 278 296, 280 272 Z"
)

# The Sylvian fissure gets more presence than the rest — it is the
# landmark that makes the lobes legible.
SYLVIAN = "M 122 202 C 180 220, 244 226, 306 212"

SULCI = [
    "M 244 60  C 256 106, 248 148, 226 176",   # central sulcus
    "M 152 74  C 174 108, 178 148, 162 178",
    "M 314 68  C 330 110, 322 152, 292 176",
    "M 372 112 C 390 148, 382 188, 350 208",
    "M 200 250 C 244 264, 288 262, 320 248",
]

# Cerebellar folia
FOLIA = [
    "M 304 276 C 330 270, 356 274, 374 286",
    "M 300 292 C 328 286, 356 290, 378 300",
    "M 304 308 C 330 304, 352 308, 370 314",
]


def brain_map_svg(scores: dict) -> str:
    """Render the activation map for a 6-region score dict."""
    defs, blobs, labels = [], [], []

    for key, code, cx, cy, rx, ry in REGION_SITES:
        score = float(scores.get(key, 0))
        color = region_color(key, score)            # honest glow
        ink   = region_text_color(key, score)       # legible label
        # Floor the glow so a dark region is still locatable on the map.
        peak  = 0.32 + 0.60 * (score / 100.0)
        gid   = f"g_{key}"

        defs.append(
            f'<radialGradient id="{gid}" cx="50%" cy="50%" r="50%">'
            f'<stop offset="0%" stop-color="{rgba(color, peak)}"/>'
            f'<stop offset="52%" stop-color="{rgba(color, peak * 0.42)}"/>'
            f'<stop offset="100%" stop-color="{rgba(color, 0)}"/>'
            f"</radialGradient>"
        )
        blobs.append(
            f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" fill="url(#{gid})"/>'
            f'<ellipse cx="{cx}" cy="{cy}" rx="{rx * 0.58:.0f}" ry="{ry * 0.58:.0f}" '
            f'fill="none" stroke="{rgba(ink, 0.45)}" stroke-width="1"/>'
        )
        labels.append(
            f'<text x="{cx}" y="{cy - 2}" text-anchor="middle" '
            f'font-family="IBM Plex Mono, monospace" font-size="10.5" '
            f'font-weight="600" letter-spacing="1.2" '
            f'fill="{rgba(ink, 0.98)}">{code}</text>'
            f'<text x="{cx}" y="{cy + 12}" text-anchor="middle" '
            f'font-family="IBM Plex Mono, monospace" font-size="11.5" '
            f'fill="{rgba(ink, 0.9)}">{score:.0f}</text>'
        )

    sulci = "".join(
        f'<path d="{d}" fill="none" stroke="rgba(255,255,255,.06)" '
        f'stroke-width="1.4" stroke-linecap="round"/>'
        for d in SULCI
    )
    sulci += (f'<path d="{SYLVIAN}" fill="none" stroke="rgba(255,255,255,.13)" '
              f'stroke-width="1.8" stroke-linecap="round"/>')
    folia = "".join(
        f'<path d="{d}" fill="none" stroke="rgba(255,255,255,.07)" '
        f'stroke-width="1.2" stroke-linecap="round"/>'
        for d in FOLIA
    )

    key_stops = "".join(
        f'<stop offset="{p}%" stop-color="{region_color("dmn", p)}"/>'
        for p in range(0, 101, 10)
    )

    return f"""
<svg viewBox="40 26 400 374" xmlns="http://www.w3.org/2000/svg"
     role="img" aria-label="Lateral brain activation map"
     style="width:100%;height:auto;display:block">
  <defs>
    {''.join(defs)}
    <linearGradient id="keyRamp" x1="0" y1="0" x2="1" y2="0">{key_stops}</linearGradient>
    <clipPath id="cortexClip"><path d="{CORTEX}"/></clipPath>
  </defs>

  <!-- Subcortical structures sit behind the cortex -->
  <path d="{BRAINSTEM}"  fill="#0C131B" stroke="{RULE_HI}" stroke-width="1.1"/>
  <path d="{CEREBELLUM}" fill="#0C131B" stroke="{RULE_HI}" stroke-width="1.1"/>
  {folia}

  <path d="{CORTEX}" fill="#0D141C" stroke="{RULE_HI}" stroke-width="1.2"/>
  <g clip-path="url(#cortexClip)">
    {sulci}
    {''.join(blobs)}
  </g>
  <path d="{CORTEX}" fill="none" stroke="rgba(255,255,255,.17)" stroke-width="1.2"/>

  {''.join(labels)}

  <!-- Orientation ticks -->
  <text x="62" y="176" text-anchor="middle" font-family="IBM Plex Mono, monospace"
        font-size="8.5" letter-spacing="1.5" fill="{INK_MUT}">ANT</text>
  <text x="430" y="176" text-anchor="middle" font-family="IBM Plex Mono, monospace"
        font-size="8.5" letter-spacing="1.5" fill="{INK_MUT}">POST</text>
  <path d="M 78 172 L 96 172" stroke="{RULE_HI}" stroke-width="1"/>
  <path d="M 386 172 L 412 172" stroke="{RULE_HI}" stroke-width="1"/>

  <!-- Intensity key -->
  <rect x="150" y="368" width="180" height="7" rx="1" fill="url(#keyRamp)"/>
  <rect x="150" y="368" width="180" height="7" rx="1" fill="none"
        stroke="rgba(255,255,255,.16)"/>
  <text x="144" y="375" text-anchor="end" font-family="IBM Plex Mono, monospace"
        font-size="8.5" fill="{INK_MUT}">0</text>
  <text x="336" y="375" font-family="IBM Plex Mono, monospace"
        font-size="8.5" fill="{INK_MUT}">100</text>
  <text x="240" y="391" text-anchor="middle"
        font-family="IBM Plex Sans Condensed, sans-serif"
        font-size="8" letter-spacing="2.2" fill="{INK_MUT}">ACTIVATION</text>
</svg>"""
