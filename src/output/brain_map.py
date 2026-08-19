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

# key, code, cx, cy, rx, ry — lateral view, anterior (frontal pole) left.
# Sites sit inside the two-lobe contour below: five in the main mass
# (frontal → parietal → occipital), Hippocampus down in the temporal lobe.
REGION_SITES = [
    ("ecn",         "ECN", 150, 108, 42, 28),
    ("dmn",         "DMN", 268,  76, 50, 27),
    ("san",         "SAN", 224, 158, 36, 24),
    ("basal",       "BAS", 300, 152, 34, 22),
    ("striatum",    "STR", 340, 190, 34, 22),
    ("hippocampus", "HIP", 195, 248, 38, 22),
]

# Cortical silhouette, lateral view: rounded frontal pole, arching over a
# high vertex to a tapered occipital point, then the *Sylvian fissure* —
# a real concave notch, not a decorative line — separating the main mass
# from a distinct temporal lobe that bulges below and swings back to the
# frontal pole along the orbital undersurface. Two convex lobes and one
# concave join between them is what makes a silhouette read as a brain
# instead of an egg.
CORTEX = (
    "M 82 176 "
    "C 66 118, 128 54, 228 42 "
    "C 316 34, 396 78, 418 146 "
    "C 430 184, 414 220, 380 240 "
    "C 350 258, 310 262, 278 254 "
    "C 262 250, 250 232, 232 222 "
    "C 214 212, 196 224, 188 246 "
    "C 180 268, 158 286, 130 282 "
    "C 104 278, 88 258, 88 232 "
    "C 88 216, 96 204, 108 196 "
    "C 92 190, 82 184, 82 176 Z"
)

CEREBELLUM = (
    "M 316 214 "
    "C 362 202, 408 222, 412 258 "
    "C 415 288, 382 308, 346 300 "
    "C 314 292, 296 250, 316 214 Z"
)

BRAINSTEM = (
    "M 292 250 "
    "C 288 278, 292 302, 300 320 "
    "L 322 312 "
    "C 312 294, 308 272, 312 246 Z"
)

# The Sylvian fissure is already cut into the outline above; this traces
# just inside it so the landmark reads clearly even at small sizes.
SYLVIAN = "M 128 200 C 160 212, 196 216, 228 218"

SULCI = [
    "M 260 56  C 270 96, 262 132, 240 156",     # central sulcus
    "M 170 66  C 188 96, 190 130, 172 154",
    "M 330 62  C 344 100, 336 138, 308 160",
    "M 392 108 C 406 140, 398 176, 370 196",
    "M 130 244 C 156 260, 186 264, 210 254",    # temporal lobe sulcus
]

# Cerebellar folia
FOLIA = [
    "M 330 240 C 356 234, 382 238, 400 248",
    "M 326 254 C 354 248, 382 252, 402 260",
    "M 328 268 C 354 264, 376 266, 394 272",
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
<svg viewBox="26 16 430 340" xmlns="http://www.w3.org/2000/svg"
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
  <text x="50" y="176" text-anchor="middle" font-family="IBM Plex Mono, monospace"
        font-size="8.5" letter-spacing="1.5" fill="{INK_MUT}">ANT</text>
  <text x="440" y="176" text-anchor="middle" font-family="IBM Plex Mono, monospace"
        font-size="8.5" letter-spacing="1.5" fill="{INK_MUT}">POST</text>
  <path d="M 66 172 L 80 172" stroke="{RULE_HI}" stroke-width="1"/>
  <path d="M 420 172 L 434 172" stroke="{RULE_HI}" stroke-width="1"/>

  <!-- Intensity key -->
  <rect x="150" y="336" width="180" height="7" rx="1" fill="url(#keyRamp)"/>
  <rect x="150" y="336" width="180" height="7" rx="1" fill="none"
        stroke="rgba(255,255,255,.16)"/>
  <text x="144" y="343" text-anchor="end" font-family="IBM Plex Mono, monospace"
        font-size="8.5" fill="{INK_MUT}">0</text>
  <text x="336" y="343" font-family="IBM Plex Mono, monospace"
        font-size="8.5" fill="{INK_MUT}">100</text>
</svg>"""
