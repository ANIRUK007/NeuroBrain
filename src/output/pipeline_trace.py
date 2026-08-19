"""
src/output/pipeline_trace.py
══════════════════════════════════════════════════════════════
Activation tracing for the Neuro Idea Grader pipeline.

Every component of the pipeline (encoders, sub-models, fusion,
bridge model, scorer, LLM summariser) registers a `Stage` here so
the UI and CLI can render a full "what actually ran" report:

  - which parts were ACTIVE, SKIPPED, ran in FALLBACK, or FAILED
  - why a part was skipped or fell back (never a silent swallow)
  - how long each part took
  - the intermediate signals each part produced

Usage
─────
    trace = PipelineTrace()

    with trace.stage("text_encoder", "Text Encoder", group="encode") as st:
        st.detail(model="all-MiniLM-L6-v2", device="cpu")
        st.metric("embedding_dim", 384)
        st.signals({"semantic_novelty": 0.91})
        st.outputs({"dmn": 91.9, ...})

    trace.skip("audio_encoder", "Audio Encoder", group="encode",
               reason="no audio file provided")

    report = trace.as_dict()
"""

from __future__ import annotations

import time
import platform
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator


# ── Status vocabulary ───────────────────────────────────────────────

ACTIVE   = "active"     # ran, produced real output
SKIPPED  = "skipped"    # deliberately not run (no input, disabled)
FALLBACK = "fallback"   # ran, but on a degraded path
FAILED   = "failed"     # attempted and raised

STATUS_ORDER = [ACTIVE, FALLBACK, SKIPPED, FAILED]

STATUS_META = {
    ACTIVE   : {"label": "Active",   "icon": "●", "color": "#34d399"},
    FALLBACK : {"label": "Fallback", "icon": "◐", "color": "#fbbf24"},
    SKIPPED  : {"label": "Skipped",  "icon": "○", "color": "#6b7280"},
    FAILED   : {"label": "Failed",   "icon": "✕", "color": "#f87171"},
}

# Pipeline groups, in execution order.
GROUPS = [
    ("env",    "Environment"),
    ("encode", "Encoders"),
    ("fuse",   "Fusion"),
    ("score",  "Scoring"),
    ("explain","Explanation"),
]


@dataclass
class Stage:
    """One traced component of the pipeline."""

    key         : str
    name        : str
    group       : str  = "encode"
    status      : str  = ACTIVE
    reason      : str  = ""
    duration_ms : float = 0.0
    description : str  = ""
    parent      : str | None = None

    _detail  : dict = field(default_factory=dict)
    _metrics : dict = field(default_factory=dict)
    _signals : dict = field(default_factory=dict)
    _outputs : dict = field(default_factory=dict)

    # ── Recording helpers (chainable) ───────────────────────────────

    def detail(self, **kw) -> "Stage":
        """Config-ish facts: model name, device, file path, versions."""
        self._detail.update({k: v for k, v in kw.items() if v is not None})
        return self

    def metric(self, name: str, value: Any) -> "Stage":
        """A single numeric/scalar measurement."""
        self._metrics[name] = value
        return self

    def metrics(self, mapping: dict) -> "Stage":
        self._metrics.update(mapping)
        return self

    def signals(self, mapping: dict) -> "Stage":
        """Intermediate features this component computed."""
        self._signals.update(mapping)
        return self

    def outputs(self, mapping: dict) -> "Stage":
        """The component's contribution to the 6 region scores."""
        self._outputs.update(mapping)
        return self

    def mark(self, status: str, reason: str = "") -> "Stage":
        self.status = status
        if reason:
            self.reason = reason
        return self

    def fallback(self, reason: str) -> "Stage":
        return self.mark(FALLBACK, reason)

    def skip(self, reason: str) -> "Stage":
        return self.mark(SKIPPED, reason)

    # ── Serialisation ───────────────────────────────────────────────

    def as_dict(self) -> dict:
        return {
            "key"         : self.key,
            "name"        : self.name,
            "group"       : self.group,
            "status"      : self.status,
            "reason"      : self.reason,
            "duration_ms" : round(self.duration_ms, 1),
            "description" : self.description,
            "parent"      : self.parent,
            "detail"      : _jsonable(self._detail),
            "metrics"     : _jsonable(self._metrics),
            "signals"     : _jsonable(self._signals),
            "outputs"     : _jsonable(self._outputs),
        }


class PipelineTrace:
    """Collects Stage records across a single analysis run."""

    def __init__(self) -> None:
        self._stages : list[Stage] = []
        self._t0     = time.perf_counter()

    # ── Registration ────────────────────────────────────────────────

    @contextmanager
    def stage(self, key: str, name: str, group: str = "encode",
              description: str = "", parent: str | None = None,
              swallow: bool = False) -> Iterator[Stage]:
        """
        Trace a component that actually runs.

        On exception the stage is marked FAILED with the exception text
        recorded as the reason. The exception is re-raised unless
        `swallow=True`, which lets the pipeline degrade instead of dying.
        """
        st = Stage(key=key, name=name, group=group,
                   description=description, parent=parent)
        self._stages.append(st)
        t0 = time.perf_counter()
        try:
            yield st
        except Exception as exc:                      # noqa: BLE001
            st.duration_ms = (time.perf_counter() - t0) * 1000
            st.mark(FAILED, f"{type(exc).__name__}: {exc}")
            if not swallow:
                raise
        else:
            st.duration_ms = (time.perf_counter() - t0) * 1000

    def add(self, key: str, name: str, group: str = "encode",
            status: str = ACTIVE, reason: str = "",
            description: str = "", parent: str | None = None) -> Stage:
        """Register a stage without timing it."""
        st = Stage(key=key, name=name, group=group, status=status,
                   reason=reason, description=description, parent=parent)
        self._stages.append(st)
        return st

    def skip(self, key: str, name: str, reason: str,
             group: str = "encode", description: str = "",
             parent: str | None = None) -> Stage:
        return self.add(key, name, group=group, status=SKIPPED,
                        reason=reason, description=description, parent=parent)

    # ── Queries ─────────────────────────────────────────────────────

    def get(self, key: str) -> Stage | None:
        for s in self._stages:
            if s.key == key:
                return s
        return None

    @property
    def stages(self) -> list[Stage]:
        return list(self._stages)

    def by_group(self) -> list[tuple[str, str, list[Stage]]]:
        """[(group_key, group_label, [stages…]), …] in execution order."""
        out = []
        for gk, glabel in GROUPS:
            members = [s for s in self._stages if s.group == gk]
            if members:
                out.append((gk, glabel, members))
        # Any stage with an unknown group still gets shown.
        known = {gk for gk, _ in GROUPS}
        extra = [s for s in self._stages if s.group not in known]
        if extra:
            out.append(("other", "Other", extra))
        return out

    def counts(self) -> dict:
        c = {s: 0 for s in STATUS_ORDER}
        for st in self._stages:
            c[st.status] = c.get(st.status, 0) + 1
        return c

    def total_ms(self) -> float:
        return (time.perf_counter() - self._t0) * 1000

    def problems(self) -> list[Stage]:
        """Stages a user should actually be told about."""
        return [s for s in self._stages if s.status in (FAILED, FALLBACK)]

    # ── Serialisation ───────────────────────────────────────────────

    def as_dict(self) -> dict:
        return {
            "stages"     : [s.as_dict() for s in self._stages],
            "counts"     : self.counts(),
            "total_ms"   : round(self.total_ms(), 1),
            "python"     : platform.python_version(),
            "platform"   : platform.platform(),
        }

    def as_text(self) -> str:
        """Plain-text activation report — used by the CLI entry points."""
        lines = ["", "═" * 62, "  PIPELINE ACTIVATION REPORT", "═" * 62]
        for _gk, glabel, members in self.by_group():
            lines.append(f"\n  {glabel.upper()}")
            for st in members:
                meta   = STATUS_META.get(st.status, STATUS_META[SKIPPED])
                indent = "      " if st.parent else "    "
                head   = (f"{indent}{meta['icon']} {st.name:<26} "
                          f"{meta['label']:<9} {st.duration_ms:7.1f} ms")
                lines.append(head)
                if st.reason:
                    lines.append(f"{indent}    ↳ {st.reason}")
                for k, v in st._detail.items():
                    lines.append(f"{indent}    · {k}: {v}")
                for k, v in st._metrics.items():
                    lines.append(f"{indent}    · {k}: {_fmt(v)}")
        c = self.counts()
        lines.append("")
        lines.append(f"  {c[ACTIVE]} active · {c[FALLBACK]} fallback · "
                     f"{c[SKIPPED]} skipped · {c[FAILED]} failed "
                     f"· {self.total_ms():.0f} ms total")
        lines.append("═" * 62)
        return "\n".join(lines)


# ── Helpers ─────────────────────────────────────────────────────────

def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.3f}" if abs(v) < 1000 else f"{v:.1f}"
    return str(v)


def _jsonable(obj: Any) -> Any:
    """Coerce numpy / arbitrary values into JSON-serialisable form."""
    import numpy as np

    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return {"__array__": list(obj.shape), "preview": _jsonable(obj.ravel()[:6].tolist())}
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)
