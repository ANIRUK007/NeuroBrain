"""
src/output/mistral_summary.py
══════════════════════════════════════════════════════════════
Mistral-backed improvement summary for the 6 brain region scores.

This module is deliberately loud about *why* it did or did not reach
the API. The previous version wrapped everything in a bare
`except Exception` and reported "Mistral unavailable", which made three
completely different failures look identical:

  1. the `mistralai` package not being installed at all
  2. SDK v2 moving the client   (`mistralai` → `mistralai.client`)
  3. `.env` never being loaded, so MISTRAL_API_KEY was empty
  4. an actually expired / revoked key (401)

`generate_summary()` returns `(text, meta)` where `meta` carries the
diagnosis, so the UI can show exactly which of those happened.

SDK compatibility
─────────────────
  v1.x :  from mistralai import Mistral
  v2.x :  from mistralai.client import Mistral
Both expose `client.chat.complete(model=..., messages=[...])`.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Primary model, then fallbacks if a model id has been retired.
MISTRAL_MODEL     = "mistral-small-latest"
MISTRAL_FALLBACKS = ["mistral-medium-latest", "ministral-8b-latest"]

REGION_LABELS = {
    "dmn"         : "Creativity / Novelty (DMN)",
    "ecn"         : "Feasibility / Logic (ECN)",
    "san"         : "Emotional Hook (SAN)",
    "striatum"    : "Dopamine / Want (Striatum)",
    "hippocampus" : "Memorability (Hippocampus)",
    "basal"       : "Repetitiveness (Basal Ganglia)",
}

MODALITY_TIPS = {
    "dmn"         : "Try making your idea more unexpected — use a distant analogy or combine two unrelated domains.",
    "ecn"         : "Add a concrete mechanism: who does what, how, and why it works.",
    "san"         : "Open with an emotional hook — a surprising stat, a relatable pain, or a bold claim.",
    "striatum"    : "Lead with desire: 'You've always wanted X — now it's possible.' Make the reward feel immediate.",
    "hippocampus" : "Wrap it in a story or give it a one-word name people can repeat.",
    "basal"       : "This idea scores high on repetitiveness — differentiate it from existing solutions explicitly.",
}


# ════════════════════════════════════════════════════════════
# ENV + SDK RESOLUTION
# ════════════════════════════════════════════════════════════

def load_env() -> bool:
    """
    Load `.env` from the project root if python-dotenv is available.

    Streamlit does not do this automatically, which is why the API key
    silently resolved to "" when the app was run outside Docker.
    Returns True if a .env file was found and loaded.
    """
    env_path = ROOT / ".env"
    if not env_path.exists():
        return False
    try:
        from dotenv import load_dotenv
        load_dotenv(env_path, override=False)
        return True
    except ImportError:
        # Minimal fallback parser so a missing dotenv never costs us the key.
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
        return True


def resolve_sdk():
    """
    Import the Mistral client across SDK major versions.

    Returns (MistralClass, import_path) or raises ImportError with a
    message that names the actual remedy.
    """
    try:                                    # SDK v1.x
        from mistralai import Mistral       # type: ignore
        return Mistral, "mistralai"
    except ImportError:
        pass
    try:                                    # SDK v2.x
        from mistralai.client import Mistral  # type: ignore
        return Mistral, "mistralai.client"
    except ImportError as exc:
        raise ImportError(
            "mistralai SDK not importable from either `mistralai` (v1) or "
            "`mistralai.client` (v2). Install it with: "
            "pip install 'mistralai>=1.0.0'"
        ) from exc


def api_key() -> str:
    load_env()
    key = os.getenv("MISTRAL_API_KEY", "").strip()
    if key:
        return key
    # Streamlit Community Cloud has no .env file — secrets are set through
    # its Secrets manager and only surface via st.secrets, not os.environ.
    try:
        import streamlit as st
        key = str(st.secrets.get("MISTRAL_API_KEY", "")).strip()
        if key:
            os.environ["MISTRAL_API_KEY"] = key
    except Exception:
        pass
    return key


def _classify(exc: Exception) -> str:
    """Turn an SDK exception into a human diagnosis."""
    text   = str(exc)
    status = getattr(exc, "status_code", None)
    if status == 401 or "401" in text or "Unauthorized" in text:
        return ("API key rejected (401) — the key is expired, revoked, or "
                "wrong. Generate a new one at console.mistral.ai and update "
                "MISTRAL_API_KEY in .env")
    if status == 429 or "429" in text or "rate limit" in text.lower():
        return "Rate limited (429) — too many requests, or free-tier quota exhausted"
    if status == 402 or "insufficient" in text.lower() or "quota" in text.lower():
        return "Billing / quota problem (402) — add credit at console.mistral.ai"
    if status == 404 or "model" in text.lower() and "not found" in text.lower():
        return "Model id not found (404) — it may have been retired"
    if "ConnectError" in type(exc).__name__ or "timeout" in text.lower():
        return "Network error — could not reach api.mistral.ai"
    return f"{type(exc).__name__}: {text}"


# ════════════════════════════════════════════════════════════
# MAIN ENTRY
# ════════════════════════════════════════════════════════════

def generate_summary(scores: dict, idea_text: str = "",
                     model: str | None = None) -> tuple[str, dict]:
    """
    Generate improvement suggestions.

    Returns
    -------
    (text, meta) where meta contains:
        status     : "active" | "fallback"
        source     : "mistral" | "rule-based"
        model      : model id actually used (if any)
        sdk_path   : which import path resolved
        reason     : why the fallback happened (empty when status=="active")
        latency_ms : round-trip time
        tokens     : {"prompt", "completion", "total"} when available
    """
    meta: dict = {
        "status": "fallback", "source": "rule-based", "model": None,
        "sdk_path": None, "reason": "", "latency_ms": 0.0, "tokens": {},
        "key_present": False, "env_loaded": False,
    }

    meta["env_loaded"] = load_env()
    key = api_key()
    meta["key_present"] = bool(key)

    if not key:
        meta["reason"] = (
            "MISTRAL_API_KEY is empty. Add it to .env in the project root "
            "(get one at console.mistral.ai)."
        )
        return _fallback_summary(scores), meta

    try:
        MistralClass, sdk_path = resolve_sdk()
        meta["sdk_path"] = sdk_path
    except ImportError as exc:
        meta["reason"] = str(exc)
        return _fallback_summary(scores), meta

    prompt   = build_prompt(scores, idea_text)
    attempts = [model or MISTRAL_MODEL] + [
        m for m in MISTRAL_FALLBACKS if m != (model or MISTRAL_MODEL)
    ]

    last_reason = ""
    for candidate in attempts:
        t0 = time.perf_counter()
        try:
            with MistralClass(api_key=key) as client:
                res = client.chat.complete(
                    model=candidate,
                    messages=[{"role": "user", "content": prompt}],
                )
            meta["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            meta["model"]      = candidate
            meta["status"]     = "active"
            meta["source"]     = "mistral"
            usage = getattr(res, "usage", None)
            if usage is not None:
                meta["tokens"] = {
                    "prompt"    : getattr(usage, "prompt_tokens", None),
                    "completion": getattr(usage, "completion_tokens", None),
                    "total"     : getattr(usage, "total_tokens", None),
                }
            if candidate != attempts[0]:
                meta["reason"] = (f"primary model {attempts[0]} unavailable, "
                                  f"used {candidate}")
            return res.choices[0].message.content.strip(), meta
        except Exception as exc:                        # noqa: BLE001
            last_reason = _classify(exc)
            # An auth/quota problem will not be fixed by another model id.
            if last_reason.startswith(("API key rejected", "Billing", "Rate limited")):
                break

    meta["reason"] = last_reason
    return _fallback_summary(scores), meta


def build_prompt(scores: dict, idea_text: str = "") -> str:
    score_lines = "\n".join(
        f"  - {REGION_LABELS[k]}: {scores.get(k, 0):.1f}/100"
        for k in REGION_LABELS
    )
    weakest = weakest_region(scores)
    return f"""You are a neuroscience-inspired idea coach.
A user submitted an idea and received these brain activation scores (0-100):

{score_lines}

{"Idea: " + idea_text[:800] if idea_text else ""}

The weakest region is: {REGION_LABELS[weakest]} ({scores.get(weakest, 0):.1f}/100)
Note: For Basal Ganglia, a LOW score is good (means the idea is original).

Give exactly 3 short, specific, actionable improvement suggestions.
Focus on the weakest scoring region first.
Format as a numbered list. Be direct and practical. No fluff."""


def weakest_region(scores: dict) -> str:
    """Weakest region, excluding basal (where low is good)."""
    candidates = [k for k in REGION_LABELS if k != "basal"]
    return min(candidates, key=lambda k: scores.get(k, 0))


def _fallback_summary(scores: dict) -> str:
    """Rule-based suggestions — always available, no network needed."""
    ordered = sorted(
        [k for k in REGION_LABELS if k != "basal"],
        key=lambda k: scores.get(k, 0),
    )
    lines = ["**Improvement suggestions (rule-based)**", ""]
    for i, w in enumerate(ordered[:3], start=1):
        lines.append(f"{i}. **{REGION_LABELS[w]}** — {scores.get(w, 0):.1f}/100  ")
        lines.append(f"   {MODALITY_TIPS[w]}")
    if scores.get("basal", 0) > 70:
        lines.append("")
        lines.append(f"⚠ **{REGION_LABELS['basal']}** is high "
                     f"({scores.get('basal', 0):.1f}/100) — {MODALITY_TIPS['basal']}")
    return "\n".join(lines)


# ── Quick self-test / diagnosis ─────────────────────────────────────

if __name__ == "__main__":
    test_scores = {
        "dmn": 87, "ecn": 74, "san": 81,
        "striatum": 78, "hippocampus": 72, "basal": 22,
    }
    text, meta = generate_summary(
        test_scores,
        "An ML system that mimics brain networks to grade idea virality",
    )
    print("\n── Mistral diagnosis ─────────────────────────────")
    for k, v in meta.items():
        print(f"  {k:<12}: {v}")
    print("\n── Summary ───────────────────────────────────────")
    print(text)
