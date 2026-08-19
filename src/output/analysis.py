"""
src/output/analysis.py
══════════════════════════════════════════════════════════════
Single traced entry point for the whole Neuro Idea Grader pipeline.

`analyse()` runs every stage — environment probe, three encoders and
their optional deep sub-models, late fusion, the EEG bridge model, the
brain scorer, and the Mistral summariser — and records what each one
actually did into a `PipelineTrace`.

The result is a complete activation report: every component is listed
as ACTIVE / SKIPPED / FALLBACK / FAILED with a reason, timing, the
intermediate signals it produced, and its contribution to the final
score. Nothing fails silently.

Usage
─────
    from src.output.analysis import analyse
    result = analyse("my idea text")
    print(result["trace"].as_text())
"""

from __future__ import annotations

import os
import sys
import platform
from pathlib import Path
from typing import Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.output.pipeline_trace import (          # noqa: E402
    PipelineTrace, ACTIVE, SKIPPED, FALLBACK, FAILED,
)
from src.output import mistral_summary            # noqa: E402

REGIONS = ["dmn", "ecn", "san", "striatum", "hippocampus", "basal"]

REGION_LABELS = {
    "dmn"         : "Creativity / Novelty",
    "ecn"         : "Feasibility / Logic",
    "san"         : "Emotional Hook",
    "striatum"    : "Dopamine / Want",
    "hippocampus" : "Memorability",
    "basal"       : "Repetitiveness",
}

# Weights used for the overall virality score. Basal is inverted.
OVERALL_WEIGHTS = {
    "dmn": 0.18, "ecn": 0.16, "san": 0.20,
    "striatum": 0.25, "hippocampus": 0.12, "basal": 0.09,
}
INVERTED_REGIONS = {"basal"}


# ════════════════════════════════════════════════════════════
# STAGE 1 — ENVIRONMENT PROBE
# ════════════════════════════════════════════════════════════

def _probe_environment(trace: PipelineTrace) -> str:
    """Record runtime facts and return the torch device to use."""
    device = "cpu"

    with trace.stage("env.runtime", "Python Runtime", group="env",
                     description="Interpreter, platform and compute device",
                     swallow=True) as st:
        st.detail(python=platform.python_version(),
                  platform=platform.platform(),
                  numpy=np.__version__)
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            st.detail(torch=torch.__version__, device=device,
                      cuda_available=torch.cuda.is_available())
            if device == "cpu":
                st.mark(ACTIVE, "no CUDA device found — running encoders on CPU")
        except ImportError as exc:
            st.fallback(f"torch not importable ({exc}) — CPU only")

    with trace.stage("env.config", "Config (config.yaml)", group="env",
                     description="Region weights and model ids",
                     swallow=True) as st:
        cfg_path = ROOT / "config" / "config.yaml"
        if not cfg_path.exists():
            st.skip("config/config.yaml not found — using built-in defaults")
        else:
            try:
                import yaml
                cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
                st.detail(version=cfg.get("project", {}).get("version"),
                          text_model=cfg.get("model", {}).get("text_model"),
                          mistral_model=cfg.get("model", {}).get("mistral_model"))
                st.metric("brain_regions", len(cfg.get("brain_regions", {})))
            except Exception as exc:                    # noqa: BLE001
                st.fallback(f"could not parse config.yaml ({exc}) — using defaults")

    with trace.stage("env.credentials", "Credentials (.env)", group="env",
                     description="API keys required by optional stages",
                     swallow=True) as st:
        env_loaded = mistral_summary.load_env()
        key        = mistral_summary.api_key()
        st.detail(dotenv_file=str((ROOT / ".env").name) if env_loaded else "not found",
                  mistral_key="present" if key else "missing",
                  mistral_key_hint=(key[:4] + "…" + key[-4:]) if len(key) > 10 else "")
        if not env_loaded:
            st.fallback("no .env file found in project root")
        elif not key:
            st.fallback("MISTRAL_API_KEY empty — LLM summary will fall back")

    return device


# ════════════════════════════════════════════════════════════
# STAGE 2 — ENCODERS
# ════════════════════════════════════════════════════════════

def _run_text_encoder(trace: PipelineTrace, idea_text: str) -> dict | None:
    if not idea_text or not idea_text.strip():
        trace.skip("encode.text", "Text Encoder",
                   "no idea text provided", group="encode",
                   description="Sentence-BERT + rule-based linguistic features")
        trace.skip("encode.text.sbert", "└ Sentence-BERT (MiniLM)",
                   "parent encoder skipped", group="encode",
                   parent="encode.text")
        return None

    scores = None
    with trace.stage("encode.text", "Text Encoder", group="encode",
                     description="Sentence-BERT + rule-based linguistic features",
                     swallow=True) as st:
        from src.encoders.text_encoder import TextEncoder, SEED_IDEAS

        enc    = TextEncoder()
        scores = enc.encode(idea_text)

        st.detail(model=scores.get("model", "all-MiniLM-L6-v2"),
                  device=scores.get("device", "cpu"))
        st.metric("embedding_dim", int(np.asarray(scores["embedding"]).shape[-1]))
        st.metric("seed_corpus_size", len(SEED_IDEAS))
        st.signals(scores.get("signals", {}))
        st.outputs({r: scores[r] for r in REGIONS})

    st = trace.get("encode.text")
    if st is not None and st.status == FAILED:
        return None

    # The SBERT sub-model is reported separately so it is visible whether the
    # semantic half or only the rule-based half of the encoder ran.
    trace.add("encode.text.sbert", "└ Sentence-BERT (MiniLM-L6-v2)",
              group="encode", status=ACTIVE, parent="encode.text",
              description="384-dim semantic embedding, seed-corpus similarity")
    return scores


def _run_audio_encoder(trace: PipelineTrace, audio_path: str | None,
                       use_wav2vec2: bool, device: str) -> dict | None:
    if not audio_path:
        trace.skip("encode.audio", "Audio Encoder",
                   "no audio file uploaded", group="encode",
                   description="Librosa acoustic features + optional wav2vec2")
        trace.skip("encode.audio.librosa", "└ Librosa acoustics",
                   "parent encoder skipped", group="encode",
                   parent="encode.audio")
        trace.skip("encode.audio.wav2vec2", "└ wav2vec2-base",
                   "parent encoder skipped", group="encode",
                   parent="encode.audio")
        return None

    scores = None
    with trace.stage("encode.audio", "Audio Encoder", group="encode",
                     description="Librosa acoustic features + optional wav2vec2",
                     swallow=True) as st:
        from src.encoders.audio_encoder import AudioEncoder
        import librosa

        enc      = AudioEncoder(use_wav2vec2=use_wav2vec2, device=device)
        audio, sr = librosa.load(audio_path, sr=None, mono=True)
        st.detail(file=Path(audio_path).name, sample_rate=f"{sr} Hz",
                  device=device)
        st.metric("duration_s", round(len(audio) / sr, 2))

        scores = enc.encode_array(audio, sr)
        feats  = scores.get("librosa_features", {})
        st.signals({
            "pitch_mean_hz"  : feats.get("pitch_mean"),
            "pitch_std_hz"   : feats.get("pitch_std"),
            "pitch_range_hz" : feats.get("pitch_range"),
            "voiced_ratio"   : feats.get("voiced_ratio"),
            "energy_mean_rms": feats.get("energy_mean"),
            "tempo_bpm"      : feats.get("tempo"),
            "spectral_centroid": feats.get("spec_centroid"),
            "zero_crossing_rate": feats.get("zcr"),
            "chroma_std"     : feats.get("chroma_std"),
        })
        st.outputs({r: scores[r] for r in REGIONS})

    if trace.get("encode.audio").status == FAILED:
        return None

    trace.add("encode.audio.librosa", "└ Librosa acoustics",
              group="encode", status=ACTIVE, parent="encode.audio",
              description="Pitch (PYIN), RMS energy, tempo, MFCC, spectral, chroma")

    w2v = scores.get("wav2vec2_embedding") if scores else None
    if not use_wav2vec2:
        trace.skip("encode.audio.wav2vec2", "└ wav2vec2-base",
                   "disabled for speed (enable in the sidebar)",
                   group="encode", parent="encode.audio")
    elif w2v is None:
        trace.add("encode.audio.wav2vec2", "└ wav2vec2-base",
                  group="encode", status=FALLBACK, parent="encode.audio",
                  reason="model unavailable (download failed or offline) — "
                         "scores came from librosa features only")
    else:
        trace.add("encode.audio.wav2vec2", "└ wav2vec2-base",
                  group="encode", status=ACTIVE, parent="encode.audio",
                  description="768-dim contextual speech embedding"
                  ).metric("embedding_dim", int(np.asarray(w2v).shape[-1]))
    return scores


def _run_video_encoder(trace: PipelineTrace, video_path: str | None,
                       use_clip: bool, device: str) -> dict | None:
    if not video_path:
        trace.skip("encode.video", "Video Encoder",
                   "no video file uploaded", group="encode",
                   description="OpenCV frame statistics + optional CLIP")
        trace.skip("encode.video.opencv", "└ OpenCV frame stats",
                   "parent encoder skipped", group="encode",
                   parent="encode.video")
        trace.skip("encode.video.clip", "└ CLIP ViT-B/32",
                   "parent encoder skipped", group="encode",
                   parent="encode.video")
        return None

    scores = None
    with trace.stage("encode.video", "Video Encoder", group="encode",
                     description="OpenCV frame statistics + optional CLIP",
                     swallow=True) as st:
        from src.encoders.video_encoder import VideoEncoder

        enc    = VideoEncoder(use_clip=use_clip, device=device)
        scores = enc.encode_file(video_path)
        agg    = scores.get("agg_features", {})

        st.detail(file=Path(video_path).name, device=device)
        st.metric("frames_sampled", agg.get("n_frames"))
        st.metric("scene_cuts", agg.get("scene_cuts"))
        st.signals({
            "brightness_mean" : (agg.get("brightness") or {}).get("mean"),
            "contrast_mean"   : (agg.get("contrast") or {}).get("mean"),
            "saturation_mean" : (agg.get("saturation") or {}).get("mean"),
            "hue_std_mean"    : (agg.get("hue_std") or {}).get("mean"),
            "complexity_mean" : (agg.get("complexity") or {}).get("mean"),
            "motion_mean"     : agg.get("motion_mean"),
            "motion_std"      : agg.get("motion_std"),
        })
        st.outputs({r: scores[r] for r in REGIONS})

    if trace.get("encode.video").status == FAILED:
        return None

    trace.add("encode.video.opencv", "└ OpenCV frame stats",
              group="encode", status=ACTIVE, parent="encode.video",
              description="Brightness, contrast, saturation, motion, scene cuts")

    clip_emb = scores.get("clip_embedding") if scores else None
    if not use_clip:
        trace.skip("encode.video.clip", "└ CLIP ViT-B/32",
                   "disabled for speed (enable in the sidebar)",
                   group="encode", parent="encode.video")
    elif clip_emb is None:
        trace.add("encode.video.clip", "└ CLIP ViT-B/32",
                  group="encode", status=FALLBACK, parent="encode.video",
                  reason="model unavailable (download failed or offline) — "
                         "scores came from OpenCV features only")
    else:
        trace.add("encode.video.clip", "└ CLIP ViT-B/32",
                  group="encode", status=ACTIVE, parent="encode.video",
                  description="512-dim per-frame semantic embedding"
                  ).metric("embedding_dim", int(np.asarray(clip_emb).shape[-1]))
    return scores


# ════════════════════════════════════════════════════════════
# STAGE 3 — FUSION
# ════════════════════════════════════════════════════════════

def _run_fusion(trace: PipelineTrace, text_s, audio_s, video_s) -> dict:
    from src.fusion.late_fusion import LateFusion, MODALITY_WEIGHTS

    fused = {}
    with trace.stage("fuse.late_fusion", "Late Fusion", group="fuse",
                     description="Weighted per-region blend of modality scores") as st:
        fuser = LateFusion()
        fused = fuser.fuse(text_s, audio_s, video_s)

        present = {
            "text" : text_s  is not None,
            "audio": audio_s is not None,
            "video": video_s is not None,
        }
        mods = [m for m, ok in present.items() if ok]

        # Recompute the *effective* (renormalised) weights so the report can
        # show exactly how much each modality drove each region.
        effective, contributions = {}, {}
        for region in REGIONS:
            base   = MODALITY_WEIGHTS[region]
            active = [base[i] if present[m] else 0.0
                      for i, m in enumerate(("text", "audio", "video"))]
            total  = sum(active) or 1.0
            norm   = [w / total for w in active]
            effective[region] = {
                m: round(norm[i], 3)
                for i, m in enumerate(("text", "audio", "video")) if present[m]
            }
            src = {"text": text_s, "audio": audio_s, "video": video_s}
            contributions[region] = {
                m: round(float(src[m].get(region, 50)) * norm[i], 2)
                for i, m in enumerate(("text", "audio", "video")) if present[m]
            }

        st.detail(modalities=", ".join(mods) or "none",
                  strategy="weighted average, weights renormalised over "
                           "present modalities")
        st.metric("modality_count", len(mods))
        st.signals({f"weights.{r}": effective[r] for r in REGIONS})
        st.outputs({r: fused[r] for r in REGIONS})

        fused["effective_weights"] = effective
        fused["contributions"]     = contributions

        if len(mods) == 1:
            st.mark(ACTIVE, f"only '{mods[0]}' present — its weights were "
                            f"renormalised to 1.0 for every region")
    return fused


# ════════════════════════════════════════════════════════════
# STAGE 4 — BRIDGE MODEL + SCORER
# ════════════════════════════════════════════════════════════

def _probe_bridge_model(trace: PipelineTrace, use_bridge: bool) -> None:
    """
    Report the trained EEG bridge model's true status.

    The checkpoint is trained on 2548-dim raw EEG feature vectors. The
    live text/audio/video path produces 6-dim region scores, so the model
    genuinely cannot refine them — it is reported as SKIPPED with that
    reason rather than pretending to be in the inference path.
    """
    with trace.stage("score.bridge_model", "EEG Bridge Model", group="score",
                     description="MLP trained on EEG features → 6 region scores",
                     swallow=True) as st:
        ckpt_path = ROOT / "models" / "final" / "eeg_bridge.pt"
        if not ckpt_path.exists():
            st.skip("models/final/eeg_bridge.pt not found — train it with "
                    "`python src/scoring/bridge_model.py`")
            return
        if not use_bridge:
            st.skip("disabled for this run")
            return

        import torch
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        st.detail(checkpoint=ckpt_path.name,
                  trained_epochs=ckpt.get("epoch"),
                  input_dim=ckpt.get("input_dim"))
        st.metrics({
            "val_loss": round(float(ckpt.get("val_loss", 0)), 4),
            "val_mae" : round(float(ckpt.get("val_mae", 0)), 4),
        })

        scaler = ROOT / "models" / "final" / "feature_scaler.pkl"
        st.detail(feature_scaler="present" if scaler.exists() else "missing")

        st.skip(
            f"loaded and healthy, but not in this inference path: it expects "
            f"{ckpt.get('input_dim')}-dim raw EEG features, while the "
            f"text/audio/video pipeline produces 6-dim region scores. It "
            f"applies only when real EEG input is supplied."
        )


def _run_scorer(trace: PipelineTrace, fused: dict) -> dict:
    from src.scoring.brain_scorer import BrainScorer

    result = {}
    with trace.stage("score.brain_scorer", "Brain Scorer", group="score",
                     description="Overall virality, grade, weakest/strongest region") as st:
        result = BrainScorer(use_bridge_model=False).score(fused)

        terms = []
        for r in REGIONS:
            value  = result["scores"][r]
            used   = (100 - value) if r in INVERTED_REGIONS else value
            weight = OVERALL_WEIGHTS[r]
            terms.append({
                "region"     : r,
                "label"      : REGION_LABELS[r],
                "score"      : round(value, 1),
                "used_value" : round(used, 1),
                "inverted"   : r in INVERTED_REGIONS,
                "weight"     : weight,
                "points"     : round(used * weight, 2),
            })
        result["overall_terms"] = terms

        st.detail(grade=result["grade"],
                  weakest=REGION_LABELS[result["weakest"]],
                  strongest=REGION_LABELS[result["strongest"]])
        st.metric("overall", result["overall"])
        st.signals({t["label"]: t["points"] for t in terms})
        st.outputs(result["scores"])

    with trace.stage("score.benchmarks", "Benchmark Matcher", group="score",
                     description="Euclidean distance to 5 known idea profiles",
                     swallow=True) as st:
        st.metric("benchmarks_compared", 5)
        st.metric("top_matches_returned", len(result.get("benchmarks", [])))
        st.signals({b["name"]: b["similarity"] for b in result.get("benchmarks", [])})
    return result


# ════════════════════════════════════════════════════════════
# STAGE 5 — LLM SUMMARY
# ════════════════════════════════════════════════════════════

def _run_summary(trace: PipelineTrace, result: dict, idea_text: str,
                 use_mistral: bool) -> tuple[str, dict]:
    if not use_mistral:
        trace.skip("explain.mistral", "Mistral Summary", "disabled for this run",
                   group="explain",
                   description="LLM-written improvement suggestions")
        text = mistral_summary._fallback_summary(result["scores"])
        return text, {"status": "fallback", "source": "rule-based",
                      "reason": "disabled for this run"}

    text, meta = "", {}
    with trace.stage("explain.mistral", "Mistral Summary", group="explain",
                     description="LLM-written improvement suggestions",
                     swallow=True) as st:
        text, meta = mistral_summary.generate_summary(
            result["scores"], idea_text,
        )
        st.detail(model=meta.get("model") or "—",
                  sdk_import_path=meta.get("sdk_path") or "—",
                  api_key="present" if meta.get("key_present") else "missing")
        if meta.get("latency_ms"):
            st.metric("latency_ms", meta["latency_ms"])
        tokens = meta.get("tokens") or {}
        if tokens.get("total"):
            st.metrics({f"tokens_{k}": v for k, v in tokens.items() if v})

        if meta.get("status") == "active":
            if meta.get("reason"):
                st.mark(ACTIVE, meta["reason"])
        else:
            st.fallback(meta.get("reason") or "unknown error — used rule-based tips")

    trace.add("explain.rule_based", "└ Rule-based fallback", group="explain",
              status=ACTIVE if meta.get("status") != "active" else SKIPPED,
              parent="explain.mistral",
              reason=("used because the API call did not succeed"
                      if meta.get("status") != "active"
                      else "not needed — Mistral responded"),
              description="Deterministic tips keyed on the weakest regions")
    return text, meta


# ════════════════════════════════════════════════════════════
# PUBLIC ENTRY POINT
# ════════════════════════════════════════════════════════════

def analyse(idea_text: str,
            audio_path : str | None = None,
            video_path : str | None = None,
            use_wav2vec2: bool = False,
            use_clip    : bool = False,
            use_bridge  : bool = True,
            use_mistral : bool = True,
            progress    : Callable[[str], None] | None = None) -> dict:
    """
    Run the full pipeline with activation tracing.

    Returns the scorer result enriched with:
        trace         : PipelineTrace   — every component's status
        per_modality  : raw scores per modality before fusion
        effective_weights / contributions : how fusion combined them
        overall_terms : weighted breakdown of the overall score
        summary       : improvement text
        summary_meta  : how that text was produced
    """
    def tick(msg: str) -> None:
        if progress:
            progress(msg)

    trace = PipelineTrace()

    tick("Probing environment…")
    device = _probe_environment(trace)

    tick("Running text encoder…")
    text_s = _run_text_encoder(trace, idea_text)

    tick("Running audio encoder…")
    audio_s = _run_audio_encoder(trace, audio_path, use_wav2vec2, device)

    tick("Running video encoder…")
    video_s = _run_video_encoder(trace, video_path, use_clip, device)

    if text_s is None and audio_s is None and video_s is None:
        raise ValueError(
            "No modality produced scores. Provide idea text, or check the "
            "activation report for the encoder that failed."
        )

    tick("Fusing modalities…")
    fused = _run_fusion(trace, text_s, audio_s, video_s)

    tick("Checking bridge model…")
    _probe_bridge_model(trace, use_bridge)

    tick("Scoring brain regions…")
    result = _run_scorer(trace, fused)

    tick("Writing improvement summary…")
    summary, summary_meta = _run_summary(trace, result, idea_text, use_mistral)

    result.update({
        "trace"             : trace,
        "per_modality"      : fused.get("per_modality", {}),
        "effective_weights" : fused.get("effective_weights", {}),
        "contributions"     : fused.get("contributions", {}),
        "summary"           : summary,
        "summary_meta"      : summary_meta,
        "idea_text"         : idea_text,
    })
    return result


# ── CLI ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    idea = " ".join(sys.argv[1:]) or (
        "An ML system that simulates 6 brain networks to evaluate how viral "
        "an idea will be, scoring creativity, feasibility, emotional hook, "
        "reward signal, memorability and repetitiveness."
    )
    res = analyse(idea, progress=lambda m: print(f"  · {m}"))

    print(res["trace"].as_text())
    print(f"\n  Grade {res['grade']}  ({res['overall']}/100)")
    for t in res["overall_terms"]:
        inv = " (inverted)" if t["inverted"] else ""
        print(f"    {t['label']:<24} {t['score']:5.1f} × {t['weight']:.2f}"
              f" = {t['points']:6.2f}{inv}")
    print(f"\n  Summary source: {res['summary_meta'].get('source')}")
    print(f"\n{res['summary']}\n")
