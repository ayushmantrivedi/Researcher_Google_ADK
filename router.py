"""Model routing and FallbackModel cascades for free-tier + local OSS resilience."""

from __future__ import annotations

import os

from google.adk.models import BaseLlm, FallbackModel, Gemini, LiteLlm
from google.genai import types

from .config import ResearchConfig


def _gemini_with_timeout(model_name: str) -> Gemini:
    return Gemini(
        model=model_name,
        client_kwargs={"http_options": types.HttpOptions(timeout=60000)},
        retry_options=types.HttpRetryOptions(initial_delay=2.0, attempts=1),
    )


def build_reasoning_model(cfg: ResearchConfig) -> BaseLlm | str:
    """Build the primary planning/synthesis/audit model with automatic failover.

    Uses Google AI Studio free tier first for reliable structured tool calling,
    failing over across distinct per-model Gemini RPM buckets, Groq, and optional Ollama.
    """
    candidates: list[str | BaseLlm] = [_gemini_with_timeout(cfg.gemini_primary_model)]

    if cfg.gemini_secondary_model and cfg.gemini_secondary_model != cfg.gemini_primary_model:
        candidates.append(_gemini_with_timeout(cfg.gemini_secondary_model))

    if os.getenv("GROQ_API_KEY"):
        candidates.append(LiteLlm(model=cfg.groq_worker_model))

    if os.getenv("ADK_ENABLE_OLLAMA_FALLBACK", "false").lower() == "true":
        candidates.append(
            LiteLlm(model=cfg.ollama_fallback_model, api_base=cfg.ollama_api_base)
        )

    return candidates[0] if len(candidates) == 1 else FallbackModel(models=candidates)


def build_worker_model(cfg: ResearchConfig) -> BaseLlm | str:
    """Build the fast worker model for short pre-filtered extraction turns.

    Uses Groq first when GROQ_API_KEY is configured (keeping chunks <= 1800 tokens),
    otherwise starts on a secondary Gemini model bucket so scouts don't collide with
    the coordinator/planner's 5-RPM free-tier bucket.
    """
    candidates: list[str | BaseLlm] = []

    if os.getenv("GROQ_API_KEY"):
        candidates.append(LiteLlm(model=cfg.groq_worker_model))

    if cfg.gemini_secondary_model and cfg.gemini_secondary_model != cfg.gemini_primary_model:
        candidates.append(_gemini_with_timeout(cfg.gemini_secondary_model))

    candidates.append(_gemini_with_timeout(cfg.gemini_primary_model))

    if os.getenv("ADK_ENABLE_OLLAMA_FALLBACK", "false").lower() == "true":
        candidates.append(
            LiteLlm(model=cfg.ollama_fallback_model, api_base=cfg.ollama_api_base)
        )

    return candidates[0] if len(candidates) == 1 else FallbackModel(models=candidates)
