"""ADK BasePlugin tracking provider quotas, model call caps, and async RPM pacing."""

from __future__ import annotations

import asyncio
from collections import deque
import logging
import time
from typing import Any, Optional

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.genai import types

from ..config import ResearchConfig
from ..storage.evidence_store import ResearchEvidenceStore


logger = logging.getLogger("research_system.quota_guard")


def _infer_provider(model_name: str | None) -> str:
    name = (model_name or "").lower()
    if name.startswith("groq/"):
        return "groq"
    if name.startswith("openrouter/"):
        return "openrouter"
    if name.startswith("ollama"):
        return "ollama"
    if "gemini" in name or "gemma" in name:
        return "google_ai_studio"
    return "other"


class QuotaGuardPlugin(BasePlugin):
    """Tracks per-provider RPD/TPM estimates, paces free-tier RPM, and caps calls per run."""

    def __init__(
        self,
        store: ResearchEvidenceStore,
        cfg: ResearchConfig,
    ) -> None:
        super().__init__(name="quota_guard")
        self.store = store
        self.cfg = cfg
        self._lock = asyncio.Lock()
        self._model_windows: dict[str, deque[float]] = {}

    async def _pace_model_rpm(self, provider: str, model_key: str) -> None:
        if provider != "google_ai_studio" or self.cfg.gemini_free_rpm_cap <= 0:
            return
        while True:
            wait_seconds = 0.0
            async with self._lock:
                now = time.monotonic()
                window = self._model_windows.setdefault(model_key, deque())
                while window and now - window[0] >= 60.0:
                    window.popleft()
                if len(window) < self.cfg.gemini_free_rpm_cap:
                    window.append(now)
                    return
                wait_seconds = max(0.25, 60.5 - (now - window[0]))
            logger.info("Free-tier RPM pacer sleeping %.1fs for %s.", wait_seconds, model_key)
            await asyncio.sleep(wait_seconds)

    async def before_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> Optional[LlmResponse]:
        calls = int(callback_context.state.get("model_call_count", 0))
        if calls >= self.cfg.max_model_calls_per_run:
            logger.warning(
                "Run budget cap (%s calls) reached; short-circuiting model call.",
                self.cfg.max_model_calls_per_run,
            )
            return LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part.from_text(
                            text=(
                                "Model call budget cap reached for this run. "
                                "Proceed immediately to synthesis using verified evidence in the store."
                            )
                        )
                    ],
                )
            )

        callback_context.state["model_call_count"] = calls + 1
        model_key = str(llm_request.model or "unknown")
        provider = _infer_provider(model_key)
        await self._pace_model_rpm(provider, model_key)

        est_chars = sum(
            len(part.text or "")
            for content in (llm_request.contents or [])
            for part in (content.parts or [])
        )
        self.store.record_quota(provider=provider, est_tokens=max(1, est_chars // 4))
        return None

    async def after_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> Optional[LlmResponse]:
        usage = getattr(llm_response, "usage_metadata", None)
        if usage is not None:
            total = int(getattr(usage, "total_token_count", 0) or 0)
            prev = int(callback_context.state.get("reported_total_tokens", 0))
            callback_context.state["reported_total_tokens"] = prev + total
        return None


def get_quota_summary(store: ResearchEvidenceStore) -> dict[str, Any]:
    """Return today's logged provider call and estimated token counts."""
    return store.get_today_quota()
