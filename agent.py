"""Google ADK entrypoint exposing native `Workflow` (`root_agent`) and `app`."""

from __future__ import annotations

import os

from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps.app import App, EventsCompactionConfig
from google.adk.plugins.context_filter_plugin import ContextFilterPlugin
from google.adk.plugins.reflect_retry_tool_plugin import ReflectAndRetryToolPlugin
from google.adk.plugins.save_files_as_artifacts_plugin import SaveFilesAsArtifactsPlugin

from .agents.research_agents import build_research_workflow
from .config import ResearchConfig, ensure_data_dirs, ensure_environment_loaded
from .plugins.research_guard import QuotaGuardPlugin
from .storage.evidence_store import ResearchEvidenceStore


ensure_environment_loaded()
ensure_data_dirs()

_cfg = ResearchConfig()
_store = ResearchEvidenceStore()

root_agent = build_research_workflow(_cfg)

app = App(
    name="research_system",
    root_agent=root_agent,
    plugins=[
        QuotaGuardPlugin(store=_store, cfg=_cfg),
        ReflectAndRetryToolPlugin(max_retries=3, throw_exception_if_retry_exceeded=False),
        ContextFilterPlugin(num_invocations_to_keep=12),
        SaveFilesAsArtifactsPlugin(),
    ],
    events_compaction_config=EventsCompactionConfig(
        compaction_interval=8,
        overlap_size=2,
    ),
    context_cache_config=(
        ContextCacheConfig(cache_intervals=10, ttl_seconds=1800)
        if os.getenv("ADK_ENABLE_CONTEXT_CACHE", "false").lower() == "true"
        else None
    ),
)
