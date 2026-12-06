"""Native Google ADK Workflow graph: Strict Outer-DAG + Isolated MeTTa Audit Cycle."""

from __future__ import annotations

import os
import re
from typing import Any
import uuid

from google.adk.agents import Context
from google.adk.agents.llm_agent import LlmAgent
from google.adk.events.event import Event
from google.adk.tools import load_artifacts, load_memory
from google.adk.workflow import JoinNode, RetryConfig, Workflow, node

from ..config import ResearchConfig
from ..dag_compiler import build_default_research_dag
from ..metta_bridge import MettaResearchAuditor
from ..router import build_reasoning_model, build_worker_model
from ..storage.evidence_store import ResearchEvidenceStore
from ..tools.adk_tools import (
    fetch_webpage_tool,
    get_research_ledger_summary,
    record_claim_and_conflict,
    render_verified_ledger_markdown,
    search_local_corpus_tool,
    search_web_and_papers_tool,
    summarize_metrics_tool,
    verify_quant_metric_tool,
)
from ..tools.rag_tools import ingest_local_document
from ..tools.search_tools import build_optional_mcp_toolsets


_ACTIONABLE_AUDIT_FLAGS = frozenset(
    {"UNSUPPORTED_QUOTE", "SECONDARY_ONLY", "NEEDS_QUANT_CHECK", "CIRCULAR_CITATION"}
)


def _extract_goal_and_files(raw_input: Any) -> tuple[str, list[str]]:
    text = str(raw_input or "").strip()
    if hasattr(raw_input, "parts"):
        text = " ".join(getattr(p, "text", "") or "" for p in raw_input.parts).strip()
    files = re.findall(r"(?:--file|file:)\s*\"?([^\s\"]+\.(?:pdf|md|txt))\"?", text, re.I)
    cleaned_goal = re.sub(r"(?:--file|file:)\s*\"?[^\s\"]+\.(?:pdf|md|txt)\"?", "", text, flags=re.I).strip()
    return cleaned_goal or text or "General scientific investigation", files


def build_research_workflow(cfg: ResearchConfig | None = None) -> Workflow:
    """Build the native ADK Workflow enforcing Outer-DAG trajectory lock and Stage 3 MeTTa cycle."""
    cfg = cfg or ResearchConfig()
    reasoning_model = build_reasoning_model(cfg)
    worker_model = build_worker_model(cfg)
    optional_mcp = build_optional_mcp_toolsets(cfg)

    extra_search_tools: list[Any] = []
    if os.getenv("ADK_USE_GOOGLE_SEARCH_TOOL", "false").lower() == "true":
        from google.adk.tools.google_search_agent_tool import (
            GoogleSearchAgentTool,
            create_google_search_agent,
        )

        extra_search_tools.append(
            GoogleSearchAgentTool(create_google_search_agent(cfg.gemini_secondary_model))
        )

    @node(name="compile_dag_node")
    def compile_dag_node(ctx: Context, node_input: Any = None) -> Event:
        """Stage 0 (0 LLM tokens): Compile, cycle-check, and lock the ResearchDirectionDAG."""
        goal, inline_files = _extract_goal_and_files(node_input)
        run_id = f"run_{uuid.uuid4().hex[:10]}"
        store = ResearchEvidenceStore()

        for fp in inline_files:
            ingest_local_document(file_path=fp, run_id=run_id, store=store)

        dag = build_default_research_dag(run_id=run_id, goal=goal, include_local_rag=True)
        auditor = MettaResearchAuditor(store=store, cfg=cfg)
        auditor.lock_direction_dag(dag)

        ctx.state["run_id"] = run_id
        ctx.state["audit_round"] = 0
        ctx.state["research_dag"] = dag.model_dump()

        scout_prompt = (
            f"Research Goal: {goal}\n"
            f"Run ID: {run_id}\n"
            f"Locked Topological Order: {dag.topological_order}\n"
            f"Scope Keywords: {dag.nodes[0].allowed_keywords}"
        )
        return Event(output=scout_prompt)

    # Stage 1: Forward-only parallel scouts (trajectory-locked, zero early pruning)
    literature_web_scout = LlmAgent(
        name="literature_web_scout",
        model=worker_model,
        include_contents="none",
        description="Gathers primary academic papers (arXiv, OpenAlex) and authoritative web sources.",
        instruction=(
            "You are the Primary Literature & Web Scout for DAG node N1_PRIMARY_LIT. "
            "Run AT MOST 1 `search_web_and_papers_tool` call with `dag_node_id='N1_PRIMARY_LIT'` "
            "using keywords from the prompt, and AT MOST 1 `fetch_webpage_tool` call on the top "
            "primary URL. Optionally record up to 2 atomic claims via `record_claim_and_conflict`, "
            "then summarize concisely and stop."
        ),
        tools=[
            search_web_and_papers_tool,
            fetch_webpage_tool,
            record_claim_and_conflict,
            *extra_search_tools,
            *optional_mcp,
        ],
    )

    counter_evidence_scout = LlmAgent(
        name="counter_evidence_scout",
        model=worker_model,
        include_contents="none",
        description="Hunts for replication failures, criticisms, and contradictory benchmarks.",
        instruction=(
            "You are the Adversarial Counter-Evidence Scout for DAG node N2_COUNTER_EVIDENCE. "
            "Run AT MOST 1 `search_web_and_papers_tool` call with `dag_node_id='N2_COUNTER_EVIDENCE'` "
            "targeting limitations, failure modes, and opposing benchmarks. Optionally record up to 2 "
            "atomic claims via `record_claim_and_conflict`, then summarize concisely and stop."
        ),
        tools=[
            search_web_and_papers_tool,
            fetch_webpage_tool,
            record_claim_and_conflict,
        ],
    )

    local_corpus_agent = LlmAgent(
        name="local_corpus_agent",
        model=worker_model,
        include_contents="none",
        description="Searches private uploaded PDFs, ADK artifacts, and past session memory.",
        instruction=(
            "You are the Local Corpus Hybrid RAG Agent for DAG node N3_LOCAL_CORPUS. "
            "Query `search_local_corpus_tool` for the research goal, and check `load_artifacts` or "
            "`load_memory` if files or prior notes are referenced. If matching chunks exist, record "
            "atomic claims with exact quotes via `record_claim_and_conflict` "
            "(`dag_node_id='N3_LOCAL_CORPUS'`). Otherwise state that the local corpus has no matches."
        ),
        tools=[search_local_corpus_tool, load_artifacts, load_memory, record_claim_and_conflict],
    )

    scouts_join = JoinNode(name="scouts_join")

    # Stage 3: THE ONLY PERMITTED CYCLE — MeTTa Recursive Audit Node + Conditional Skeptic Repair
    @node(name="metta_audit_node")
    def metta_audit_node(ctx: Context, node_input: Any = None) -> Event:
        """Stage 3 (0 LLM tokens): MeTTa recursive audit, confounder rescue, and rule self-updates."""
        _ = node_input
        store = ResearchEvidenceStore()
        run_id = str(ctx.state.get("run_id") or "default_run")
        raw_dag = ctx.state.get("research_dag")
        if raw_dag:
            from ..schemas import ResearchDirectionDAG

            dag = ResearchDirectionDAG.model_validate(raw_dag)
        else:
            dag = build_default_research_dag(run_id=run_id, goal="General audit")

        round_num = int(ctx.state.get("audit_round", 0)) + 1
        ctx.state["audit_round"] = round_num

        auditor = MettaResearchAuditor(store=store, cfg=cfg)
        report = auditor.run_recursive_audit(run_id=run_id, dag=dag, round_num=round_num)
        ctx.state["latest_audit_report"] = report

        actionable = [
            f for f in report.get("flags", []) if f.get("flag_type") in _ACTIONABLE_AUDIT_FLAGS
        ]
        if actionable and round_num < 2:
            repair_prompt = (
                f"Audit Round {round_num} for Run `{run_id}` found {len(actionable)} actionable flags:\n"
                f"{actionable[:4]}\n"
                "Do at most 1-2 tool calls to verify numeric/unsupported claims and finish concisely."
            )
            return Event(output=repair_prompt, route="repair")

        synth_prompt = (
            f"All Stage 3 MeTTa audits completed for Run `{run_id}` at round {round_num}. "
            f"Source counts: {report.get('source_counts')}, Conflicts: {report.get('conflicts_detected')}. "
            "Generate the final audited research report now."
        )
        return Event(output=synth_prompt, route="synthesize")

    skeptic_auditor = LlmAgent(
        name="skeptic_auditor",
        model=worker_model,
        include_contents="none",
        description="Targeted audit-repair worker verifying numeric or unsupported claims.",
        instruction=(
            "You are the Skeptic & Grounding Auditor inside the Stage 3 repair cycle. "
            "Read the actionable audit flags in the prompt:\n"
            "- Make AT MOST 2 tool calls total in this turn: e.g. 1 `verify_quant_metric_tool` call "
            "for `NEEDS_QUANT_CHECK`, or 1 `fetch_webpage_tool` / `record_claim_and_conflict` call "
            "for `SECONDARY_ONLY` / `UNSUPPORTED_QUOTE`.\n"
            "Never invent new off-topic research branches. Summarize repairs concisely and stop."
        ),
        tools=[
            verify_quant_metric_tool,
            summarize_metrics_tool,
            search_web_and_papers_tool,
            fetch_webpage_tool,
            record_claim_and_conflict,
        ],
    )

    # Stage 4: Forward Terminal Synthesizer
    terminal_synthesizer = LlmAgent(
        name="terminal_synthesizer",
        model=reasoning_model,
        include_contents="none",
        description="Synthesizes the audited report, Claim Matrix, Tension Map, Rule Diffs, and Adjacent Archive.",
        instruction=(
            "You are Stage 4 (Terminal Synthesizer). Always call BOTH `get_research_ledger_summary` "
            "and `render_verified_ledger_markdown` first. Write a crisp **Executive Synthesis** "
            "citing only `[source_id]` values present in the verified ledger, and then append the "
            "exact Markdown returned by `render_verified_ledger_markdown` verbatim as rendered "
            "Markdown (do NOT wrap it inside triple-backtick ```markdown fences)."
        ),
        tools=[
            get_research_ledger_summary,
            render_verified_ledger_markdown,
            load_artifacts,
            load_memory,
        ],
    )

    return Workflow(
        name="outer_dag_research_workflow",
        description=(
            "Native Google ADK Workflow enforcing an immutable Outer-DAG research trajectory "
            "with an isolated MeTTa recursive-auditing cycle."
        ),
        retry_config=RetryConfig(max_attempts=2, initial_delay=2.0),
        max_concurrency=cfg.max_parallel_workers,
        edges=[
            (
                "START",
                compile_dag_node,
                (literature_web_scout, counter_evidence_scout, local_corpus_agent),
                scouts_join,
                metta_audit_node,
            ),
            # THE ONLY CYCLE IN THE SYSTEM: Stage 3 MeTTa Audit Gate <-> Skeptic Repair
            (metta_audit_node, {"repair": skeptic_auditor, "synthesize": terminal_synthesizer}),
            (skeptic_auditor, metta_audit_node),
        ],
    )
