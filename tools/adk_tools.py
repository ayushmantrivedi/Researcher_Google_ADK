"""Stateful ADK FunctionTools connecting agents to DAG lock, Hybrid RAG, search, quant, and MeTTa."""

from __future__ import annotations

import json
import uuid
from typing import Any

from google.adk.tools import ToolContext
from google.genai import types

from ..config import ResearchConfig
from ..dag_compiler import (
    DAGValidationError,
    build_default_research_dag,
    is_query_on_trajectory,
    validate_and_sort_dag,
)
from ..metta_bridge import MettaResearchAuditor
from ..plugins.research_guard import get_quota_summary
from ..schemas import (
    ClaimRecord,
    ConflictKind,
    ConflictRecord,
    DAGNode,
    ResearchDirectionDAG,
    ScreeningEntry,
)
from ..storage.evidence_store import ResearchEvidenceStore
from .quant_tools import summarize_numeric_series, verify_metric_expression
from .rag_tools import hybrid_search_local_corpus, ingest_local_document
from .search_tools import (
    fetch_and_compress_url,
    search_arxiv_papers,
    search_openalex_works,
    search_web_ddg,
)


def _get_store() -> ResearchEvidenceStore:
    return ResearchEvidenceStore()


def _ensure_run_id(tool_context: ToolContext) -> str:
    run_id = tool_context.state.get("run_id")
    if not run_id:
        run_id = f"run_{uuid.uuid4().hex[:10]}"
        tool_context.state["run_id"] = run_id
    return str(run_id)


def _get_active_dag(tool_context: ToolContext) -> ResearchDirectionDAG | None:
    raw = tool_context.state.get("research_dag")
    if not raw:
        return None
    if isinstance(raw, ResearchDirectionDAG):
        return raw
    return ResearchDirectionDAG.model_validate(raw)


def compile_research_dag(
    goal: str,
    include_local_rag: bool = True,
    custom_nodes_json: str = "",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Compile and cycle-check the immutable ResearchDirectionDAG for the session.

    Args:
        goal: Clear statement of the research question or hypothesis to investigate.
        include_local_rag: Whether to include a local workspace RAG branch.
        custom_nodes_json: Optional JSON list of DAGNode dicts; leave empty for default 4-branch DAG.
    """
    if tool_context is None:
        run_id = f"run_{uuid.uuid4().hex[:10]}"
    else:
        run_id = f"run_{uuid.uuid4().hex[:10]}"
        tool_context.state["run_id"] = run_id
        tool_context.state["audit_round"] = 0

    try:
        if custom_nodes_json.strip():
            raw_nodes = json.loads(custom_nodes_json)
            nodes = [DAGNode.model_validate(n) for n in raw_nodes]
            dag = validate_and_sort_dag(
                ResearchDirectionDAG(
                    run_id=run_id,
                    research_goal=goal,
                    hypothesis_or_focus=goal,
                    nodes=nodes,
                )
            )
        else:
            dag = build_default_research_dag(
                run_id=run_id,
                goal=goal,
                include_local_rag=include_local_rag,
            )
    except (json.JSONDecodeError, DAGValidationError, Exception) as exc:
        return {"ok": False, "error": f"Invalid ResearchDirectionDAG: {exc}"}

    store = _get_store()
    auditor = MettaResearchAuditor(store=store)
    auditor.lock_direction_dag(dag)

    dag_dict = dag.model_dump()
    if tool_context is not None:
        tool_context.state["research_dag"] = dag_dict
    return {
        "ok": True,
        "run_id": run_id,
        "topological_order": dag.topological_order,
        "dag": dag_dict,
    }


def ingest_document_to_rag(
    file_path: str,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Index a local PDF, Markdown, or TXT file into SQLite FTS5 + embedded Qdrant."""
    run_id = _ensure_run_id(tool_context) if tool_context is not None else "global_corpus"
    return ingest_local_document(file_path=file_path, run_id=run_id, store=_get_store())


def search_web_and_papers_tool(
    query: str,
    dag_node_id: str = "N1_PRIMARY_LIT",
    include_web: bool = True,
    include_arxiv: bool = True,
    include_openalex: bool = True,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Search live web and academic APIs while enforcing the DAG trajectory lock.

    All retrieved hits are preserved with status UNREVIEWED (Zero Early Pruning).
    """
    store = _get_store()
    cfg = ResearchConfig()
    run_id = _ensure_run_id(tool_context) if tool_context is not None else "default_run"
    dag = _get_active_dag(tool_context) if tool_context is not None else None

    if dag is not None:
        node = next((n for n in dag.nodes if n.node_id == dag_node_id), None)
        if node is None:
            return {
                "ok": False,
                "error": f"Unknown dag_node_id '{dag_node_id}'. Allowed: {[n.node_id for n in dag.nodes]}",
            }
        on_track, reason = is_query_on_trajectory(query, node)
        if not on_track:
            store.log_screening(
                ScreeningEntry(
                    run_id=run_id,
                    dag_node_id=dag_node_id,
                    source_id="QUERY_BLOCKED",
                    query=query,
                    decision="TRAJECTORY_LOCK_BLOCKED",
                    reason=reason,
                )
            )
            return {
                "ok": False,
                "trajectory_locked": True,
                "error": reason,
                "hint": f"Anchor your query with DAG keywords: {node.allowed_keywords}",
            }

    bundle: dict[str, Any] = {"ok": True, "run_id": run_id, "dag_node_id": dag_node_id}
    if include_arxiv:
        bundle["arxiv"] = search_arxiv_papers(
            query=query,
            run_id=run_id,
            dag_node_id=dag_node_id,
            max_results=cfg.top_k_web_results,
            store=store,
            cfg=cfg,
        )
    if include_openalex:
        bundle["openalex"] = search_openalex_works(
            query=query,
            run_id=run_id,
            dag_node_id=dag_node_id,
            max_results=cfg.top_k_web_results,
            store=store,
            cfg=cfg,
        )
    if include_web:
        bundle["web"] = search_web_ddg(
            query=query,
            run_id=run_id,
            dag_node_id=dag_node_id,
            max_results=cfg.top_k_web_results,
            store=store,
            cfg=cfg,
        )
    return bundle


async def fetch_webpage_tool(
    url: str,
    focus_query: str,
    dag_node_id: str = "N1_PRIMARY_LIT",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Fetch webpage text, save it via ADK FileArtifactService, and return compressed excerpt."""
    run_id = _ensure_run_id(tool_context) if tool_context is not None else "default_run"
    result = fetch_and_compress_url(
        url=url,
        focus_query=focus_query,
        run_id=run_id,
        dag_node_id=dag_node_id,
        store=_get_store(),
    )
    if result.get("ok") and tool_context is not None:
        try:
            full_path = result.get("artifact_path")
            if full_path:
                from pathlib import Path

                txt = Path(full_path).read_text(encoding="utf-8", errors="ignore")
                version = await tool_context.save_artifact(
                    filename=f"{result['source_id']}.txt",
                    artifact=types.Part.from_text(text=txt),
                )
                result["adk_artifact_name"] = f"{result['source_id']}.txt"
                result["adk_artifact_version"] = version
        except Exception:
            # Artifact service may be absent in lightweight unit/in-memory runs.
            pass
    return result


def search_local_corpus_tool(
    query: str,
    top_k: int = 5,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Run hybrid FTS5 + Qdrant RRF search across ingested local PDFs and notes."""
    _ = tool_context
    return hybrid_search_local_corpus(query=query, top_k=top_k, store=_get_store())


def record_claim_and_conflict(
    claim_id: str,
    dag_node_id: str,
    topic: str,
    statement: str,
    source_id: str,
    quote: str,
    derived_from_claim_id: str = "",
    conflict_with_claim_id: str = "",
    conflict_kind: str = "",
    conflict_summary: str = "",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Record an atomic claim anchored to a source_id and verbatim quote, plus optional conflict."""
    store = _get_store()
    run_id = _ensure_run_id(tool_context) if tool_context is not None else "default_run"

    claim = ClaimRecord(
        claim_id=claim_id.strip(),
        run_id=run_id,
        dag_node_id=dag_node_id,
        topic=topic.strip(),
        statement=statement.strip(),
        source_id=source_id.strip(),
        derived_from_claim_id=derived_from_claim_id.strip() or None,
        quote=quote.strip(),
        entailment="UNCHECKED",
        status="UNREVIEWED",
    )
    store.upsert_claim(claim)

    recorded_conflict = None
    if conflict_with_claim_id.strip():
        valid_kinds: set[ConflictKind] = {
            "empirical_contradiction",
            "scope_divergence",
            "temporal_update",
        }
        kind: ConflictKind = (
            conflict_kind.strip()  # type: ignore[assignment]
            if conflict_kind.strip() in valid_kinds
            else "empirical_contradiction"
        )
        conf = ConflictRecord(
            conflict_id=f"CONF_{claim.claim_id}_{conflict_with_claim_id.strip()}",
            run_id=run_id,
            claim_a_id=claim.claim_id,
            claim_b_id=conflict_with_claim_id.strip(),
            kind=kind,
            summary=conflict_summary.strip() or "Conflicting evidence flagged by scout/auditor.",
        )
        store.add_conflict(conf)
        recorded_conflict = conf.model_dump()

    return {"ok": True, "claim": claim.model_dump(), "conflict": recorded_conflict}


def verify_quant_metric_tool(
    expression: str,
    claim_id: str = "",
    expected_value: float | None = None,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Verify an arithmetic or percentage calculation in a claim using safe AST evaluation."""
    res = verify_metric_expression(expression=expression, expected_value=expected_value)
    if claim_id.strip() and res.get("ok") and res.get("matches_claim", True) and tool_context is not None:
        run_id = _ensure_run_id(tool_context)
        store = _get_store()
        for clm in store.list_claims(run_id):
            if clm.claim_id == claim_id.strip():
                clm.quant_verified = True
                store.upsert_claim(clm)
                break
    return res


def summarize_metrics_tool(values: list[float], label: str = "metric") -> dict[str, Any]:
    """Compute mean, median, stdev, min, and max across a list of numerical findings."""
    return summarize_numeric_series(values=values, label=label)


def run_metta_recursive_audit(tool_context: ToolContext | None = None) -> dict[str, Any]:
    """Execute MeTTa's zero-token recursive provenance audit, bridge rescue, and policy self-updates."""
    store = _get_store()
    run_id = _ensure_run_id(tool_context) if tool_context is not None else "default_run"
    dag = _get_active_dag(tool_context) if tool_context is not None else None
    if dag is None:
        dag = build_default_research_dag(run_id=run_id, goal="General audit", include_local_rag=True)

    prev_round = int(tool_context.state.get("audit_round", 0)) if tool_context is not None else 0
    round_num = prev_round + 1
    auditor = MettaResearchAuditor(store=store)
    report = auditor.run_recursive_audit(run_id=run_id, dag=dag, round_num=round_num)

    if tool_context is not None:
        tool_context.state["audit_round"] = round_num
        tool_context.state["latest_audit_report"] = report
    return report


def get_research_ledger_summary(
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Return audited sources (CORE, RESCUED_CONFOUNDER, VERIFIED_ADJACENT), claims, conflicts, and diffs."""
    return build_ledger_summary(
        run_id=_ensure_run_id(tool_context) if tool_context is not None else "default_run",
        audit_round=tool_context.state.get("audit_round", 0) if tool_context else 0,
        store=_get_store(),
    )


def build_ledger_summary(
    run_id: str,
    audit_round: int = 0,
    store: ResearchEvidenceStore | None = None,
) -> dict[str, Any]:
    """Internal helper returning audited sources, claims, conflicts, and diffs for a given store."""
    store = store or _get_store()
    sources = store.list_sources(run_id)
    claims = store.list_claims(run_id)
    conflicts = store.list_conflicts(run_id)
    screening = store.list_screening_log(run_id)
    rule_diffs = store.list_rule_diffs(run_id)
    return {
        "run_id": run_id,
        "audit_round": audit_round,
        "core_sources": [s.model_dump() for s in sources if s.status == "CORE_EVIDENCE"][:15],
        "core_sources_total": sum(1 for s in sources if s.status == "CORE_EVIDENCE"),
        "rescued_confounders": [s.model_dump() for s in sources if s.status == "RESCUED_CONFOUNDER"][:12],
        "adjacent_archive": [s.model_dump() for s in sources if s.status == "VERIFIED_ADJACENT"][:12],
        "unreviewed_sources": [s.model_dump() for s in sources if s.status == "UNREVIEWED"][:8],
        "claims": [c.model_dump() for c in claims][:20],
        "claims_total": len(claims),
        "conflicts": [cf.model_dump() for cf in conflicts][:12],
        "screening_log_count": len(screening),
        "screening_log_tail": [sc.model_dump() for sc in screening[-10:]],
        "rule_diffs": [rd.model_dump() for rd in rule_diffs],
        "quota_today": get_quota_summary(store),
    }


def get_quota_summary_tool() -> dict[str, Any]:
    """Return today's tracked provider API calls and estimated token counts."""
    return get_quota_summary(_get_store())


def render_verified_ledger_markdown(
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Deterministically render verified SQLite tables so the LLM never swaps source IDs."""
    run_id = _ensure_run_id(tool_context) if tool_context is not None else "default_run"
    audit_round = int(tool_context.state.get("audit_round", 0)) if tool_context else 0
    return render_ledger_markdown_for_store(run_id=run_id, audit_round=audit_round, store=_get_store())


def render_ledger_markdown_for_store(
    run_id: str,
    audit_round: int = 0,
    store: ResearchEvidenceStore | None = None,
) -> dict[str, Any]:
    """Internal helper rendering verified SQLite tables for any ResearchEvidenceStore."""
    summary = build_ledger_summary(run_id=run_id, audit_round=audit_round, store=store)

    def _esc(val: str) -> str:
        return val.replace("|", "\\|").replace("\n", " ").strip()

    conf_lines = [
        "| source_id | title | url | status | rationale |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for s in summary["rescued_confounders"][:12]:
        conf_lines.append(
            f"| `{s['source_id']}` | {_esc(s['title'][:80])} | {s['url_or_path']} | `{s['status']}` | {_esc(s['audit_rationale'])} |"
        )
    if len(conf_lines) == 2:
        conf_lines.append("| — | None | — | — | No unreviewed confounders required rescue. |")

    tension_lines = [
        "| conflict_id | kind | claim_a | claim_b | summary |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for cf in summary["conflicts"][:12]:
        tension_lines.append(
            f"| `{cf['conflict_id']}` | `{cf['kind']}` | `{cf['claim_a_id']}` | `{cf['claim_b_id']}` | {_esc(cf['summary'][:140])} |"
        )
    if len(tension_lines) == 2:
        tension_lines.append("| — | — | — | — | No explicit inter-claim conflicts detected. |")

    claim_lines = [
        "| claim_id | source_id | entailment | quant_verified | quote |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for c in summary["claims"][:20]:
        claim_lines.append(
            f"| `{c['claim_id']}` | `{c['source_id']}` | `{c['entailment']}` | `{c['quant_verified']}` | {_esc(c['quote'][:160])} |"
        )

    diff_lines = [
        "| round | action | atom | reason |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for rd in summary["rule_diffs"]:
        diff_lines.append(
            f"| {rd['round_num']} | `{rd['action']}` | `{_esc(rd['atom'])}` | {_esc(rd['reason'])} |"
        )
    if len(diff_lines) == 2:
        diff_lines.append("| — | — | — | No PolicySpace mutations triggered. |")

    adj_lines = [
        "| source_id | title | url | audit_rationale |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for s in summary["adjacent_archive"][:12]:
        adj_lines.append(
            f"| `{s['source_id']}` | {_esc(s['title'][:80])} | {s['url_or_path']} | {_esc(s['audit_rationale'])} |"
        )
    if len(adj_lines) == 2:
        adj_lines.append("| — | None | — | All screened sources linked to active topic/claims. |")

    markdown = "\n\n".join(
        [
            f"### Deterministic SQLite Ledger (`{summary['run_id']}`)\n"
            f"- Core sources: {summary['core_sources_total']}\n"
            f"- Rescued confounders: {len(summary['rescued_confounders'])}\n"
            f"- Adjacent archive: {len(summary['adjacent_archive'])}\n"
            f"- Screened log entries: {summary['screening_log_count']}\n"
            f"- Claims audited: {summary['claims_total']}\n"
            f"- Conflicts detected: {len(summary['conflicts'])}\n"
            f"- MeTTa rule diffs: {len(summary['rule_diffs'])}",
            "#### Verified Rescued Confounders\n" + "\n".join(conf_lines),
            "#### Verified Evidence Tension Map\n" + "\n".join(tension_lines),
            "#### Verified Claim-to-Quote Audit Matrix\n" + "\n".join(claim_lines),
            "#### Verified MeTTa Rule-Evolution Diff Log\n" + "\n".join(diff_lines),
            "#### Preserved Adjacent Findings Archive\n" + "\n".join(adj_lines),
        ]
    )
    return {"ok": True, "run_id": summary["run_id"], "markdown": markdown}
