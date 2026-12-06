"""Verification suite for Outer-DAG lock, MeTTa recursive auditing, RAG, quant, and ADK App loading."""

from __future__ import annotations

from pathlib import Path
import pytest

from google.adk.apps.app import App
from google.adk.cli.utils.agent_loader import AgentLoader
from google.adk.evaluation.eval_config import EvalConfig
from google.adk.evaluation.eval_set import EvalSet
from google.adk.workflow import Workflow

from research_system.config import ResearchConfig
from research_system.dag_compiler import (
    DAGValidationError,
    build_default_research_dag,
    is_query_on_trajectory,
    validate_and_sort_dag,
)
from research_system.metta_bridge import MettaResearchAuditor
from research_system.schemas import (
    ClaimRecord,
    ConflictRecord,
    DAGNode,
    ResearchDirectionDAG,
    SourceRecord,
)
from research_system.storage.evidence_store import ResearchEvidenceStore
from research_system.tools.adk_tools import (
    get_research_ledger_summary,
    render_ledger_markdown_for_store,
    render_verified_ledger_markdown,
)
from research_system.tools.quant_tools import verify_metric_expression
from research_system.tools.rag_tools import (
    compress_text_for_llm,
    hybrid_search_local_corpus,
    ingest_local_document,
)
from research_system.tools.search_tools import _source_id_for, canonicalize_url


def test_dag_compiler_validates_and_rejects_cycles() -> None:
    dag = build_default_research_dag("run_t1", "Transformer attention latency scaling benchmarks")
    assert dag.topological_order[-1] == "N4_QUANT_CHECK"

    cyclic = ResearchDirectionDAG(
        run_id="run_bad",
        research_goal="Cycle test",
        nodes=[
            DAGNode(node_id="A", title="A", objective="A", depends_on=["B"]),
            DAGNode(node_id="B", title="B", objective="B", depends_on=["A"]),
        ],
    )
    with pytest.raises(DAGValidationError):
        validate_and_sort_dag(cyclic)


def test_trajectory_lock_blocks_off_topic_queries() -> None:
    dag = build_default_research_dag("run_t2", "Sparse attention quantization benchmarks")
    node = dag.nodes[0]
    ok_hit, _ = is_query_on_trajectory("sparse attention quantization latency", node)
    bad_hit, _ = is_query_on_trajectory("medieval european baking recipes", node)
    assert ok_hit is True
    assert bad_hit is False


def test_metta_recursive_audit_rule_evolution_and_confounder_rescue(tmp_path: Path) -> None:
    store = ResearchEvidenceStore(db_path=tmp_path / "test_research.db")
    cfg = ResearchConfig(persist_learned_rules=False)
    dag = build_default_research_dag("run_audit", "Graph retrieval hallucination mitigation")

    # Sources: all start UNREVIEWED (Zero Early Pruning)
    store.upsert_source(
        SourceRecord(
            source_id="S_PRIM",
            run_id="run_audit",
            dag_node_id="N1_PRIMARY_LIT",
            title="Primary GraphRAG Study",
            url_or_path="https://arxiv.org/abs/2501.00001",
            origin="arxiv",
            tier="tier1_primary",
            trust_score=0.82,
            status="UNREVIEWED",
            snippet="Graph retrieval reduces hallucination by 25% on multi-hop QA.",
        )
    )
    store.upsert_source(
        SourceRecord(
            source_id="S_BLOG",
            run_id="run_audit",
            dag_node_id="N1_PRIMARY_LIT",
            title="Random Blog Post",
            url_or_path="https://example.com/blog",
            origin="web",
            tier="tier3_secondary",
            trust_score=0.48,
            status="UNREVIEWED",
            snippet="Someone claimed 90% accuracy without sharing datasets.",
        )
    )
    store.upsert_source(
        SourceRecord(
            source_id="S_CONF",
            run_id="run_audit",
            dag_node_id="N2_COUNTER_EVIDENCE",
            title="Replication Limitation of Graph Retrieval",
            url_or_path="https://arxiv.org/abs/2502.00002",
            origin="arxiv",
            tier="tier1_primary",
            trust_score=0.80,
            status="UNREVIEWED",
            snippet="Critical limitation and failure mode in graph retrieval benchmark leakage.",
        )
    )
    store.upsert_source(
        SourceRecord(
            source_id="S_ADJ",
            run_id="run_audit",
            dag_node_id="N1_PRIMARY_LIT",
            title="Unrelated Cooking Blog",
            url_or_path="https://example.com/soup",
            origin="web",
            tier="tier3_secondary",
            trust_score=0.48,
            status="UNREVIEWED",
            snippet="Tomato soup recipe with basil.",
        )
    )

    # Claims: secondary-only, circular, unsupported quote, and percentage claim
    store.upsert_claim(
        ClaimRecord(
            claim_id="C_PRIM",
            run_id="run_audit",
            dag_node_id="N1_PRIMARY_LIT",
            topic="retrieval",
            statement="Graph retrieval reduces hallucination by 25% on multi-hop QA.",
            source_id="S_PRIM",
            quote="Graph retrieval reduces hallucination by 25% on multi-hop QA.",
        )
    )
    store.upsert_claim(
        ClaimRecord(
            claim_id="C_BLOG",
            run_id="run_audit",
            dag_node_id="N1_PRIMARY_LIT",
            topic="retrieval",
            statement="Accuracy reached 90% in every benchmark.",
            source_id="S_BLOG",
            quote="Cats sleep all afternoon.",  # Fails entailment!
        )
    )
    store.upsert_claim(
        ClaimRecord(
            claim_id="C_CIRC",
            run_id="run_audit",
            dag_node_id="N1_PRIMARY_LIT",
            topic="retrieval",
            statement="Self-referential claim.",
            source_id="S_PRIM",
            derived_from_claim_id="C_CIRC",
            quote="Self-referential claim.",
        )
    )
    store.add_conflict(
        ConflictRecord(
            conflict_id="CONF_1",
            run_id="run_audit",
            claim_a_id="C_PRIM",
            claim_b_id="C_BLOG",
            kind="empirical_contradiction",
            summary="Conflicting accuracy figures.",
        )
    )

    auditor = MettaResearchAuditor(store=store, cfg=cfg)
    assert auditor._apply_validated_policy_update("run_audit", 1, "kernel-max-audit-depth", "!(noop)", "bad") is False

    report = auditor.run_recursive_audit("run_audit", dag, round_num=1)
    flag_types = {f["flag_type"] for f in report["flags"]}

    assert "CIRCULAR_CITATION" in flag_types
    assert "SECONDARY_ONLY" in flag_types
    assert "UNSUPPORTED_QUOTE" in flag_types
    assert "NEEDS_QUANT_CHECK" in flag_types
    assert "EMPIRICAL_CONFLICT" in flag_types

    # Self-updating MeTTa PolicySpace assertions
    assert report["active_policy"]["min_sources_contested"] == 3
    assert report["active_policy"]["require_quant_check"] is True
    assert len(store.list_rule_diffs("run_audit")) >= 3

    # Post-audit deferred classification assertions (zero early pruning)
    sources = {s.source_id: s for s in store.list_sources("run_audit")}
    assert sources["S_PRIM"].status == "CORE_EVIDENCE"
    assert sources["S_CONF"].status == "RESCUED_CONFOUNDER"
    assert sources["S_ADJ"].status == "VERIFIED_ADJACENT"
    assert sources["S_BLOG"].trust_score < 0.48


def test_quant_verification_and_safety() -> None:
    res = verify_metric_expression("(84.2 - 79.1) / 79.1 * 100", expected_value=6.447535)
    assert res["ok"] is True
    assert res["matches_claim"] is True

    bad = verify_metric_expression("__import__('os').system('echo nope')")
    assert bad["ok"] is False


def test_local_rag_fts_and_compression(tmp_path: Path) -> None:
    store = ResearchEvidenceStore(db_path=tmp_path / "rag.db")
    note = tmp_path / "lab_notes.md"
    note.write_text(
        "# Experiment 4\nMeTTa symbolic auditing eliminated circular citations in 14 trials.\n"
        + ("Filler background paragraph. " * 200),
        encoding="utf-8",
    )
    ingest_res = ingest_local_document(str(note), run_id="run_rag", store=store, use_vectors=False)
    assert ingest_res["ok"] is True
    assert ingest_res["chunks_indexed"] >= 1

    hits = hybrid_search_local_corpus("circular citations", top_k=3, store=store, use_vectors=False)
    assert hits["count"] >= 1
    assert "MeTTa" in hits["results"][0]["content"]

    compressed = compress_text_for_llm(note.read_text(encoding="utf-8"), "circular citations", max_chars=1400)
    assert len(compressed) <= 1400
    assert "circular citations" in compressed


def test_adk_agent_loader_discovers_research_system_app() -> None:
    workspace_root = Path(__file__).resolve().parents[2]
    loader = AgentLoader(str(workspace_root))
    loaded = loader.load_agent("research_system")
    assert isinstance(loaded, App)
    assert loaded.name == "research_system"
    assert isinstance(loaded.root_agent, Workflow)
    assert loaded.root_agent.name == "outer_dag_research_workflow"

    eval_dir = workspace_root / "research_system" / "evals"
    eval_set = EvalSet.model_validate_json((eval_dir / "research_eval.evalset.json").read_text(encoding="utf-8"))
    eval_cfg = EvalConfig.model_validate_json((eval_dir / "test_config.json").read_text(encoding="utf-8"))
    assert len(eval_set.eval_cases) >= 1
    assert "citation_integrity_metric" in eval_cfg.criteria


def test_canonical_arxiv_dedup_and_auto_conflict_detection(tmp_path: Path) -> None:
    u1 = canonicalize_url("http://arxiv.org/abs/2311.02462v5")
    u2 = canonicalize_url("https://arxiv.org/pdf/2311.02462.pdf")
    u3 = canonicalize_url("https://arxiv.org/abs/2311.02462")
    assert u1 == u2 == u3
    assert _source_id_for(u1, "web") == _source_id_for(u2, "arxiv")

    store = ResearchEvidenceStore(db_path=tmp_path / "conflict.db")
    dag = build_default_research_dag("run_conf", "HyDE retrieval multi-hop benchmark accuracy")
    store.upsert_source(
        SourceRecord(
            source_id="ARX_HYDE",
            run_id="run_conf",
            dag_node_id="N1_PRIMARY_LIT",
            title="HyDE Improves Retrieval",
            url_or_path="https://arxiv.org/abs/2212.10496",
            origin="arxiv",
            tier="tier1_primary",
            published_year=2022,
            trust_score=0.85,
            status="UNREVIEWED",
        )
    )
    store.upsert_source(
        SourceRecord(
            source_id="ARX_FAIL",
            run_id="run_conf",
            dag_node_id="N2_COUNTER_EVIDENCE",
            title="Limitations of HyDE on Multi-Hop Retrieval",
            url_or_path="https://arxiv.org/abs/2406.00001",
            origin="arxiv",
            tier="tier1_primary",
            published_year=2025,
            trust_score=0.84,
            status="UNREVIEWED",
        )
    )
    store.upsert_claim(
        ClaimRecord(
            claim_id="C_POS",
            run_id="run_conf",
            dag_node_id="N1_PRIMARY_LIT",
            topic="hyde",
            statement="HyDE retrieval improves benchmark accuracy to 78% on multi-hop tasks.",
            source_id="ARX_HYDE",
            quote="HyDE retrieval improves benchmark accuracy to 78% on multi-hop tasks.",
        )
    )
    store.upsert_claim(
        ClaimRecord(
            claim_id="C_NEG",
            run_id="run_conf",
            dag_node_id="N2_COUNTER_EVIDENCE",
            topic="hyde",
            statement="HyDE retrieval fails and degrades benchmark accuracy to 52% due to hallucinated queries.",
            source_id="ARX_FAIL",
            quote="HyDE retrieval fails and degrades benchmark accuracy to 52% due to hallucinated queries.",
        )
    )

    auditor = MettaResearchAuditor(store=store, cfg=ResearchConfig(persist_learned_rules=False))
    report = auditor.run_recursive_audit("run_conf", dag, round_num=1)
    assert report["conflicts_detected"] >= 1
    assert report["active_policy"]["min_sources_contested"] == 3
    assert len(store.list_conflicts("run_conf")) >= 1

    # Verify ADK FunctionTool schema declaration compiles cleanly and renderer works
    from google.adk.tools import FunctionTool

    assert FunctionTool(get_research_ledger_summary)._get_declaration() is not None
    assert FunctionTool(render_verified_ledger_markdown)._get_declaration() is not None

    rendered = render_ledger_markdown_for_store("run_conf", audit_round=1, store=store)
    assert rendered["ok"] is True
    assert "Verified Evidence Tension Map" in rendered["markdown"]
    assert "C_POS" in rendered["markdown"]

    # Referential integrity check: every claim's source_id must exist in sources
    source_ids = {s.source_id for s in store.list_sources("run_conf")}
    for c in store.list_claims("run_conf"):
        assert c.source_id in source_ids
