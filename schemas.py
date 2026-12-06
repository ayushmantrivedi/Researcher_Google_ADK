"""Strict Pydantic contracts for the Outer-DAG and MeTTa Recursive-Audit pipeline."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal
from pydantic import BaseModel, Field


SourceTier = Literal["tier1_primary", "tier2_reputable", "tier3_secondary", "local_private"]
EvidenceLifecycle = Literal[
    "UNREVIEWED",
    "CORE_EVIDENCE",
    "RESCUED_CONFOUNDER",
    "VERIFIED_ADJACENT",
]
EntailmentLabel = Literal["UNCHECKED", "ENTAILED", "EXTRAPOLATED", "UNSUPPORTED"]
ConflictKind = Literal["empirical_contradiction", "scope_divergence", "temporal_update"]
NodeModality = Literal["web_and_papers", "local_rag", "counter_evidence", "quant_check"]


class DAGNode(BaseModel):
    """A single trajectory-locked research objective inside the forward DAG."""

    node_id: str = Field(description="Unique identifier such as N1, N2, N3.")
    title: str = Field(description="Short imperative research milestone title.")
    objective: str = Field(description="Exact question or hypothesis slice to investigate.")
    modality: NodeModality = Field(default="web_and_papers")
    allowed_keywords: list[str] = Field(
        default_factory=list,
        description="Scope anchor keywords keeping searches on-topic.",
    )
    seed_queries: list[str] = Field(
        default_factory=list,
        description="Initial targeted queries or local search phrases.",
    )
    depends_on: list[str] = Field(
        default_factory=list,
        description="Predecessor node IDs that must finish before this node runs.",
    )


class ResearchDirectionDAG(BaseModel):
    """Immutable forward-only Directed Acyclic Graph compiled from the user's goal."""

    run_id: str
    research_goal: str
    hypothesis_or_focus: str = ""
    nodes: list[DAGNode] = Field(min_length=1)
    topological_order: list[str] = Field(default_factory=list)


class SourceRecord(BaseModel):
    """Retrieved source stored without premature pruning (initially UNREVIEWED)."""

    source_id: str
    run_id: str
    dag_node_id: str
    title: str
    url_or_path: str
    origin: Literal["web", "arxiv", "openalex", "local_rag"]
    tier: SourceTier = "tier3_secondary"
    published_year: int | None = None
    trust_score: float = 0.5
    status: EvidenceLifecycle = "UNREVIEWED"
    artifact_id: str | None = None
    snippet: str = ""
    audit_rationale: str = ""


class ClaimRecord(BaseModel):
    """An atomic factual claim tied to a source and optional parent claim."""

    claim_id: str
    run_id: str
    dag_node_id: str
    topic: str
    statement: str
    source_id: str
    derived_from_claim_id: str | None = None
    quote: str = ""
    entailment: EntailmentLabel = "UNCHECKED"
    quant_verified: bool = False
    status: EvidenceLifecycle = "UNREVIEWED"


class ConflictRecord(BaseModel):
    """Classified tension between two claims rather than flattened consensus."""

    conflict_id: str
    run_id: str
    claim_a_id: str
    claim_b_id: str
    kind: ConflictKind
    summary: str


class AuditFlag(BaseModel):
    """Flag emitted by MeTTa recursive auditing inside Stage 3."""

    claim_id: str
    flag_type: Literal[
        "CIRCULAR_CITATION",
        "SECONDARY_ONLY",
        "UNSUPPORTED_QUOTE",
        "LOW_TRUST_SOURCE",
        "EMPIRICAL_CONFLICT",
        "NEEDS_QUANT_CHECK",
        "POTENTIAL_CONFOUNDER",
    ]
    reason: str
    recommended_action: str


class ScreeningEntry(BaseModel):
    """PRISMA-style transparent inclusion/exclusion audit trail entry."""

    run_id: str
    dag_node_id: str
    source_id: str
    query: str
    decision: str
    reason: str
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class RuleDiffEntry(BaseModel):
    """Auditable record of a validated self-update in MeTTa PolicySpace."""

    run_id: str
    round_num: int
    action: Literal["ADD", "REMOVE", "UPDATE"]
    atom: str
    reason: str
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
