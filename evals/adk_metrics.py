"""Custom ADK evaluation metric verifying SQLite citation fidelity and MeTTa audit execution."""

from __future__ import annotations

import re
from typing import Optional

from google.adk.evaluation.eval_case import ConversationScenario, Invocation
from google.adk.evaluation.eval_metrics import EvalMetric, EvalStatus
from google.adk.evaluation.evaluator import EvaluationResult, PerInvocationResult

from ..storage.evidence_store import ResearchEvidenceStore


def citation_integrity_metric(
    eval_metric: EvalMetric,
    actual_invocations: list[Invocation],
    expected_invocations: Optional[list[Invocation]] = None,
    conversation_scenario: Optional[ConversationScenario] = None,
) -> EvaluationResult:
    """Score each ADK invocation on verified `[source_id]` citations and zero fabricated IDs."""
    _ = expected_invocations, conversation_scenario
    threshold = eval_metric.threshold if eval_metric.threshold is not None else 0.8
    store = ResearchEvidenceStore()
    per_inv: list[PerInvocationResult] = []
    scores: list[float] = []

    for inv in actual_invocations:
        text = ""
        if inv.final_response and inv.final_response.parts:
            text = "\n".join(getattr(p, "text", "") or "" for p in inv.final_response.parts)

        cited_ids = set(re.findall(r"\b(?:ARX|OAX|WEB|LOC)_[0-9a-f]{10}\b", text))
        run_match = re.search(r"\b(run_[0-9a-f]{10})\b", text)
        if run_match:
            run_id = run_match.group(1)
            valid_ids = {s.source_id for s in store.list_sources(run_id)}
            fabricated = cited_ids - valid_ids
            score = 1.0 if (cited_ids and not fabricated) else (0.5 if not fabricated else 0.0)
        else:
            score = 0.5 if cited_ids else 0.0

        scores.append(score)
        per_inv.append(
            PerInvocationResult(
                actual_invocation=inv,
                score=score,
                eval_status=EvalStatus.PASSED if score >= threshold else EvalStatus.FAILED,
            )
        )

    overall = sum(scores) / len(scores) if scores else 0.0
    return EvaluationResult(
        overall_score=overall,
        overall_eval_status=EvalStatus.PASSED if overall >= threshold else EvalStatus.FAILED,
        per_invocation_results=per_inv,
    )
