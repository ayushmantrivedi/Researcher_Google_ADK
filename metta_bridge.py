"""MeTTa (Hyperon) neuro-symbolic bridge wrapping Python research code as OperationAtoms."""

from __future__ import annotations

import logging
import re
from typing import Any

from hyperon import E, MeTTa, OperationAtom, S, ValueAtom

from .config import LEARNED_RULES_PATH, METTA_DIR, ResearchConfig
from .schemas import (
    AuditFlag,
    ClaimRecord,
    ConflictKind,
    ConflictRecord,
    EvidenceLifecycle,
    ResearchDirectionDAG,
    RuleDiffEntry,
    SourceRecord,
)
from .storage.evidence_store import ResearchEvidenceStore
from .tools.quant_tools import verify_metric_expression


logger = logging.getLogger("research_system.metta_bridge")

ALLOWED_POLICY_PREDICATES = frozenset(
    {
        "policy-min-trust",
        "policy-min-sources-contested",
        "policy-require-quant-check",
        "policy-secondary-penalty",
        "policy-unsupported-penalty",
        "source-trust",
    }
)

_NEGATIVE_MARKERS = (
    "limitation",
    "fail",
    "flaw",
    "contaminat",
    "mimicry",
    "inadequa",
    "hallucinat",
    "contradict",
    "bias",
    "brittle",
    "degrad",
    "overfit",
    "inconsisten",
)
_POSITIVE_MARKERS = (
    "outperform",
    "improve",
    "reduce",
    "achieve",
    "propose",
    "introduce",
    "progress",
    "measure",
    "enable",
    "effective",
    "accurate",
    "superior",
)


def _safe_sym(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return cleaned or "unknown"


_STOP_WORDS = frozenset(
    {
        "the", "and", "for", "are", "not", "but", "can", "all", "has", "was", "one",
        "two", "use", "may", "per", "via", "that", "this", "with", "from", "have",
        "were", "been", "they", "their", "which", "using", "into", "such", "also",
        "than", "when", "more", "most", "some", "only", "over", "show", "shows",
        "paper", "study", "method", "approach", "system", "model", "models",
        "language", "data", "results", "based", "used", "work", "novel", "new",
    }
)


def _content_terms(text: str) -> set[str]:
    return {
        t.lower()
        for t in re.findall(r"[A-Za-z][A-Za-z0-9_.-]{2,}", text)
        if t.lower() not in _STOP_WORDS
    }


def check_quote_entailment_local(statement: str, quote: str) -> str:
    """Fast deterministic entailment pre-check (0 LLM tokens) verifying quote grounding."""
    if not quote or len(quote.strip()) < 24:
        return "UNSUPPORTED"
    stmt_terms = _content_terms(statement)
    if not stmt_terms:
        return "EXTRAPOLATED"
    q_low = quote.lower()
    overlap = sum(1 for t in stmt_terms if t in q_low)
    ratio = overlap / len(stmt_terms)
    nums_stmt = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", statement))
    nums_missing = [n for n in nums_stmt if n not in quote]
    if ratio >= 0.45 and not nums_missing:
        return "ENTAILED"
    if ratio >= 0.2:
        return "EXTRAPOLATED"
    return "UNSUPPORTED"


class MettaResearchAuditor:
    """Top-level MeTTa executive managing Atomspace provenance, recursion, and rule updates."""

    def __init__(
        self,
        store: ResearchEvidenceStore | None = None,
        cfg: ResearchConfig | None = None,
    ) -> None:
        self.store = store or ResearchEvidenceStore()
        self.cfg = cfg or ResearchConfig()
        self.metta = MeTTa()
        self._register_python_operations()
        self._load_axioms_and_policy()

    def _register_python_operations(self) -> None:
        def _op_entail(stmt_atom: Any, quote_atom: Any) -> list[ValueAtom]:
            label = check_quote_entailment_local(str(stmt_atom).strip('"'), str(quote_atom).strip('"'))
            return [ValueAtom(label)]

        def _op_quant(expr_atom: Any, expected_atom: Any) -> list[ValueAtom]:
            expr = str(expr_atom).strip('"')
            try:
                expected = float(str(expected_atom).strip('"'))
            except ValueError:
                expected = None
            res = verify_metric_expression(expr, expected_value=expected)
            return [ValueAtom("PASS" if res.get("ok") and res.get("matches_claim", True) else "FAIL")]

        self.metta.register_atom(
            "py-check-entailment",
            OperationAtom("py-check-entailment", _op_entail, unwrap=False),
        )
        self.metta.register_atom(
            "py-verify-quant",
            OperationAtom("py-verify-quant", _op_quant, unwrap=False),
        )

    def _load_axioms_and_policy(self) -> None:
        kernel_file = METTA_DIR / "kernel.metta"
        policy_file = METTA_DIR / "default_policy.metta"
        self.metta.run(kernel_file.read_text(encoding="utf-8"))
        if self.cfg.persist_learned_rules and LEARNED_RULES_PATH.is_file():
            self.metta.run(LEARNED_RULES_PATH.read_text(encoding="utf-8"))
        else:
            self.metta.run(policy_file.read_text(encoding="utf-8"))

    def lock_direction_dag(self, dag: ResearchDirectionDAG) -> None:
        space = self.metta.space()
        for node in dag.nodes:
            space.add_atom(E(S("dag-node"), S(_safe_sym(node.node_id))))
            for dep in node.depends_on:
                space.add_atom(E(S("dag-edge"), S(_safe_sym(dep)), S(_safe_sym(node.node_id))))
            for kw in node.allowed_keywords:
                space.add_atom(E(S("dag-keyword"), S(_safe_sym(node.node_id)), S(_safe_sym(kw))))

    def _detect_cross_claim_conflicts(
        self,
        run_id: str,
        claims: list[ClaimRecord],
        sources_by_id: dict[str, SourceRecord],
        existing_conflicts: list[ConflictRecord],
    ) -> list[ConflictRecord]:
        """Deterministically detect genuine opposing conflicts (not agreeing critiques)."""
        existing_pairs = {
            tuple(sorted((c.claim_a_id, c.claim_b_id)))
            for c in existing_conflicts
        }
        seen_source_pairs: set[tuple[str, str]] = set()
        detected = list(existing_conflicts)

        primary_claims = [c for c in claims if c.dag_node_id != "N2_COUNTER_EVIDENCE"]
        counter_claims = [c for c in claims if c.dag_node_id == "N2_COUNTER_EVIDENCE"]
        if not counter_claims:
            counter_claims = [
                c for c in claims
                if any(m in c.statement.lower() for m in _NEGATIVE_MARKERS)
            ]

        generic_terms = {"retrieval", "benchmark", "benchmarks", "framework", "evaluation", "reasoning"}

        for ca in primary_claims:
            ca_terms = _content_terms(ca.statement)
            ca_low = ca.statement.lower()
            ca_nums = set(re.findall(r"\b\d+(?:\.\d+)?%", ca.statement))
            has_pos_a = any(m in ca_low for m in _POSITIVE_MARKERS)
            has_neg_a = any(m in ca_low for m in _NEGATIVE_MARKERS)
            src_a = sources_by_id.get(_safe_sym(ca.source_id))

            for cb in counter_claims:
                if ca.claim_id == cb.claim_id or ca.source_id == cb.source_id:
                    continue
                src_pair = tuple(sorted((ca.source_id, cb.source_id)))
                if src_pair in seen_source_pairs:
                    continue
                pair = tuple(sorted((ca.claim_id, cb.claim_id)))
                if pair in existing_pairs:
                    continue

                cb_terms = _content_terms(cb.statement)
                shared = ca_terms & cb_terms
                specific_shared = shared - generic_terms
                if not specific_shared:
                    continue
                if len(shared) < 2 and cb.dag_node_id != "N2_COUNTER_EVIDENCE":
                    continue

                cb_low = cb.statement.lower()
                cb_nums = set(re.findall(r"\b\d+(?:\.\d+)?%", cb.statement))
                has_neg_b = any(m in cb_low for m in _NEGATIVE_MARKERS)
                has_pos_b = any(m in cb_low for m in _POSITIVE_MARKERS)
                src_b = sources_by_id.get(_safe_sym(cb.source_id))

                # Ignore two agreeing negative claims (e.g., both criticizing static retrieval)
                if has_neg_a and not has_pos_a and not (ca_nums and cb_nums and ca_nums != cb_nums):
                    continue

                kind: ConflictKind | None = None
                if ca_nums and cb_nums and ca_nums != cb_nums:
                    kind = "empirical_contradiction"
                elif (
                    src_a and src_b
                    and src_a.published_year and src_b.published_year
                    and abs(src_a.published_year - src_b.published_year) >= 2
                    and has_neg_b and not has_pos_b
                ):
                    kind = "temporal_update"
                elif has_pos_a and has_neg_b:
                    kind = "scope_divergence" if "benchmark" in cb_low or "dataset" in cb_low else "empirical_contradiction"

                if kind is not None:
                    conf = ConflictRecord(
                        conflict_id=f"CONF_{pair[0]}_{pair[1]}"[:64],
                        run_id=run_id,
                        claim_a_id=ca.claim_id,
                        claim_b_id=cb.claim_id,
                        kind=kind,
                        summary=(
                            f"Shared concepts {sorted(shared)[:4]}: '{ca.statement[:90]}...' "
                            f"challenged by '{cb.statement[:90]}...'"
                        ),
                    )
                    self.store.add_conflict(conf)
                    detected.append(conf)
                    existing_pairs.add(pair)
                    seen_source_pairs.add(src_pair)
                    if len(detected) >= 4:
                        return detected
        return detected

    def ingest_run_state(
        self,
        sources: list[SourceRecord],
        claims: list[ClaimRecord],
        conflicts: list[ConflictRecord],
        active_topics: list[str],
    ) -> None:
        space = self.metta.space()
        for src in sources:
            sid = _safe_sym(src.source_id)
            space.add_atom(E(S("source-dag-node"), S(sid), S(_safe_sym(src.dag_node_id))))
            space.add_atom(E(S("source-tier"), S(sid), S(_safe_sym(src.tier))))
            space.add_atom(E(S("source-status"), S(sid), S(_safe_sym(src.status))))
            space.add_atom(E(S("source-trust"), S(sid), ValueAtom(round(src.trust_score, 3))))
            low_text = f"{src.title} {src.snippet}".lower()
            for topic in active_topics:
                if _safe_sym(topic).lower() in low_text:
                    space.add_atom(E(S("source-topic"), S(sid), S(_safe_sym(topic.lower()))))

        for claim in claims:
            cid = _safe_sym(claim.claim_id)
            sid = _safe_sym(claim.source_id)
            space.add_atom(E(S("claim-source"), S(cid), S(sid)))
            space.add_atom(E(S("claim-topic"), S(cid), S(_safe_sym(claim.topic.lower()))))
            ent = claim.entailment
            if ent == "UNCHECKED" and claim.quote:
                ent = check_quote_entailment_local(claim.statement, claim.quote)
                claim.entailment = ent
                self.store.upsert_claim(claim)
            space.add_atom(E(S("claim-entailment"), S(cid), S(_safe_sym(ent))))
            if claim.derived_from_claim_id:
                space.add_atom(E(S("derived-from"), S(cid), S(_safe_sym(claim.derived_from_claim_id))))

        for conf in conflicts:
            space.add_atom(
                E(
                    S("claim-conflict"),
                    S(_safe_sym(conf.claim_a_id)),
                    S(_safe_sym(conf.claim_b_id)),
                    S(_safe_sym(conf.kind)),
                )
            )

    def _query_policy_float(self, pred: str, default: float) -> float:
        res = self.metta.run(f"!(match &self ({pred} $v) $v)")
        for group in res:
            for atom in group:
                try:
                    return float(str(atom))
                except ValueError:
                    continue
        return default

    def _query_policy_int(self, pred: str, default: int) -> int:
        res = self.metta.run(f"!(match &self ({pred} $v) $v)")
        for group in res:
            for atom in group:
                try:
                    return int(str(atom))
                except ValueError:
                    continue
        return default

    def _query_policy_bool(self, pred: str, default: bool) -> bool:
        res = self.metta.run(f"!(match &self ({pred} $v) $v)")
        for group in res:
            for atom in group:
                val = str(atom).strip().lower()
                if val in {"true", "false"}:
                    return val == "true"
        return default

    def _apply_validated_policy_update(
        self,
        run_id: str,
        round_num: int,
        predicate: str,
        metta_expr: str,
        reason: str,
    ) -> bool:
        if predicate not in ALLOWED_POLICY_PREDICATES:
            logger.warning("Blocked unauthorized policy mutation targeting '%s'.", predicate)
            return False
        result = self.metta.run(metta_expr)
        if not result or not any(result):
            return False
        self.store.log_rule_diff(
            RuleDiffEntry(
                run_id=run_id,
                round_num=round_num,
                action="UPDATE",
                atom=f"{predicate} :: {metta_expr}",
                reason=reason,
            )
        )
        return True

    def run_recursive_audit(
        self,
        run_id: str,
        dag: ResearchDirectionDAG,
        round_num: int = 1,
    ) -> dict[str, Any]:
        """Run Stage 3 recursive provenance audit, conflict linking, and rule self-updates."""
        sources = self.store.list_sources(run_id)
        claims = self.store.list_claims(run_id)
        existing_conflicts = self.store.list_conflicts(run_id)

        sources_by_id = {_safe_sym(s.source_id): s for s in sources}
        conflicts = self._detect_cross_claim_conflicts(run_id, claims, sources_by_id, existing_conflicts)

        active_topics = list(dict.fromkeys(kw for node in dag.nodes for kw in node.allowed_keywords))
        self.lock_direction_dag(dag)
        self.ingest_run_state(sources, claims, conflicts, active_topics)

        flags: list[AuditFlag] = []
        min_trust = self._query_policy_float("policy-min-trust", 0.45)
        claims_by_id = {_safe_sym(c.claim_id): c for c in claims}

        for claim in claims:
            cid = _safe_sym(claim.claim_id)
            walk_res = self.metta.run(f"!(walk-origin {cid} {self.cfg.max_audit_depth})")
            joined = " ".join(str(atom) for grp in walk_res for atom in grp)

            if "CIRCULAR_CITATION" in joined:
                flags.append(
                    AuditFlag(
                        claim_id=claim.claim_id,
                        flag_type="CIRCULAR_CITATION",
                        reason="MeTTa recursive walk detected self-referential citation chain.",
                        recommended_action="Break cycle and locate independent primary source.",
                    )
                )
            elif "tier3_secondary" in joined:
                flags.append(
                    AuditFlag(
                        claim_id=claim.claim_id,
                        flag_type="SECONDARY_ONLY",
                        reason="Provenance chain terminated at secondary web source without primary study.",
                        recommended_action="Resolve cited DOI / primary paper via OpenAlex or arXiv.",
                    )
                )

            if claim.entailment == "UNSUPPORTED":
                flags.append(
                    AuditFlag(
                        claim_id=claim.claim_id,
                        flag_type="UNSUPPORTED_QUOTE",
                        reason="Verbatim source quote does not entail claim statement/numbers.",
                        recommended_action="Re-verify passage in source artifact or downgrade claim.",
                    )
                )
                src = sources_by_id.get(_safe_sym(claim.source_id))
                if src is not None:
                    new_trust = round(max(0.1, src.trust_score - 0.25), 3)
                    self._apply_validated_policy_update(
                        run_id,
                        round_num,
                        "source-trust",
                        f"!(downgrade-source-trust {_safe_sym(src.source_id)} {round(src.trust_score, 3)} {new_trust})",
                        f"Claim {claim.claim_id} failed quote entailment.",
                    )
                    src.trust_score = new_trust
                    self.store.update_source_audit(
                        src.source_id,
                        src.status,
                        new_trust,
                        f"Trust downgraded in round {round_num} due to UNSUPPORTED claim {claim.claim_id}.",
                        run_id=run_id,
                    )

            src_obj = sources_by_id.get(_safe_sym(claim.source_id))
            if src_obj and src_obj.trust_score < min_trust:
                flags.append(
                    AuditFlag(
                        claim_id=claim.claim_id,
                        flag_type="LOW_TRUST_SOURCE",
                        reason=f"Source trust {src_obj.trust_score:.2f} below active policy minimum {min_trust:.2f}.",
                        recommended_action="Corroborate with Tier-1 primary literature.",
                    )
                )

            if re.search(r"\d+(?:\.\d+)?%", claim.statement) and not claim.quant_verified:
                flags.append(
                    AuditFlag(
                        claim_id=claim.claim_id,
                        flag_type="NEEDS_QUANT_CHECK",
                        reason="Percentage/metric claim has not been numerically verified.",
                        recommended_action="Run quant expression check on underlying numbers.",
                    )
                )

        conflict_res = self.metta.run("!(find-claim-conflicts)")
        has_conflicts = any(conflict_res)
        if has_conflicts:
            self._apply_validated_policy_update(
                run_id,
                round_num,
                "policy-min-sources-contested",
                "!(escalate-contested-triangulation)",
                "Detected conflicting claims; raised contested triangulation requirement to 3 sources.",
            )
            for conf in conflicts:
                flags.append(
                    AuditFlag(
                        claim_id=conf.claim_a_id,
                        flag_type="EMPIRICAL_CONFLICT",
                        reason=f"{conf.kind}: {conf.summary}",
                        recommended_action="Preserve conflict in Evidence Tension Map and check confounders.",
                    )
                )

        if any(f.flag_type == "NEEDS_QUANT_CHECK" for f in flags):
            self._apply_validated_policy_update(
                run_id,
                round_num,
                "policy-require-quant-check",
                "!(enable-quant-check)",
                "Percentage/numeric claims present; enabled mandatory quant verification.",
            )

        # Tighten confounder rescue: promote UNREVIEWED sources only on explicit conflict/counter-evidence bridge.
        rescued_ids: set[str] = set()
        for topic in active_topics:
            bridge_res = self.metta.run(f"!(find-unreviewed-bridges {_safe_sym(topic.lower())})")
            for grp in bridge_res:
                for atom in grp:
                    m = re.match(r"\(bridge-candidate\s+(\S+)\s+(\S+)\)", str(atom))
                    if m:
                        rescued_ids.add(m.group(1))

        conflict_claim_ids = {c.claim_a_id for c in conflicts} | {c.claim_b_id for c in conflicts}
        conflict_source_ids = {
            _safe_sym(c.source_id) for c in claims if c.claim_id in conflict_claim_ids
        }
        claimed_source_ids = {_safe_sym(c.source_id) for c in claims}

        for sid, src in sources_by_id.items():
            if src.status != "UNREVIEWED":
                continue
            low_text = f"{src.title} {src.snippet}".lower()
            has_counter_hint = any(m in low_text for m in _NEGATIVE_MARKERS)
            is_counter_bridge = (
                sid in conflict_source_ids
                or (sid in rescued_ids and has_counter_hint)
                or (src.dag_node_id == "N2_COUNTER_EVIDENCE" and has_counter_hint)
            )
            if is_counter_bridge and sid not in claimed_source_ids:
                new_status: EvidenceLifecycle = "RESCUED_CONFOUNDER"
                rationale = "Rescued by Stage 3 MeTTa audit as counter-evidence/confounder linked to active topic."
            elif sid in claimed_source_ids:
                new_status = "CORE_EVIDENCE"
                rationale = "Directly backs extracted claims in the audited ledger."
            elif sid in rescued_ids:
                new_status = "CORE_EVIDENCE"
                rationale = "Matched active DAG topic keywords during Stage 3 MeTTa audit."
            else:
                new_status = "VERIFIED_ADJACENT"
                rationale = "Audited post-gathering: outside core claim links; preserved intact in Adjacent Archive."
            src.status = new_status
            src.audit_rationale = rationale
            self.store.update_source_audit(
                src.source_id,
                new_status,
                src.trust_score,
                rationale,
                run_id=run_id,
            )

        for claim in claims:
            src = sources_by_id.get(_safe_sym(claim.source_id))
            if src is not None:
                claim.status = src.status
                self.store.upsert_claim(claim)

        if self.cfg.persist_learned_rules:
            self._save_learned_policy()

        return {
            "round_num": round_num,
            "active_policy": {
                "min_trust": self._query_policy_float("policy-min-trust", 0.45),
                "min_sources_contested": self._query_policy_int("policy-min-sources-contested", 2),
                "require_quant_check": self._query_policy_bool("policy-require-quant-check", False),
            },
            "flags_total": len(flags),
            "flags": [f.model_dump() for f in flags[:12]],
            "conflicts_detected": len(conflicts),
            "source_counts": {
                "CORE_EVIDENCE": sum(1 for s in sources if s.status == "CORE_EVIDENCE"),
                "RESCUED_CONFOUNDER": sum(1 for s in sources if s.status == "RESCUED_CONFOUNDER"),
                "VERIFIED_ADJACENT": sum(1 for s in sources if s.status == "VERIFIED_ADJACENT"),
            },
            "claims_audited": len(claims_by_id),
        }

    def _save_learned_policy(self) -> None:
        lines = ["; Persisted learned policy rules from MeTTaResearchAuditor"]
        for pred in sorted(ALLOWED_POLICY_PREDICATES):
            if pred == "source-trust":
                continue
            res = self.metta.run(f"!(match &self ({pred} $v) ({pred} $v))")
            for grp in res:
                for atom in grp:
                    lines.append(str(atom))
        LEARNED_RULES_PATH.parent.mkdir(parents=True, exist_ok=True)
        LEARNED_RULES_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
