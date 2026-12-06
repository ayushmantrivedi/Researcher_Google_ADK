"""Strict Outer-DAG compiler, cycle validator, and trajectory scope lock."""

from __future__ import annotations

from collections import deque
import re

from .schemas import DAGNode, ResearchDirectionDAG


class DAGValidationError(ValueError):
    """Raised when a proposed research direction graph contains a cycle or invalid edge."""


def validate_and_sort_dag(dag: ResearchDirectionDAG) -> ResearchDirectionDAG:
    """Validate that the research direction plan is strictly acyclic via Kahn's algorithm."""
    nodes_by_id: dict[str, DAGNode] = {}
    for node in dag.nodes:
        if node.node_id in nodes_by_id:
            raise DAGValidationError(f"Duplicate DAG node_id: {node.node_id}")
        nodes_by_id[node.node_id] = node

    in_degree: dict[str, int] = {nid: 0 for nid in nodes_by_id}
    dependents: dict[str, list[str]] = {nid: [] for nid in nodes_by_id}

    for node in dag.nodes:
        for dep in node.depends_on:
            if dep == node.node_id:
                raise DAGValidationError(f"Self-loop detected on DAG node '{node.node_id}'.")
            if dep not in nodes_by_id:
                raise DAGValidationError(
                    f"DAG node '{node.node_id}' depends on unknown node '{dep}'."
                )
            in_degree[node.node_id] += 1
            dependents[dep].append(node.node_id)

    queue: deque[str] = deque(nid for nid, deg in in_degree.items() if deg == 0)
    topo_order: list[str] = []

    while queue:
        current = queue.popleft()
        topo_order.append(current)
        for nxt in dependents[current]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    if len(topo_order) != len(nodes_by_id):
        raise DAGValidationError(
            "Cycle detected in ResearchDirectionDAG! Research direction must remain strictly acyclic."
        )

    return dag.model_copy(update={"topological_order": topo_order})


def build_default_research_dag(
    run_id: str,
    goal: str,
    include_local_rag: bool = True,
) -> ResearchDirectionDAG:
    """Construct a deterministic 4-branch acyclic research DAG from any user goal."""
    tokens = [
        tok.lower()
        for tok in re.findall(r"[A-Za-z0-9_-]{4,}", goal)
        if tok.lower() not in {"what", "when", "where", "which", "about", "research", "with", "that", "this", "from"}
    ]
    anchor_keywords = list(dict.fromkeys(tokens))[:8]

    nodes = [
        DAGNode(
            node_id="N1_PRIMARY_LIT",
            title="Primary literature and authoritative web discovery",
            objective=f"Find primary papers, official benchmarks, and authoritative sources for: {goal}",
            modality="web_and_papers",
            allowed_keywords=anchor_keywords,
            seed_queries=[goal, f"{goal} empirical benchmark primary paper"],
            depends_on=[],
        ),
        DAGNode(
            node_id="N2_COUNTER_EVIDENCE",
            title="Adversarial counter-evidence and failure modes",
            objective=f"Find replication failures, limitations, criticisms, and contradictory studies for: {goal}",
            modality="counter_evidence",
            allowed_keywords=anchor_keywords,
            seed_queries=[f"{goal} limitations criticisms failure replication"],
            depends_on=[],
        ),
    ]

    if include_local_rag:
        nodes.append(
            DAGNode(
                node_id="N3_LOCAL_CORPUS",
                title="Local workspace corpus cross-check",
                objective=f"Search local uploaded PDFs and notes for evidence or hypotheses relating to: {goal}",
                modality="local_rag",
                allowed_keywords=anchor_keywords,
                seed_queries=[goal],
                depends_on=[],
            )
        )

    deps = [n.node_id for n in nodes]
    nodes.append(
        DAGNode(
            node_id="N4_QUANT_CHECK",
            title="Quantitative consistency and metric check",
            objective=f"Verify key numerical claims, sample sizes, and metric comparisons gathered for: {goal}",
            modality="quant_check",
            allowed_keywords=anchor_keywords,
            seed_queries=[],
            depends_on=deps,
        )
    )

    dag = ResearchDirectionDAG(
        run_id=run_id,
        research_goal=goal,
        hypothesis_or_focus=goal,
        nodes=nodes,
    )
    return validate_and_sort_dag(dag)


def is_query_on_trajectory(query: str, node: DAGNode) -> tuple[bool, str]:
    """Trajectory lock: checks that newly spawned queries stay anchored to the DAG node."""
    if not node.allowed_keywords:
        return True, "No keyword restrictions on node."
    q_lower = query.lower()
    overlap = [kw for kw in node.allowed_keywords if kw in q_lower]
    if overlap:
        return True, f"Trajectory match on keywords: {overlap[:3]}"
    # Allow explicit counter-evidence / methodology anchors if combined with goal terms
    return False, (
        f"Query '{query}' lacks overlap with DAG node '{node.node_id}' anchors "
        f"{node.allowed_keywords[:5]}."
    )
