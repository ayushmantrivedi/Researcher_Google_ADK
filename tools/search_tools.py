"""Free live web, arXiv, OpenAlex, and cached HTTP tools + canonical dedup & auto-claim staging."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
import re
from typing import Any
from urllib.parse import urlparse, urlunparse

import arxiv
from ddgs import DDGS
import httpx
import trafilatura

from ..config import ARTIFACTS_DIR, ResearchConfig
from ..schemas import ClaimRecord, ScreeningEntry, SourceRecord, SourceTier
from ..storage.evidence_store import ResearchEvidenceStore
from .rag_tools import compress_text_for_llm


logger = logging.getLogger("research_system.search")

_ARXIV_ID_RE = re.compile(r"arxiv\.org/(?:abs|pdf|html)/([0-9]{4}\.[0-9]{4,5})(?:v\d+)?(?:\.pdf)?", re.I)


def canonicalize_url(url: str) -> str:
    """Normalize arXiv abs/pdf/versioned URLs and strip trailing slashes/fragments."""
    raw = url.strip()
    if not raw:
        return ""
    m = _ARXIV_ID_RE.search(raw)
    if m:
        return f"https://arxiv.org/abs/{m.group(1)}"
    parsed = urlparse(raw)
    path = parsed.path.rstrip("/") or "/"
    return urlunparse((parsed.scheme.lower(), parsed.netloc.lower(), path, "", parsed.query, ""))


def _classify_source_tier(url: str, origin: str) -> tuple[SourceTier, float]:
    domain = urlparse(url).netloc.lower()
    if origin in {"arxiv", "openalex"} or any(
        host in domain for host in ("arxiv.org", "nature.com", "science.org", "acm.org", "ieee.org", "nih.gov", "edu")
    ):
        return ("tier1_primary", 0.85) if "arxiv" not in domain else ("tier1_primary", 0.78)
    if any(host in domain for host in ("github.com", "docs.", "python.org", "google.github.io", "wikipedia.org")):
        return ("tier2_reputable", 0.70)
    return ("tier3_secondary", 0.48)


def _source_id_for(canonical_url: str, origin: str) -> str:
    if "arxiv.org/abs/" in canonical_url:
        prefix = "ARX"
    elif origin == "openalex" or "doi.org/" in canonical_url:
        prefix = "OAX"
    else:
        prefix = "WEB"
    return f"{prefix}_{hashlib.sha256(canonical_url.encode('utf-8')).hexdigest()[:10]}"


def _reconstruct_openalex_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    """Rebuild plain abstract text from OpenAlex's free abstract_inverted_index."""
    if not inverted_index:
        return ""
    pos_to_word: dict[int, str] = {}
    for word, positions in inverted_index.items():
        for pos in positions:
            pos_to_word[pos] = word
    if not pos_to_word:
        return ""
    max_pos = max(pos_to_word)
    return " ".join(pos_to_word.get(i, "") for i in range(max_pos + 1)).strip()


def _extract_verbatim_candidate_sentences(text: str, max_claims: int = 2) -> list[str]:
    """Select high-signal sentences from an abstract/excerpt for zero-token claim staging."""
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", text.replace("\n", " ").strip())
    scored: list[tuple[int, str]] = []
    for sent in sentences:
        s = sent.strip()
        if not (55 <= len(s) <= 320):
            continue
        score = 1
        if re.search(r"\d+(?:\.\d+)?%?", s):
            score += 3
        if any(
            kw in s.lower()
            for kw in (
                "propose",
                "demonstrate",
                "outperform",
                "fail",
                "limitation",
                "contaminat",
                "hallucinat",
                "benchmark",
                "reduces",
                "improves",
                "accuracy",
                "latency",
            )
        ):
            score += 2
        scored.append((score, s))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [s for _, s in scored[:max_claims]]


def _auto_stage_claims(
    store: ResearchEvidenceStore,
    run_id: str,
    dag_node_id: str,
    source_id: str,
    topic: str,
    text: str,
    max_claims: int = 2,
) -> int:
    """Deterministically stage verbatim quote-backed candidate claims (0 LLM tokens)."""
    if not text or text.strip().startswith("OpenAlex work ("):
        return 0
    candidates = _extract_verbatim_candidate_sentences(text, max_claims=max_claims)
    count = 0
    for idx, sent in enumerate(candidates, start=1):
        cid = f"AUTO_{source_id}_{idx}"
        store.upsert_claim(
            ClaimRecord(
                claim_id=cid,
                run_id=run_id,
                dag_node_id=dag_node_id,
                topic=topic[:80],
                statement=sent,
                source_id=source_id,
                quote=sent,
                entailment="UNCHECKED",
                status="UNREVIEWED",
            )
        )
        count += 1
    return count


def _stage_cached_hits(
    store: ResearchEvidenceStore,
    run_id: str,
    dag_node_id: str,
    query: str,
    cached_hits: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Ensure cached search hits are cleanly staged for the current run_id."""
    staged: list[dict[str, Any]] = []
    for item in cached_hits:
        rec = SourceRecord.model_validate({**item, "run_id": run_id, "dag_node_id": dag_node_id, "status": "UNREVIEWED"})
        store.upsert_source(rec)
        # Auto-stage verbatim claims only for Tier-1/Tier-2 sources; leave Tier-3 web snippets UNREVIEWED for Stage 3 triage.
        if rec.tier in {"tier1_primary", "tier2_reputable", "local_private"}:
            _auto_stage_claims(store, run_id, dag_node_id, rec.source_id, query, rec.snippet, max_claims=2)
        store.log_screening(
            ScreeningEntry(
                run_id=run_id,
                dag_node_id=dag_node_id,
                source_id=rec.source_id,
                query=query,
                decision="STAGED_UNREVIEWED_CACHED",
                reason="Replayed from 24h cache and staged as UNREVIEWED for Stage 3 audit.",
            )
        )
        staged.append(rec.model_dump())
    return staged


def search_web_ddg(
    query: str,
    run_id: str = "default_run",
    dag_node_id: str = "N1_PRIMARY_LIT",
    max_results: int = 5,
    store: ResearchEvidenceStore | None = None,
    cfg: ResearchConfig | None = None,
) -> dict[str, Any]:
    """Search the live web via DuckDuckGo (free, no API key) and stage ALL hits as UNREVIEWED."""
    store = store or ResearchEvidenceStore()
    cfg = cfg or ResearchConfig()
    cache_key = f"ddg:{max_results}:{query.strip().lower()}"
    cached = store.get_cache(cache_key)
    if cached is not None:
        staged = _stage_cached_hits(store, run_id, dag_node_id, query, cached)
        return {"ok": True, "cached": True, "count": len(staged), "results": staged}

    hits: list[dict[str, Any]] = []
    try:
        with DDGS() as ddgs:
            raw_hits = list(ddgs.text(query, max_results=max_results))
    except Exception as exc:
        return {"ok": False, "error": f"DuckDuckGo search failed: {exc}", "results": []}

    for item in raw_hits:
        raw_url = item.get("href") or item.get("url") or ""
        url = canonicalize_url(raw_url)
        title = (item.get("title") or url).strip()
        snippet = (item.get("body") or item.get("snippet") or "").strip()
        if not url:
            continue
        sid = _source_id_for(url, "web")
        tier, trust = _classify_source_tier(url, "web")
        rec = SourceRecord(
            source_id=sid,
            run_id=run_id,
            dag_node_id=dag_node_id,
            title=title[:220],
            url_or_path=url,
            origin="arxiv" if sid.startswith("ARX_") else "web",
            tier=tier,
            trust_score=trust,
            status="UNREVIEWED",
            snippet=snippet[:800],
        )
        store.upsert_source(rec)
        if tier in {"tier1_primary", "tier2_reputable"}:
            _auto_stage_claims(store, run_id, dag_node_id, sid, query, snippet, max_claims=1)
        store.log_screening(
            ScreeningEntry(
                run_id=run_id,
                dag_node_id=dag_node_id,
                source_id=sid,
                query=query,
                decision="STAGED_UNREVIEWED",
                reason="Zero-early-pruning invariant: staged for Stage 3 audit.",
            )
        )
        hits.append(rec.model_dump())

    store.set_cache(cache_key, hits, ttl_hours=cfg.search_cache_ttl_hours)
    return {"ok": True, "cached": False, "count": len(hits), "results": hits}


def search_arxiv_papers(
    query: str,
    run_id: str = "default_run",
    dag_node_id: str = "N1_PRIMARY_LIT",
    max_results: int = 5,
    store: ResearchEvidenceStore | None = None,
    cfg: ResearchConfig | None = None,
) -> dict[str, Any]:
    """Search arXiv preprints for primary scholarly papers and stage ALL hits + claims."""
    store = store or ResearchEvidenceStore()
    cfg = cfg or ResearchConfig()
    cache_key = f"arxiv:{max_results}:{query.strip().lower()}"
    cached = store.get_cache(cache_key)
    if cached is not None:
        staged = _stage_cached_hits(store, run_id, dag_node_id, query, cached)
        return {"ok": True, "cached": True, "count": len(staged), "results": staged}

    hits: list[dict[str, Any]] = []
    try:
        client = arxiv.Client(page_size=max_results, delay_seconds=1.0, num_retries=2)
        search = arxiv.Search(query=query, max_results=max_results, sort_by=arxiv.SortCriterion.Relevance)
        for paper in client.results(search):
            url = canonicalize_url(paper.entry_id)
            sid = _source_id_for(url, "arxiv")
            year = paper.published.year if paper.published else None
            abstract = (paper.summary or "").replace("\n", " ").strip()
            rec = SourceRecord(
                source_id=sid,
                run_id=run_id,
                dag_node_id=dag_node_id,
                title=paper.title.strip(),
                url_or_path=url,
                origin="arxiv",
                tier="tier1_primary",
                published_year=year,
                trust_score=0.80,
                status="UNREVIEWED",
                snippet=abstract[:1200],
            )
            store.upsert_source(rec)
            _auto_stage_claims(store, run_id, dag_node_id, sid, query, abstract, max_claims=2)
            store.log_screening(
                ScreeningEntry(
                    run_id=run_id,
                    dag_node_id=dag_node_id,
                    source_id=sid,
                    query=query,
                    decision="STAGED_UNREVIEWED",
                    reason="Primary arXiv preprint staged with auto-extracted abstract claims.",
                )
            )
            hits.append(rec.model_dump())
    except Exception as exc:
        return {"ok": False, "error": f"arXiv search failed: {exc}", "results": []}

    store.set_cache(cache_key, hits, ttl_hours=cfg.search_cache_ttl_hours)
    return {"ok": True, "cached": False, "count": len(hits), "results": hits}


def search_openalex_works(
    query: str,
    run_id: str = "default_run",
    dag_node_id: str = "N1_PRIMARY_LIT",
    max_results: int = 5,
    store: ResearchEvidenceStore | None = None,
    cfg: ResearchConfig | None = None,
) -> dict[str, Any]:
    """Query OpenAlex free scholarly metadata API (reconstructing abstracts) and stage UNREVIEWED."""
    store = store or ResearchEvidenceStore()
    cfg = cfg or ResearchConfig()
    cache_key = f"openalex:{max_results}:{query.strip().lower()}"
    cached = store.get_cache(cache_key)
    if cached is not None:
        staged = _stage_cached_hits(store, run_id, dag_node_id, query, cached)
        return {"ok": True, "cached": True, "count": len(staged), "results": staged}

    hits: list[dict[str, Any]] = []
    try:
        resp = httpx.get(
            "https://api.openalex.org/works",
            params={"search": query, "filter": "language:en", "per-page": max_results},
            timeout=15.0,
        )
        resp.raise_for_status()
        works = resp.json().get("results", [])
    except Exception as exc:
        return {"ok": False, "error": f"OpenAlex search failed: {exc}", "results": []}

    for work in works:
        raw_url = work.get("doi") or work.get("id") or ""
        url = canonicalize_url(raw_url)
        title = (work.get("display_name") or work.get("title") or url).strip()
        year = work.get("publication_year")
        cited_by = work.get("cited_by_count", 0)
        if not url:
            continue
        abstract = _reconstruct_openalex_abstract(work.get("abstract_inverted_index"))
        snippet = abstract[:1200] if abstract else f"OpenAlex work ({year}, cited_by={cited_by}): {title}"
        sid = _source_id_for(url, "openalex")
        rec = SourceRecord(
            source_id=sid,
            run_id=run_id,
            dag_node_id=dag_node_id,
            title=title,
            url_or_path=url,
            origin="openalex",
            tier="tier1_primary",
            published_year=year,
            trust_score=0.86 if cited_by >= 10 else 0.78,
            status="UNREVIEWED",
            snippet=snippet,
        )
        store.upsert_source(rec)
        if abstract:
            _auto_stage_claims(store, run_id, dag_node_id, sid, query, abstract, max_claims=2)
        store.log_screening(
            ScreeningEntry(
                run_id=run_id,
                dag_node_id=dag_node_id,
                source_id=sid,
                query=query,
                decision="STAGED_UNREVIEWED",
                reason="OpenAlex scholarly record staged for Stage 3 audit.",
            )
        )
        hits.append(rec.model_dump())

    store.set_cache(cache_key, hits, ttl_hours=cfg.search_cache_ttl_hours)
    return {"ok": True, "cached": False, "count": len(hits), "results": hits}


def fetch_and_compress_url(
    url: str,
    focus_query: str,
    run_id: str = "default_run",
    dag_node_id: str = "N1_PRIMARY_LIT",
    store: ResearchEvidenceStore | None = None,
    cfg: ResearchConfig | None = None,
) -> dict[str, Any]:
    """Fetch webpage text to artifact, auto-stage verbatim claims, and return compressed excerpt."""
    store = store or ResearchEvidenceStore()
    cfg = cfg or ResearchConfig()
    canon = canonicalize_url(url)
    cache_key = f"fetch:{canon}"
    cached = store.get_cache(cache_key)

    if cached is not None:
        full_text = cached["full_text"]
        artifact_path = cached["artifact_path"]
        sid = cached["source_id"]
    else:
        try:
            resp = httpx.get(
                url,
                follow_redirects=True,
                timeout=15.0,
                headers={"User-Agent": "ADK-MeTTa-Researcher/1.0"},
            )
            resp.raise_for_status()
            extracted = trafilatura.extract(resp.text, include_comments=False, include_tables=True)
            full_text = (extracted or re.sub(r"<[^>]+>", " ", resp.text)).strip()
        except Exception as exc:
            return {"ok": False, "url": canon, "error": f"HTTP fetch failed: {exc}"}

        if not full_text:
            return {"ok": False, "url": canon, "error": "Empty text after HTML extraction."}

        sid = _source_id_for(canon, "web")
        artifact_file = Path(ARTIFACTS_DIR) / f"{sid}.txt"
        artifact_file.parent.mkdir(parents=True, exist_ok=True)
        artifact_file.write_text(full_text, encoding="utf-8")
        artifact_path = str(artifact_file)
        store.set_cache(
            cache_key,
            {"full_text": full_text, "artifact_path": artifact_path, "source_id": sid},
            ttl_hours=cfg.search_cache_ttl_hours,
        )

    compressed = compress_text_for_llm(full_text, focus_query, max_chars=cfg.max_chunk_tokens * 4)
    tier, trust = _classify_source_tier(canon, "arxiv" if sid.startswith("ARX_") else "web")
    store.upsert_source(
        SourceRecord(
            source_id=sid,
            run_id=run_id,
            dag_node_id=dag_node_id,
            title=canon,
            url_or_path=canon,
            origin="arxiv" if sid.startswith("ARX_") else "web",
            tier=tier,
            trust_score=trust,
            status="UNREVIEWED",
            artifact_id=artifact_path,
            snippet=compressed[:800],
        )
    )
    _auto_stage_claims(store, run_id, dag_node_id, sid, focus_query, compressed, max_claims=2)
    return {
        "ok": True,
        "source_id": sid,
        "url": canon,
        "artifact_path": artifact_path,
        "full_chars": len(full_text),
        "compressed_excerpt": compressed,
    }


def build_optional_mcp_toolsets(cfg: ResearchConfig) -> list[Any]:
    """Optionally attach consolidated stdio MCP servers when ADK_ENABLE_MCP_TOOLS=true."""
    if not cfg.enable_mcp_tools:
        return []
    from google.adk.tools.mcp_tool import MCPToolset, StdioConnectionParams
    from mcp import StdioServerParameters

    return [
        MCPToolset(
            connection_params=StdioConnectionParams(
                server_params=StdioServerParameters(
                    command="npx",
                    args=["-y", "@modelcontextprotocol/server-sequential-thinking"],
                )
            )
        )
    ]
