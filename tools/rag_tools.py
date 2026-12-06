"""Low-RAM Hybrid RAG tools (PyMuPDF + Trafilatura + SQLite FTS5 + embedded Qdrant + FastEmbed)."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any
import uuid

from ..config import QDRANT_DIR, ResearchConfig
from ..schemas import SourceRecord
from ..storage.evidence_store import ResearchEvidenceStore


logger = logging.getLogger("research_system.rag")

_EMBEDDER: Any = None
_QDRANT: Any = None


def _get_embedder(model_name: str):
    """Lazily initialize FastEmbed on CPU (~150 MB RAM) only when vector search is called."""
    global _EMBEDDER
    if _EMBEDDER is None:
        from fastembed import TextEmbedding

        _EMBEDDER = TextEmbedding(model_name=model_name)
    return _EMBEDDER


def _get_qdrant(collection_name: str = "research_chunks"):
    """Lazily open embedded Qdrant storage on disk (no Docker or external server)."""
    global _QDRANT
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, VectorParams

    if _QDRANT is None:
        _QDRANT = QdrantClient(path=str(QDRANT_DIR))

    collections = {c.name for c in _QDRANT.get_collections().collections}
    if collection_name not in collections:
        _QDRANT.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=384, distance=Distance.COSINE),
        )
    return _QDRANT, collection_name


def chunk_text(text: str, max_chars: int = 2400, overlap_chars: int = 250) -> list[str]:
    """Split text into bounded chunks (~600 tokens) to protect tight free-tier TPM limits."""
    cleaned = "\n".join(line.rstrip() for line in text.splitlines() if line.strip())
    if not cleaned:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + max_chars)
        chunks.append(cleaned[start:end])
        if end >= len(cleaned):
            break
        start = max(start + 1, end - overlap_chars)
    return chunks


def extract_text_from_file(file_path: Path) -> list[tuple[str, str]]:
    """Extract (section_anchor, text) pairs from PDF, Markdown, or TXT files."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        import fitz  # PyMuPDF

        pages: list[tuple[str, str]] = []
        with fitz.open(file_path) as doc:
            for idx, page in enumerate(doc, start=1):
                txt = page.get_text("text").strip()
                if txt:
                    pages.append((f"page_{idx}", txt))
        return pages

    raw = file_path.read_text(encoding="utf-8", errors="ignore").strip()
    return [("full_text", raw)] if raw else []


def ingest_local_document(
    file_path: str,
    run_id: str = "global_corpus",
    dag_node_id: str = "N3_LOCAL_CORPUS",
    store: ResearchEvidenceStore | None = None,
    cfg: ResearchConfig | None = None,
    use_vectors: bool = True,
) -> dict[str, Any]:
    """Index a local PDF, Markdown, or text file into SQLite FTS5 and optional embedded Qdrant.

    Every ingested document enters as UNREVIEWED until Stage 3 audits it.
    """
    store = store or ResearchEvidenceStore()
    cfg = cfg or ResearchConfig()
    path = Path(file_path).resolve()
    if not path.is_file():
        return {"ok": False, "error": f"File not found: {file_path}"}

    sections = extract_text_from_file(path)
    if not sections:
        return {"ok": False, "error": f"No readable text extracted from {path.name}"}

    digest = hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:10]
    source_id = f"LOC_{digest}"
    store.clear_fts_for_source(source_id)

    chunk_records: list[tuple[str, str]] = []
    for anchor, section_text in sections:
        for idx, chunk in enumerate(chunk_text(section_text), start=1):
            chunk_anchor = f"{anchor}_c{idx}"
            store.index_fts_chunk(source_id, path.name, chunk_anchor, chunk)
            chunk_records.append((chunk_anchor, chunk))

    vector_indexed = 0
    vector_note = "fts_only"
    if use_vectors and chunk_records:
        try:
            from qdrant_client.models import PointStruct

            embedder = _get_embedder(cfg.fastembed_model)
            client, col = _get_qdrant()
            texts = [c[1] for c in chunk_records]
            vectors = list(embedder.embed(texts))
            points = [
                PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{source_id}:{anchor}")),
                    vector=vec.tolist(),
                    payload={
                        "source_id": source_id,
                        "doc_title": path.name,
                        "section_anchor": anchor,
                        "content": text,
                    },
                )
                for (anchor, text), vec in zip(chunk_records, vectors)
            ]
            client.upsert(collection_name=col, points=points)
            vector_indexed = len(points)
            vector_note = "qdrant_and_fts5"
        except Exception as exc:
            logger.warning("Vector indexing skipped (%s); FTS5 keyword index active.", exc)
            vector_note = f"fts5_fallback ({exc})"

    snippet = chunk_records[0][1][:500] if chunk_records else ""
    store.upsert_source(
        SourceRecord(
            source_id=source_id,
            run_id=run_id,
            dag_node_id=dag_node_id,
            title=path.name,
            url_or_path=str(path),
            origin="local_rag",
            tier="local_private",
            trust_score=0.75,
            status="UNREVIEWED",
            snippet=snippet,
        )
    )
    return {
        "ok": True,
        "source_id": source_id,
        "title": path.name,
        "chunks_indexed": len(chunk_records),
        "vector_chunks": vector_indexed,
        "index_mode": vector_note,
    }


def hybrid_search_local_corpus(
    query: str,
    top_k: int = 5,
    store: ResearchEvidenceStore | None = None,
    cfg: ResearchConfig | None = None,
    use_vectors: bool = True,
) -> dict[str, Any]:
    """Search local indexed PDFs/notes via Reciprocal Rank Fusion (SQLite FTS5 + Qdrant)."""
    store = store or ResearchEvidenceStore()
    cfg = cfg or ResearchConfig()

    fts_hits = store.search_fts(query, limit=top_k * 2)
    vec_hits: list[dict[str, Any]] = []

    if use_vectors:
        try:
            embedder = _get_embedder(cfg.fastembed_model)
            client, col = _get_qdrant()
            q_vec = next(iter(embedder.embed([query]))).tolist()
            resp = client.query_points(collection_name=col, query=q_vec, limit=top_k * 2)
            for pt in resp.points:
                payload = pt.payload or {}
                vec_hits.append(
                    {
                        "source_id": payload.get("source_id", ""),
                        "doc_title": payload.get("doc_title", ""),
                        "section_anchor": payload.get("section_anchor", ""),
                        "content": payload.get("content", ""),
                        "score": pt.score,
                    }
                )
        except Exception as exc:
            logger.debug("Vector query unavailable (%s); returning FTS5 matches.", exc)

    # Reciprocal Rank Fusion across exact keyword matches and semantic vector hits
    scores: dict[tuple[str, str], float] = {}
    items: dict[tuple[str, str], dict[str, Any]] = {}
    for rank, hit in enumerate(fts_hits, start=1):
        key = (hit["source_id"], hit["section_anchor"])
        scores[key] = scores.get(key, 0.0) + 1.0 / (60 + rank)
        items[key] = hit
    for rank, hit in enumerate(vec_hits, start=1):
        key = (hit["source_id"], hit["section_anchor"])
        scores[key] = scores.get(key, 0.0) + 1.0 / (60 + rank)
        items.setdefault(key, hit)

    ranked_keys = sorted(scores, key=lambda k: scores[k], reverse=True)[:top_k]
    results = [
        {
            **items[k],
            "rrf_score": round(scores[k], 6),
        }
        for k in ranked_keys
    ]
    return {"ok": True, "query": query, "count": len(results), "results": results}


def compress_text_for_llm(text: str, query: str, max_chars: int = 4500) -> str:
    """CPU-side relevance compression so free-tier TPM limits never overflow."""
    chunks = chunk_text(text, max_chars=1200, overlap_chars=150)
    if not chunks:
        return ""
    if sum(len(c) for c in chunks) <= max_chars:
        return "\n---\n".join(chunks)

    q_terms = {t.lower() for t in query.split() if len(t) >= 3}
    scored: list[tuple[int, int, str]] = []
    for idx, ch in enumerate(chunks):
        low = ch.lower()
        hits = sum(low.count(term) for term in q_terms)
        scored.append((hits, -idx, ch))
    scored.sort(reverse=True)

    selected: list[str] = []
    total = 0
    for _, _, ch in scored:
        if total + len(ch) > max_chars:
            break
        selected.append(ch)
        total += len(ch)
    return "\n---\n".join(selected) if selected else chunks[0][:max_chars]


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Ingest local PDF/Markdown/TXT files into Hybrid RAG.")
    parser.add_argument("files", nargs="+", help="Local file paths to index.")
    args = parser.parse_args()
    for fp in args.files:
        print(json.dumps(ingest_local_document(fp), indent=2))
