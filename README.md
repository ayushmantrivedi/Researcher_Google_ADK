# Outer-DAG + MeTTa Recursive-Audit Research System (`research_system`)

A neuro-symbolic multi-agent research environment built natively on **Google ADK (`google-adk 2.14.0` `Workflow`)** and **MeTTa (`hyperon 0.2.10`)**, calibrated for 8 GB RAM laptops and free-tier fallback cascades.

## Native Google ADK Architecture
- **Root Node (`Workflow`):** `START -> compile_dag_node -> (literature_web_scout, counter_evidence_scout, local_corpus_agent) -> JoinNode -> metta_audit_node -> {repair: skeptic_auditor, synthesize: terminal_synthesizer}` (`skeptic_auditor -> metta_audit_node` is the sole cycle in the graph).
- **ADK Services & Plugins:** `App` with `QuotaGuardPlugin`, `ReflectAndRetryToolPlugin`, `ContextFilterPlugin`, `SaveFilesAsArtifactsPlugin`, `EventsCompactionConfig`, `FileArtifactService`, `SqliteSessionService`, and `SqliteMemoryService` (`load_artifacts` + `load_memory`).
- **Fallback Open (`FallbackModel`):** Fails over cleanly across `gemini-3.5-flash` ↔ `gemini-3.5-flash-lite` ↔ optional `GROQ_API_KEY` (`LiteLlm`) ↔ optional local `Ollama`.

## Running via Native Google ADK Commands
From `d:\Ayushman Journey\google ADK`:

```powershell
# 1. Interactive Web UI
.\.venv\Scripts\adk.exe web

# 2. ADK Own CLI (with SQLite sessions + SQLite FTS5 memory)
.\.venv\Scripts\adk.exe run research_system --memory_service_uri sqlite:///research_system/data/adk_memory.db "Compare HyDE vs dense retrieval for multi-hop RAG"

# 3. Optional: Pre-ingest local PDFs/notes into Hybrid RAG
.\.venv\Scripts\python.exe -m research_system.tools.rag_tools path\to\paper.pdf

# 4. Native ADK Evaluation
.\.venv\Scripts\adk.exe eval research_system research_system\evals\research_eval.evalset.json --config_file_path research_system\evals\test_config.json --print_detailed_results
```

## Verification & Offline Benchmark
```powershell
.\.venv\Scripts\python.exe -m pytest research_system\tests\test_research_system.py -v
.\.venv\Scripts\python.exe -m research_system.evals.run_benchmark --mode offline-replay
```
