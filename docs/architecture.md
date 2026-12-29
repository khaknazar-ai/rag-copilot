# Architecture

## Product

Kazakhstan Consular Services RAG Copilot is a service-aware RAG assistant for Kazakhstan consular services in China.

The assistant answers with citations from a structured official-source corpus and refuses or escalates unsupported, out-of-scope, or sensitive requests.

## High-level architecture

official-source structured corpus
  -> ingestion
  -> chunking
  -> embeddings
  -> Qdrant vector index
  -> intent/source router
  -> source-restricted retrieval
  -> optional reranking
  -> grounded answer generation
  -> citation post-processing
  -> FastAPI API
  -> Streamlit UI
  -> Redis cache
  -> PostgreSQL metadata logging
  -> monitoring dashboard
  -> evaluation suite

## Routing policy

The published project routes questions with keyword rules in `app/retrieval/domain_intent.py`. An optional learned classifier takes over the service routing when its model file is present; that file is not included.

1. Questions about fraud, bypassing rules, false documents, or approval guarantees may only use the safety policy document.
2. A recognised service is restricted to its own source files.
3. If those files are not indexed, or the service is not recognised, all documents are searched. This never applies to safety questions.
4. In the default semantic mode, every result must reach the similarity threshold. If none does, the assistant refuses.

Restricting sources reduces unrelated citations but does not rule them out: a question that uses step 3 can cite several documents.

## Core services

- FastAPI backend for /chat and health checks. Documents are indexed by a separate one-off `indexer` container.
- Qdrant vector database for semantic retrieval.
- Redis response cache for repeated /chat queries.
- PostgreSQL metadata DB for source, chunk, and query-event logging.
- Streamlit user UI and monitoring dashboard.
- Docker Compose deployment for API, frontend, monitoring, Qdrant, Redis, and PostgreSQL.

## Model layer

The project includes:

- local deterministic grounded generation for tests and offline development;
- strict Ollama local LLM mode;
- OpenAI-compatible client layer;
- multilingual `bge-m3` embeddings through Ollama, the Docker default;
- local hashing embeddings for tests and offline development;
- optional multilingual SentenceTransformer embeddings;
- optional cross-encoder reranker.
