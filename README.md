# Consular Services RAG Copilot

A FastAPI and Streamlit RAG demo for informational questions about Kazakhstan consular services in China. It retrieves from user-provided documents through Qdrant and can generate answers with a local Ollama service. It does not replace official consular advice.

## Run locally

Requirements: Docker Compose and [Ollama](https://ollama.com/) with two models, one for answers and one for multilingual search:

```powershell
ollama pull qwen2.5:1.5b
ollama pull bge-m3
```

1. Copy `.env.example` to `.env` and set a local `POSTGRES_PASSWORD`.
2. Add documents. To try the demo, copy the fictional samples:

   ```powershell
   New-Item -ItemType Directory -Force data/raw | Out-Null
   Copy-Item -Recurse -Force data/sample/* data/raw/
   ```

   Or add your own `.md` or `.txt` files under `data/raw/`. The original source corpus and model artifacts are not included. Use source filenames configured in `app/retrieval/domain_intent.py`, or update that routing policy for your documents.
3. Start the services and index your documents:

   ```powershell
   docker compose up --build -d
   docker compose --profile ingest run --rm indexer
   ```

The API is at `http://localhost:8000/docs`; the chat UI is at `http://localhost:8501`; the monitoring UI is at `http://localhost:8502`. Published ports bind to loopback. Query logging is disabled by default; set `QUERY_LOG_ENABLED=true` only when you want to store raw questions locally.

## Instructions and results

Run the tests with Python 3.11+:

```powershell
python -m pip install -r requirements-docker.txt pytest -c constraints.txt
python -m pytest
```

`qwen2.5:1.5b` is small and fast, but it can misread a document, especially when answering in Russian. For better answers, set `OLLAMA_MODEL` in `.env` to a larger installed model such as `qwen3.5:9b-q4_K_M`. Run the indexer again after changing the embedding model or the documents.

- [Architecture](docs/architecture.md) and [limitations](docs/limitations.md)
- [Evaluation summary](docs/evaluation.md)

Retrieval on the held-out questions in [`eval/questions.jsonl`](eval/questions.jsonl), using the seven sample documents:

| Search | Correct document first | Unrelated questions refused |
| --- | --- | --- |
| Word hashing (before) | 8 / 18 | 6 / 12 |
| `bge-m3` with a score threshold (now) | 14 / 18 | 12 / 12 |

The [evaluation summary](docs/evaluation.md) explains the method and its limits.

Earlier router results: the offline evaluation measured 1.000 accuracy on a clean holdout of 36 questions (154 training examples and no exact normalized text overlap) and 0.617 ± 0.064 mean accuracy in three-fold cross-validation. The source policy scored 1.000 on 18 source-scored examples. These router figures are small, domain-specific historical results, not evidence of general answer quality or production readiness, and they were not rerun for this public candidate. That classifier and its datasets are not included.

## Libraries

[FastAPI](https://fastapi.tiangolo.com/), [Uvicorn](https://uvicorn.dev/), [Pydantic and Settings](https://docs.pydantic.dev/latest/), [python-dotenv](https://github.com/theskumar/python-dotenv), [Qdrant Client](https://python-client.qdrant.tech/), [Redis](https://redis.io/docs/latest/), [Psycopg 3](https://www.psycopg.org/psycopg3/docs/), [Streamlit](https://docs.streamlit.io/), [Requests](https://requests.readthedocs.io/en/stable/), [Pandas](https://pandas.pydata.org/docs/), [NumPy](https://numpy.org/doc/stable/), [OpenAI Python](https://github.com/openai/openai-python), and [tqdm](https://tqdm.github.io/) are used by the app. Optional ML paths use [scikit-learn](https://scikit-learn.org/stable/), [joblib](https://joblib.readthedocs.io/en/stable/), and [Sentence Transformers](https://www.sbert.net/); install these with the `ml` extra in `pyproject.toml`. Local services include [Qdrant](https://qdrant.tech/documentation/), [Redis](https://redis.io/docs/latest/), [PostgreSQL](https://www.postgresql.org/docs/), and [Ollama](https://docs.ollama.com/). Dependency ranges are in `requirements-docker.txt`; the exact tested versions are in `constraints.txt`.
