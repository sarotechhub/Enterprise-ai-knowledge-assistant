# Enterprise AI Knowledge Assistant

An enterprise-grade, security-hardened Retrieval-Augmented Generation (RAG) platform built with **Python 3.12**, **uv**, **LangChain**, **AWS Bedrock**, **ChromaDB**, **FastAPI**, **Streamlit**, **Pydantic**, **Docker**, and **Pytest**.

---

## Architecture

```mermaid
flowchart LR
    UI["Streamlit UI (Upload · Chat · Citations · Metrics)"] --> API["FastAPI REST Service"]
    API --> SEC["Security Controls (Upload Validation · Injection Guard · Filter Allowlist)"]
    SEC --> ING["Ingestion Pipeline (PDF · DOCX · TXT · MD · SHA256 Dedup)"]
    SEC --> RAG["RAG Service (Grounding Gate · Citations · Memory)"]
    ING --> EMB["Embedding Provider (Titan v2 / Ollama / HF / Local)"]
    RAG --> EMB
    EMB --> VDB["ChromaDB (Persistent Vector Store)"]
    RAG --> LLM["LLM Provider (Bedrock Converse / Ollama / Local)"]
```

See [docs/architecture.md](docs/architecture.md) for the full component and sequence diagrams, [docs/security.md](docs/security.md) for the security controls matrix, and [docs/aws_cleanup.md](docs/aws_cleanup.md) for AWS cost cleanup instructions.

---

## Features

- **Multi-format ingestion**: PDF (`pypdf`), DOCX (`python-docx`, including tables and headings), TXT, and Markdown (section-aware splitting).
- **Configurable chunking & metadata**: `CHUNK_SIZE`, `CHUNK_OVERLAP`, department/category/author/version metadata, deterministic chunk IDs.
- **SHA256 deduplication & incremental indexing**: Exact duplicates are skipped; modified same-filename uploads cleanly replace prior vectors.
- **Deletion & re-indexing**: Full delete across registry + ChromaDB + stored source files, plus explicit re-index endpoint with optional chunk overrides.
- **Interchangeable providers (zero hardcoded model IDs)**:
  - **Embeddings**: AWS Bedrock (`amazon.titan-embed-text-v2:0` via env), Ollama, HuggingFace (`local-hf` extra), or deterministic offline `local` feature-hash embeddings.
  - **LLM**: AWS Bedrock (`ChatBedrockConverse` via inference profile ID in env), Ollama, or deterministic offline `local` grounded extractive synthesizer.
- **Grounded RAG with citations & memory**: Multi-turn sliding-window memory, metadata filtering, similarity-threshold refusal, and inline `[n]` source citations.
- **Security & prompt-injection defense**: Upload magic-byte checks, path-traversal protection, direct & indirect injection scanning, XML delimiter escaping, allowlisted metadata filters, and optional `X-API-Key` authentication.
- **Observability**: `structlog` JSON logs with `X-Request-ID`, latency P50/P95, prompt/completion/total token tracking, duplicate skips, and refusal metrics.
- **Evaluation & Testing**: Synthetic golden dataset (`data/eval/golden_dataset.json`), offline RAG evaluator (`scripts/evaluate_rag.py`), unit tests, FastAPI integration tests, and mocked AWS Bedrock tests.
- **Deployment & IaC**: Non-root multi-stage Dockerfiles, `docker-compose.yml`, GitHub Actions CI, and optional Terraform for private encrypted S3 + least-privilege IAM.

---

## Quick Start (Local Mode — Zero AWS Cost)

### 1. Install `uv` and Python 3.12

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
uv python install 3.12
```

### 2. Configure environment & install dependencies

```powershell
Copy-Item .env.example .env
uv sync --extra dev
```

### 3. Generate sample PDF & DOCX documents

```powershell
uv run python scripts/generate_sample_docs.py
```

### 4. Start the FastAPI backend

```powershell
uv run uvicorn enterprise_ai_knowledge_assistant.api.main:create_app --factory --host 127.0.0.1 --port 8000 --reload
```

API docs available at: `http://127.0.0.1:8000/docs`

### 5. Start the Streamlit UI (in a second terminal)

```powershell
uv run streamlit run src/enterprise_ai_knowledge_assistant/ui/app.py
```

UI available at: `http://127.0.0.1:8501`

---

## Enabling AWS Bedrock (Production / Cloud Mode)

Verify available models and inference profiles in your region first (never hardcode IDs):

```powershell
aws sts get-caller-identity
aws bedrock list-foundation-models --region us-east-1 --by-output-modality EMBEDDING --query "modelSummaries[].modelId"
aws bedrock list-inference-profiles --region us-east-1 --query "inferenceProfileSummaries[].{id:inferenceProfileId,status:status}" --output table
```

Then update `.env`:

```env
EMBEDDING_PROVIDER=bedrock
LLM_PROVIDER=bedrock
AWS_REGION=us-east-1
BEDROCK_EMBEDDING_MODEL_ID=<verified-embedding-model-id>
BEDROCK_EMBEDDING_DIMENSIONS=512
BEDROCK_EMBEDDING_NORMALIZE=true
BEDROCK_LLM_MODEL_ID=<verified-inference-profile-id>
```

> **Note**: If you switch embedding models after indexing documents, either re-index all documents or set a new `CHROMA_COLLECTION_NAME` to avoid vector dimension mismatch.

---

## API Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Container/orchestrator health check |
| `GET` | `/api/v1/health` | Versioned health check with active provider details |
| `POST` | `/api/v1/documents/ingest` | Multipart upload (`file`, `metadata_json`, `force_reindex`) |
| `GET` | `/api/v1/documents` | List all indexed documents |
| `POST` | `/api/v1/documents/{doc_id}/reindex` | Re-chunk & re-embed stored document |
| `DELETE` | `/api/v1/documents/{doc_id}` | Delete document from registry & ChromaDB |
| `POST` | `/api/v1/query` | Semantic search + grounded RAG answer with citations |
| `DELETE` | `/api/v1/conversations/{conversation_id}` | Clear conversational memory |
| `GET` | `/api/v1/metrics` | Latency, token usage, dedup, and security telemetry |

---

## Testing & RAG Evaluation

```powershell
# Run lint
uv run ruff check src tests scripts

# Run unit, API integration, and mocked AWS Bedrock tests
uv run pytest

# Run offline RAG evaluation against the synthetic golden dataset
uv run python scripts/evaluate_rag.py
```

---

## Docker Compose

```powershell
docker compose up --build
```

- FastAPI: `http://localhost:8000`
- Streamlit UI: `http://localhost:8501`
- Persistent data volume: `eka_data`

---

## Optional Terraform (S3 + Least-Privilege IAM)

See [terraform/README.md](terraform/README.md) and [docs/aws_cleanup.md](docs/aws_cleanup.md).

---

## Step-by-Step Build & Verification Summary

1. **Scaffold & Config**: Typed `pydantic-settings`, `structlog`, `.env.example`, `.python-version`.
2. **Ingestion & Dedup**: Loaders (PDF/DOCX/TXT/MD), `RecursiveCharacterTextSplitter`, SHA256 atomic JSON registry.
3. **Providers & ChromaDB**: `BedrockEmbeddings` / `Ollama` / `HuggingFace` / `LocalHashEmbeddings`, `ChatBedrockConverse` / `Ollama` / `LocalGroundedLLMProvider`, persistent cosine HNSW ChromaDB.
4. **RAG & Guardrails**: Hardened XML-delimited prompts, direct & indirect injection scanning, similarity refusal gate, sliding-window memory.
5. **FastAPI Service**: Full REST API with request-ID middleware, CORS, optional `X-API-Key`, structured error handling.
6. **Streamlit UI**: Multi-tab interface for chat, citations, upload/library, and live metrics.
7. **Quality & Eval**: Golden dataset, offline evaluator, unit tests, API integration tests, mocked AWS Bedrock tests.
8. **DevOps & Docs**: Dockerfiles, Compose, GitHub Actions CI, Terraform IaC, security matrix, architecture docs, AWS cleanup guide.
