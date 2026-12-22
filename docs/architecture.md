# Architecture Overview

`enterprise-ai-knowledge-assistant` follows a layered, provider-agnostic Retrieval-Augmented Generation (RAG) architecture designed for security, testability, and operational observability.

## System Component Diagram

```mermaid
flowchart LR
    subgraph Client["Presentation Layer"]
        UI["Streamlit UI (Upload, Library, Chat, Metrics)"]
    end

    subgraph API["API Layer (FastAPI)"]
        MW["Middleware (Request ID, CORS, Timing, Error Handler)"]
        AUTH["Optional X-API-Key Guard"]
        ROUTES["REST Endpoints (/health, /documents, /query, /metrics)"]
    end

    subgraph Security["Security & Guardrails"]
        VAL["Upload Validator (Extension, Size, Magic Bytes)"]
        INJ["Prompt-Injection Detector & Sanitizer"]
        FIL["Allowlisted Metadata Filter Sanitizer"]
    end

    subgraph Core["RAG & Ingestion Core"]
        ING["IngestionService (SHA256 Dedup + Incremental Index)"]
        CHK["DocumentChunker (RecursiveCharacterTextSplitter)"]
        RAG["RAGService (Grounding Gate + Citations)"]
        MEM["ConversationMemoryStore (Sliding Window)"]
        EMB["EmbeddingBackend (Bedrock Titan v2 / Ollama / HF / Local)"]
        LLM["BaseLLMProvider (Bedrock Converse / Ollama / Local)"]
    end

    subgraph Storage["Persistence Layer"]
        CHROMA["ChromaDB (Persistent Cosine HNSW)"]
        REG["DocumentRegistry (Atomic JSON SHA256 Index)"]
        FILES["Stored Source Files (Re-index Support)"]
        S3["Optional AWS S3 (Terraform IaC)"]
    end

    UI --> MW --> AUTH --> ROUTES
    ROUTES --> VAL --> ING --> CHK --> EMB --> CHROMA
    ING --> REG
    ING --> FILES
    ING -.-> S3
    ROUTES --> INJ --> FIL --> RAG
    RAG --> MEM
    RAG --> EMB
    RAG --> CHROMA
    RAG --> LLM
```

## RAG Query Sequence

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit UI
    participant API as FastAPI
    participant Guard as Security Guard
    participant Store as ChromaDB
    participant LLM as LLM Provider

    User->>UI: Ask question (+ optional metadata filters)
    UI->>API: POST /api/v1/query
    API->>Guard: Scan query for prompt injection & validate filters
    alt Injection blocked
        Guard-->>API: Block with refusal_reason=prompt_injection_blocked
        API-->>UI: Safe refusal response (0 tokens)
    else Safe query
        API->>Store: Cosine similarity search (top_k, where)
        Store-->>API: Ranked chunks + similarity scores
        alt Best score < MIN_SIMILARITY_SCORE
            API-->>UI: Grounding refusal (no unsupported answer)
        else Sufficient evidence
            API->>Guard: Sanitize retrieved chunks (indirect injection + XML escape)
            API->>LLM: Hardened system prompt + delimited <context> + history
            LLM-->>API: Grounded answer with [n] citations + token usage
            API-->>UI: Answer, citations, latency & token telemetry
        end
    end
```

## Key Design Decisions

1. **Zero Hardcoded Credentials or Model IDs**: `pydantic-settings` reads every provider selection and model identifier from environment variables and fails fast when required values are missing.
2. **Interchangeable Providers via Strategy Pattern**: `EmbeddingBackend` and `BaseLLMProvider` decouple RAG orchestration from AWS Bedrock, Ollama, HuggingFace, or the deterministic offline local provider.
3. **SHA256 Deduplication & Incremental Indexing**: Identical content is skipped to save embedding spend; same-filename updates replace stale vectors atomically; raw copies support future re-indexing when chunking settings change.
4. **Unified Bedrock Converse API**: Uses `langchain-aws` `ChatBedrockConverse` for standardized multi-turn messaging and native `usage_metadata` token accounting.
5. **Defense-in-Depth**: Both user questions and retrieved chunks are scanned for prompt-injection signatures and wrapped in sanitized XML delimiters.
