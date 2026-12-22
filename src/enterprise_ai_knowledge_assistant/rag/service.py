"""End-to-end RAG orchestration service with citations, grounding gates, and injection guards."""

from __future__ import annotations

import time
import uuid

from enterprise_ai_knowledge_assistant.config import Settings
from enterprise_ai_knowledge_assistant.logging_config import get_logger
from enterprise_ai_knowledge_assistant.metrics import MetricsCollector
from enterprise_ai_knowledge_assistant.providers.base import BaseLLMProvider
from enterprise_ai_knowledge_assistant.rag.memory import ConversationMemoryStore
from enterprise_ai_knowledge_assistant.rag.prompts import SYSTEM_PROMPT, build_rag_user_prompt
from enterprise_ai_knowledge_assistant.schemas import (
    QueryRequest,
    QueryResponse,
    SourceCitation,
    TokenUsage,
)
from enterprise_ai_knowledge_assistant.security import (
    sanitize_metadata_filters,
    scan_for_prompt_injection,
)
from enterprise_ai_knowledge_assistant.vectorstore.chroma_store import ChromaVectorStore

logger = get_logger(__name__)

_REFUSAL_LOW_CONFIDENCE = (
    "I cannot answer this question because the indexed enterprise knowledge base "
    "does not contain sufficiently relevant supporting evidence."
)
_REFUSAL_INJECTION = (
    "Your request was blocked by prompt-injection security controls. "
    "Please rephrase your question to ask directly about the indexed documents."
)
_NO_EVIDENCE_PHRASES = (
    "do not have enough grounded information",
    "not enough information in the indexed documents",
    "cannot answer this question",
)


class RAGService:
    """Executes guarded retrieval-augmented generation with conversational context."""

    def __init__(
        self,
        *,
        settings: Settings,
        vector_store: ChromaVectorStore,
        llm_provider: BaseLLMProvider,
        memory: ConversationMemoryStore,
        metrics: MetricsCollector,
    ) -> None:
        self._settings = settings
        self._vector_store = vector_store
        self._llm = llm_provider
        self._memory = memory
        self._metrics = metrics

    def answer(self, request: QueryRequest, *, request_id: str | None = None) -> QueryResponse:
        total_start = time.perf_counter()
        req_id = request_id or uuid.uuid4().hex[:12]
        conversation_id = request.conversation_id or f"conv-{uuid.uuid4().hex[:10]}"
        top_k = request.top_k or self._settings.retrieval_top_k
        min_score = (
            request.min_score
            if request.min_score is not None
            else self._settings.min_similarity_score
        )

        # 1. Prompt-injection inspection on user query
        question = request.question.strip()
        injection_detected = False
        injection_signals: list[str] = []

        if self._settings.enable_prompt_injection_guard:
            scan = scan_for_prompt_injection(question)
            if scan.is_suspicious:
                injection_detected = True
                injection_signals = scan.signals
                logger.warning(
                    "prompt_injection_detected_query",
                    request_id=req_id,
                    signals=scan.signals,
                    risk_score=scan.risk_score,
                    action=self._settings.prompt_injection_action,
                )
                if self._settings.prompt_injection_action == "block":
                    total_ms = (time.perf_counter() - total_start) * 1000
                    self._metrics.record_query(
                        latency_ms=total_ms,
                        prompt_tokens=0,
                        completion_tokens=0,
                        refused=True,
                        injection_blocked=True,
                    )
                    return self._build_response(
                        answer=_REFUSAL_INJECTION,
                        conversation_id=conversation_id,
                        citations=[],
                        grounded=False,
                        refused=True,
                        refusal_reason="prompt_injection_blocked",
                        injection_detected=True,
                        injection_signals=injection_signals,
                        token_usage=TokenUsage(),
                        retrieval_ms=0.0,
                        generation_ms=0.0,
                        total_ms=total_ms,
                        request_id=req_id,
                    )
                if self._settings.prompt_injection_action == "sanitize":
                    question = scan.sanitized_text

        # 2. Validate & sanitize allowlisted metadata filters
        where = sanitize_metadata_filters(request.filters)

        # 3. Conversational query contextualization (append last user topic if follow-up is short)
        history = self._memory.get_history(conversation_id)
        retrieval_query = self._contextualize_query(question, history)

        # 4. Semantic retrieval
        ret_start = time.perf_counter()
        raw_hits = self._vector_store.similarity_search_with_score(
            retrieval_query,
            top_k=top_k,
            where=where,
        )
        retrieval_ms = (time.perf_counter() - ret_start) * 1000

        # Filter by minimum similarity score to block unsupported hallucinations
        qualified_hits = [(doc, score) for doc, score in raw_hits if score >= min_score]
        if self._settings.strict_grounding and not qualified_hits:
            total_ms = (time.perf_counter() - total_start) * 1000
            self._metrics.record_query(
                latency_ms=total_ms,
                prompt_tokens=0,
                completion_tokens=0,
                refused=True,
                injection_blocked=False,
            )
            logger.info(
                "query_refused_low_similarity",
                request_id=req_id,
                best_score=raw_hits[0][1] if raw_hits else 0.0,
                min_score=min_score,
                total_ms=round(total_ms, 2),
            )
            return self._build_response(
                answer=_REFUSAL_LOW_CONFIDENCE,
                conversation_id=conversation_id,
                citations=[],
                grounded=False,
                refused=True,
                refusal_reason="insufficient_grounding_score",
                injection_detected=injection_detected,
                injection_signals=injection_signals,
                token_usage=TokenUsage(),
                retrieval_ms=retrieval_ms,
                generation_ms=0.0,
                total_ms=total_ms,
                request_id=req_id,
            )

        selected_hits = qualified_hits if qualified_hits else raw_hits

        # 5. Indirect prompt-injection sanitization inside retrieved document chunks
        citations: list[SourceCitation] = []
        sanitized_chunks: list[str] = []
        for idx, (doc, score) in enumerate(selected_hits, start=1):
            chunk_text = doc.page_content
            if self._settings.enable_prompt_injection_guard:
                chunk_scan = scan_for_prompt_injection(chunk_text)
                if chunk_scan.is_suspicious:
                    injection_detected = True
                    injection_signals.extend(
                        f"doc:{sig}"
                        for sig in chunk_scan.signals
                        if f"doc:{sig}" not in injection_signals
                    )
                    chunk_text = chunk_scan.sanitized_text
                    logger.warning(
                        "indirect_prompt_injection_sanitized",
                        request_id=req_id,
                        chunk_id=doc.metadata.get("chunk_id"),
                        signals=chunk_scan.signals,
                    )
            sanitized_chunks.append(chunk_text)
            snippet = chunk_text[:320].replace("\n", " ").strip()
            if len(chunk_text) > 320:
                snippet += "..."
            citations.append(
                SourceCitation(
                    citation_id=idx,
                    doc_id=str(doc.metadata.get("doc_id", "unknown")),
                    chunk_id=str(doc.metadata.get("chunk_id", f"chunk-{idx}")),
                    filename=str(doc.metadata.get("filename", "unknown")),
                    page=(
                        int(doc.metadata["page"])
                        if doc.metadata.get("page") is not None
                        else None
                    ),
                    section=(
                        str(doc.metadata.get("section"))
                        if doc.metadata.get("section")
                        else None
                    ),
                    score=score,
                    snippet=snippet,
                    metadata={
                        k: v
                        for k, v in doc.metadata.items()
                        if k not in {"doc_id", "chunk_id", "sha256"}
                    },
                )
            )

        # 6. Build delimited prompt & invoke interchangeable LLM provider
        user_prompt = build_rag_user_prompt(
            question=question,
            citations=citations,
            chunk_texts=sanitized_chunks,
        )
        gen_start = time.perf_counter()
        llm_result = self._llm.generate(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            history=history,
        )
        generation_ms = (time.perf_counter() - gen_start) * 1000
        answer_text = llm_result.text.strip() or _REFUSAL_LOW_CONFIDENCE

        refused = any(phrase in answer_text.lower() for phrase in _NO_EVIDENCE_PHRASES)
        grounded = bool(citations) and not refused

        # Update conversation memory only for non-blocked queries
        self._memory.append_exchange(conversation_id, question, answer_text)

        total_ms = (time.perf_counter() - total_start) * 1000
        self._metrics.record_query(
            latency_ms=total_ms,
            prompt_tokens=llm_result.token_usage.prompt_tokens,
            completion_tokens=llm_result.token_usage.completion_tokens,
            refused=refused,
            injection_blocked=False,
        )
        logger.info(
            "rag_query_completed",
            request_id=req_id,
            conversation_id=conversation_id,
            citations=len(citations),
            grounded=grounded,
            refused=refused,
            prompt_tokens=llm_result.token_usage.prompt_tokens,
            completion_tokens=llm_result.token_usage.completion_tokens,
            retrieval_ms=round(retrieval_ms, 2),
            generation_ms=round(generation_ms, 2),
            total_ms=round(total_ms, 2),
            llm_provider=llm_result.provider_name,
        )
        return self._build_response(
            answer=answer_text,
            conversation_id=conversation_id,
            citations=citations if not refused else [],
            grounded=grounded,
            refused=refused,
            refusal_reason="model_declined_insufficient_context" if refused else None,
            injection_detected=injection_detected,
            injection_signals=injection_signals,
            token_usage=llm_result.token_usage,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            total_ms=total_ms,
            request_id=req_id,
        )

    @staticmethod
    def _contextualize_query(question: str, history: list[dict[str, str]]) -> str:
        """Lightly enrich short follow-up questions using the prior user turn."""
        if not history or len(question.split()) > 10:
            return question
        prior_users = [turn["content"] for turn in history if turn.get("role") == "user"]
        if not prior_users:
            return question
        return f"{prior_users[-1]} {question}"

    def _build_response(
        self,
        *,
        answer: str,
        conversation_id: str,
        citations: list[SourceCitation],
        grounded: bool,
        refused: bool,
        refusal_reason: str | None,
        injection_detected: bool,
        injection_signals: list[str],
        token_usage: TokenUsage,
        retrieval_ms: float,
        generation_ms: float,
        total_ms: float,
        request_id: str,
    ) -> QueryResponse:
        return QueryResponse(
            answer=answer,
            conversation_id=conversation_id,
            citations=citations,
            grounded=grounded,
            refused=refused,
            refusal_reason=refusal_reason,
            injection_detected=injection_detected,
            injection_signals=injection_signals,
            token_usage=token_usage,
            retrieval_latency_ms=round(retrieval_ms, 2),
            generation_latency_ms=round(generation_ms, 2),
            total_latency_ms=round(total_ms, 2),
            llm_provider=self._llm.provider_name,
            llm_model=self._llm.model_name,
            embedding_provider=self._vector_store.embedding_provider_name,
            embedding_model=self._vector_store.embedding_model_name,
            request_id=request_id,
        )
