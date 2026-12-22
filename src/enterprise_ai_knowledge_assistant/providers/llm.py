"""Interchangeable LLM provider factory: AWS Bedrock Converse, Ollama, and Local Grounded."""

from __future__ import annotations

import re
from typing import Any

import httpx
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from enterprise_ai_knowledge_assistant.config import Settings
from enterprise_ai_knowledge_assistant.providers.base import (
    BaseLLMProvider,
    LLMResult,
    estimate_tokens,
)
from enterprise_ai_knowledge_assistant.providers.embeddings import create_bedrock_runtime_client
from enterprise_ai_knowledge_assistant.schemas import TokenUsage

_DOC_BLOCK_RE = re.compile(
    r'<document\s+id="(\d+)"[^>]*>(.*?)</document>',
    re.DOTALL | re.IGNORECASE,
)
_QUESTION_RE = re.compile(r"<question>(.*?)</question>", re.DOTALL | re.IGNORECASE)
_WORD_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_STOP = frozenset(
    {
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "to",
        "of",
        "in",
        "on",
        "for",
        "with",
        "and",
        "or",
        "what",
        "how",
        "when",
        "where",
        "who",
        "which",
        "tell",
        "me",
        "about",
        "does",
        "do",
        "can",
        "should",
        "please",
        "according",
        "document",
    }
)


class BedrockConverseLLMProvider(BaseLLMProvider):
    """AWS Bedrock LLM provider built on LangChain's unified ``ChatBedrockConverse`` API."""

    def __init__(
        self,
        *,
        model_id: str,
        region: str,
        temperature: float,
        max_tokens: int,
        boto_client: Any,
    ) -> None:
        from langchain_aws import ChatBedrockConverse

        self.provider_name = "bedrock"
        self.model_name = model_id
        self._chat = ChatBedrockConverse(
            model=model_id,
            region_name=region,
            client=boto_client,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        history: list[dict[str, str]] | None = None,
    ) -> LLMResult:
        messages: list[BaseMessage] = [SystemMessage(content=system_prompt)]
        for turn in history or []:
            role = turn.get("role", "")
            content = turn.get("content", "")
            if not content:
                continue
            if role == "user":
                messages.append(HumanMessage(content=content))
            elif role == "assistant":
                messages.append(AIMessage(content=content))
        messages.append(HumanMessage(content=user_prompt))

        response = self._chat.invoke(messages)
        text = self._extract_text(response.content)
        usage = self._extract_usage(response, system_prompt, user_prompt, text)
        return LLMResult(
            text=text,
            provider_name=self.provider_name,
            model_name=self.model_name,
            token_usage=usage,
        )

    @staticmethod
    def _extract_text(content: Any) -> str:
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
            return "\n".join(parts).strip()
        return str(content).strip()

    @staticmethod
    def _extract_usage(
        response: Any,
        system_prompt: str,
        user_prompt: str,
        output_text: str,
    ) -> TokenUsage:
        usage_meta = getattr(response, "usage_metadata", None)
        if isinstance(usage_meta, dict) and (
            usage_meta.get("input_tokens") or usage_meta.get("output_tokens")
        ):
            prompt_tokens = int(usage_meta.get("input_tokens", 0))
            completion_tokens = int(usage_meta.get("output_tokens", 0))
            total = int(usage_meta.get("total_tokens", prompt_tokens + completion_tokens))
            return TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total,
                estimated=False,
            )
        p_tok = estimate_tokens(system_prompt + "\n" + user_prompt)
        c_tok = estimate_tokens(output_text)
        return TokenUsage(
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=p_tok + c_tok,
            estimated=True,
        )


class OllamaLLMProvider(BaseLLMProvider):
    """Local Ollama chat provider using the ``/api/chat`` REST endpoint."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        temperature: float = 0.1,
        timeout: float = 120.0,
    ) -> None:
        self.provider_name = "ollama"
        self.model_name = model
        self._base_url = base_url.rstrip("/")
        self._temperature = temperature
        self._timeout = timeout

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        history: list[dict[str, str]] | None = None,
    ) -> LLMResult:
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for turn in history or []:
            if turn.get("role") in {"user", "assistant"} and turn.get("content"):
                messages.append({"role": turn["role"], "content": turn["content"]})
        messages.append({"role": "user", "content": user_prompt})

        response = httpx.post(
            f"{self._base_url}/api/chat",
            json={
                "model": self.model_name,
                "messages": messages,
                "stream": False,
                "options": {"temperature": self._temperature},
            },
            timeout=self._timeout,
        )
        response.raise_for_status()
        payload = response.json()
        text = str(payload.get("message", {}).get("content", "")).strip()
        prompt_tokens = int(payload.get("prompt_eval_count") or estimate_tokens(user_prompt))
        completion_tokens = int(payload.get("eval_count") or estimate_tokens(text))
        return LLMResult(
            text=text,
            provider_name=self.provider_name,
            model_name=self.model_name,
            token_usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                estimated="prompt_eval_count" not in payload,
            ),
        )


class LocalGroundedLLMProvider(BaseLLMProvider):
    """Deterministic extractive synthesizer for offline mode & reproducible tests.

    Extracts only the most relevant sentences directly from provided ``<document>``
    blocks with ``[n]`` citations. Never invents facts outside the context.
    """

    provider_name = "local"
    model_name = "local-extractive-grounded-v1"

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        history: list[dict[str, str]] | None = None,
    ) -> LLMResult:
        q_match = _QUESTION_RE.search(user_prompt)
        question = q_match.group(1).strip() if q_match else user_prompt
        q_terms = {w for w in _WORD_RE.findall(question.lower()) if w not in _STOP and len(w) > 1}

        doc_blocks = _DOC_BLOCK_RE.findall(user_prompt)
        scored_sentences: list[tuple[int, int, str, int]] = []

        for cid_str, body in doc_blocks:
            cid = int(cid_str)
            for raw_sent in _SENTENCE_SPLIT_RE.split(body.strip()):
                sent = raw_sent.strip(" -*\t")
                if len(sent) < 20 or sent.startswith("#"):
                    continue
                s_terms = {
                    w for w in _WORD_RE.findall(sent.lower()) if w not in _STOP and len(w) > 1
                }
                overlap = len(q_terms & s_terms)
                if overlap > 0:
                    scored_sentences.append((overlap, -len(sent), sent, cid))

        min_overlap = 2 if len(q_terms) >= 5 else 1
        if not scored_sentences or max(item[0] for item in scored_sentences) < min_overlap:
            answer = (
                "I do not have enough grounded information in the indexed documents "
                "to answer that question."
            )
        else:
            scored_sentences.sort(key=lambda item: (item[0], item[1]), reverse=True)
            best_overlap = scored_sentences[0][0]
            if len(q_terms) >= 5 and (best_overlap / len(q_terms)) < 0.25:
                answer = (
                    "I do not have enough grounded information in the indexed documents "
                    "to answer that question."
                )
            else:
                chosen: list[str] = []
                seen: set[str] = set()
                for _, _, sent, cid in scored_sentences:
                    key = sent.lower()
                    if key in seen:
                        continue
                    seen.add(key)
                    chosen.append(f"- {sent} [{cid}]")
                    if len(chosen) >= 4:
                        break
                answer = "Based on the indexed enterprise documents:\n" + "\n".join(chosen)

        p_tok = estimate_tokens(system_prompt + "\n" + user_prompt)
        c_tok = estimate_tokens(answer)
        return LLMResult(
            text=answer,
            provider_name=self.provider_name,
            model_name=self.model_name,
            token_usage=TokenUsage(
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                total_tokens=p_tok + c_tok,
                estimated=True,
            ),
        )


def create_llm_provider(
    settings: Settings,
    *,
    boto_client: Any | None = None,
) -> BaseLLMProvider:
    """Instantiate the configured LLM provider with zero hardcoded model IDs."""
    provider = settings.llm_provider

    if provider == "bedrock":
        if not settings.bedrock_llm_model_id:
            raise ValueError("BEDROCK_LLM_MODEL_ID must be set when LLM_PROVIDER=bedrock.")
        client = boto_client or create_bedrock_runtime_client(settings)
        return BedrockConverseLLMProvider(
            model_id=settings.bedrock_llm_model_id,
            region=settings.aws_region,
            temperature=settings.bedrock_llm_temperature,
            max_tokens=settings.bedrock_llm_max_tokens,
            boto_client=client,
        )

    if provider == "ollama":
        if not settings.ollama_llm_model:
            raise ValueError("OLLAMA_LLM_MODEL must be set when LLM_PROVIDER=ollama.")
        return OllamaLLMProvider(
            base_url=settings.ollama_base_url,
            model=settings.ollama_llm_model,
            temperature=settings.bedrock_llm_temperature,
        )

    return LocalGroundedLLMProvider()
