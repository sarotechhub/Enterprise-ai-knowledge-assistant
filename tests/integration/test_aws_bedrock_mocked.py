"""Mocked AWS Bedrock tests verifying Titan v2 Embeddings and ChatBedrockConverse wiring."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage

from enterprise_ai_knowledge_assistant.config import Settings
from enterprise_ai_knowledge_assistant.providers.embeddings import create_embedding_backend
from enterprise_ai_knowledge_assistant.providers.llm import create_llm_provider


@pytest.mark.aws_mocked
def test_bedrock_titan_embeddings_uses_configured_model_id_and_kwargs() -> None:
    settings = Settings(
        _env_file=None,
        embedding_provider="bedrock",
        aws_region="us-east-1",
        bedrock_embedding_model_id="amazon.titan-embed-text-v2:0",
        bedrock_embedding_dimensions=512,
        bedrock_embedding_normalize=True,
    )
    mock_boto = MagicMock()
    mock_embed_instance = MagicMock()
    mock_embed_instance.embed_query.return_value = [0.1] * 512

    with patch("langchain_aws.BedrockEmbeddings", return_value=mock_embed_instance) as mock_cls:
        backend = create_embedding_backend(settings, boto_client=mock_boto)

    mock_cls.assert_called_once_with(
        model_id="amazon.titan-embed-text-v2:0",
        client=mock_boto,
        model_kwargs={"dimensions": 512, "normalize": True},
    )
    assert backend.provider_name == "bedrock"
    assert backend.model_name == "amazon.titan-embed-text-v2:0"
    assert len(backend.embeddings.embed_query("hello")) == 512


@pytest.mark.aws_mocked
def test_bedrock_converse_llm_extracts_answer_and_real_token_usage() -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="bedrock",
        aws_region="us-east-1",
        bedrock_llm_model_id="us.amazon.nova-lite-v1:0",
        bedrock_llm_temperature=0.1,
        bedrock_llm_max_tokens=512,
    )
    mock_boto = MagicMock()
    fake_ai_message = AIMessage(
        content="Encryption at rest uses AES-256 [1].",
        usage_metadata={"input_tokens": 140, "output_tokens": 18, "total_tokens": 158},
    )
    mock_chat = MagicMock()
    mock_chat.invoke.return_value = fake_ai_message

    with patch("langchain_aws.ChatBedrockConverse", return_value=mock_chat) as mock_cls:
        provider = create_llm_provider(settings, boto_client=mock_boto)
        result = provider.generate(
            system_prompt="You are a grounded assistant.",
            user_prompt="<question>How is data encrypted?</question>",
            history=[
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello!"},
            ],
        )

    mock_cls.assert_called_once_with(
        model="us.amazon.nova-lite-v1:0",
        region_name="us-east-1",
        client=mock_boto,
        temperature=0.1,
        max_tokens=512,
    )
    # System + 2 history turns + current human prompt
    invoked_messages = mock_chat.invoke.call_args.args[0]
    assert len(invoked_messages) == 4
    assert result.text == "Encryption at rest uses AES-256 [1]."
    assert result.token_usage.prompt_tokens == 140
    assert result.token_usage.completion_tokens == 18
    assert result.token_usage.total_tokens == 158
    assert result.token_usage.estimated is False
