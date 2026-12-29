"""Tests for the Groq language model provider."""

from unittest.mock import Mock, patch

import pytest

from llm.providers.errors import ProviderConfigurationError
from llm.providers.groq_provider import GroqProvider


def test_provider_initializes_with_custom_model_and_timeout() -> None:
    with (
        patch(
            "llm.providers.groq_provider.os.getenv",
            return_value="test-api-key",
        ),
        patch(
            "llm.providers.groq_provider.Groq",
        ) as mock_client_class,
    ):
        provider = GroqProvider(
            model="custom-model",
            timeout=30.0,
        )

    assert provider.model == "custom-model"
    assert provider.timeout == 30.0
    mock_client_class.assert_called_once_with(
        api_key="test-api-key",
        timeout=30.0,
    )


def test_generate_returns_groq_response() -> None:
    with (
        patch(
            "llm.providers.groq_provider.os.getenv",
            return_value="test-api-key",
        ),
        patch(
            "llm.providers.groq_provider.Groq",
        ) as mock_client_class,
    ):
        mock_client = mock_client_class.return_value
        mock_response = Mock()
        mock_response.choices = [Mock(message=Mock(content="Hello from Groq."))]

        mock_client.chat.completions.create.return_value = mock_response

        provider = GroqProvider(model="test-model")
        result = provider.generate("Say hello.")

    assert result == "Hello from Groq."
    mock_client.chat.completions.create.assert_called_once_with(
        model="test-model",
        messages=[
            {
                "role": "user",
                "content": "Say hello.",
            }
        ],
    )


def test_generate_returns_empty_string_when_choices_are_empty() -> None:
    with (
        patch(
            "llm.providers.groq_provider.os.getenv",
            return_value="test-api-key",
        ),
        patch(
            "llm.providers.groq_provider.Groq",
        ) as mock_client_class,
    ):
        mock_client = mock_client_class.return_value
        mock_response = Mock()
        mock_response.choices = []
        mock_client.chat.completions.create.return_value = mock_response

        provider = GroqProvider(model="test-model")
        result = provider.generate("Say hello.")

    assert result == ""


def test_generate_returns_empty_string_when_content_is_none() -> None:
    with (
        patch(
            "llm.providers.groq_provider.os.getenv",
            return_value="test-api-key",
        ),
        patch(
            "llm.providers.groq_provider.Groq",
        ) as mock_client_class,
    ):
        mock_client = mock_client_class.return_value
        mock_response = Mock()
        mock_response.choices = [Mock(message=Mock(content=None))]
        mock_client.chat.completions.create.return_value = mock_response

        provider = GroqProvider(model="test-model")
        result = provider.generate("Say hello.")

    assert result == ""


def test_provider_requires_api_key() -> None:
    with (
        patch(
            "llm.providers.groq_provider.os.getenv",
            return_value=None,
        ),
        patch(
            "llm.providers.groq_provider.Groq",
        ) as mock_client_class,
    ):
        with pytest.raises(
            ProviderConfigurationError,
            match="GROQ_API_KEY environment variable is not configured",
        ):
            GroqProvider(model="test-model")

    mock_client_class.assert_not_called()
