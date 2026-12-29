"""Factory for configuring language model providers."""

import os
from collections.abc import Callable

from dotenv import load_dotenv

from llm.providers.base_provider import BaseProvider
from llm.providers.fallback_provider import FallbackProvider

load_dotenv()

ProviderFactory = Callable[[], BaseProvider]

_AUTOMATIC_PROVIDERS = ("ollama", "gemini", "groq")

_MANUAL_PROVIDERS = {
    "ollama",
    "gemini",
    "groq",
}


def _create_ollama_provider() -> BaseProvider:
    """Create the local Ollama provider on demand."""
    from llm.providers.ollama_provider import OllamaProvider

    return OllamaProvider(
        model=os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
    )


def _create_gemini_provider() -> BaseProvider:
    """Create the Gemini provider on demand."""
    from llm.providers.gemini_provider import GeminiProvider

    return GeminiProvider(
        model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
    )


def _create_groq_provider() -> BaseProvider:
    """Create the Groq provider on demand."""
    from llm.providers.groq_provider import GroqProvider

    return GroqProvider(
        model=os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b"),
    )


def _create_openai_provider() -> BaseProvider:
    """Create the OpenAI provider on demand."""
    from llm.providers.openai_provider import OpenAIProvider

    return OpenAIProvider(
        model=os.getenv("OPENAI_MODEL", "gpt-5.6-terra"),
    )


def _get_provider_factories() -> dict[str, ProviderFactory]:
    """Return the registered provider factories."""
    return {
        "ollama": _create_ollama_provider,
        "gemini": _create_gemini_provider,
        "groq": _create_groq_provider,
        "openai": _create_openai_provider,
    }


def _build_fallback_provider(
    provider_names: tuple[str, ...] | list[str],
) -> FallbackProvider:
    """Build a fallback chain using the requested provider order."""
    factories = _get_provider_factories()

    return FallbackProvider(
        [(name.title(), factories[name]) for name in provider_names]
    )


def _normalize_provider_names(configured: str) -> list[str]:
    """Normalize and validate a comma-separated provider configuration."""
    provider_names = [
        name.strip().lower() for name in configured.split(",") if name.strip()
    ]

    if not provider_names:
        raise ValueError("CHATBOT_PROVIDERS must contain at least one provider.")

    if len(provider_names) != len(set(provider_names)):
        raise ValueError("CHATBOT_PROVIDERS cannot contain duplicate providers.")

    factories = _get_provider_factories()
    unsupported = [name for name in provider_names if name not in factories]

    if unsupported:
        raise ValueError(
            f"Unsupported provider(s): {', '.join(unsupported)}. "
            f"Supported providers: {', '.join(factories)}."
        )

    return provider_names


def get_provider(provider_choice: str | None = None) -> BaseProvider:
    """Return a provider or fallback chain according to the selected mode.

    Args:
        provider_choice: Explicit selection: automatic, ollama, gemini, or groq.
            When omitted, the legacy CHATBOT_PROVIDERS configuration is used.

    Returns:
        A provider instance or a fallback provider.

    Raises:
        ValueError: If the requested provider or configuration is invalid.
    """
    if provider_choice is not None:
        selection = provider_choice.strip().lower()

        if selection == "automatic":
            return _build_fallback_provider(_AUTOMATIC_PROVIDERS)

        if selection in _MANUAL_PROVIDERS:
            return _get_provider_factories()[selection]()

        if selection == "openai":
            raise ValueError("OpenAI is currently disabled.")

        raise ValueError(
            "Unsupported provider choice. "
            "Available choices: automatic, ollama, gemini, groq."
        )

    configured = os.getenv("CHATBOT_PROVIDERS", "ollama")
    provider_names = _normalize_provider_names(configured)

    return _build_fallback_provider(provider_names)
