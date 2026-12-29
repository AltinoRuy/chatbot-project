"""Groq language model provider."""

import os

from groq import Groq

from llm.providers.base_provider import BaseProvider
from llm.providers.errors import ProviderConfigurationError


class GroqProvider(BaseProvider):
    """Provider for generating responses through the Groq API."""

    def __init__(
        self,
        model: str,
        timeout: float = 120.0,
    ) -> None:
        """Initialize the Groq provider.

        Args:
            model: Groq model identifier.
            timeout: Request timeout in seconds.

        Raises:
            ProviderConfigurationError: If the Groq API key is not configured.
        """
        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ProviderConfigurationError(
                "GROQ_API_KEY environment variable is not configured."
            )

        self.model = model
        self.timeout = timeout
        self.client = Groq(
            api_key=api_key,
            timeout=timeout,
        )

    def generate(self, prompt: str) -> str:
        """Generate a response through the Groq API.

        Args:
            prompt: Input prompt sent to the Groq provider.

        Returns:
            Generated text response, or an empty string if no text is returned.
        """
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
        )

        if not response.choices:
            return ""

        return response.choices[0].message.content or ""
