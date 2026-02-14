"""OpenAI-compatible client for Ollama.

Provides a client that speaks the OpenAI API protocol
against an Ollama server backend.
"""

from src.client.openai_compat_client import OllamaOpenAIClient

__all__ = ["OllamaOpenAIClient"]
