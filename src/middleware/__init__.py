"""Request/response translation middleware.

Converts between OpenAI API format and Ollama's native API format,
mirroring the middleware pattern in middleware/openai.go.
"""

from src.middleware.request_translator import RequestTranslator
from src.middleware.response_translator import ResponseTranslator

__all__ = ["RequestTranslator", "ResponseTranslator"]
