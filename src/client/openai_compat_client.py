"""OpenAI-compatible client that targets an Ollama server.

This client demonstrates how to use Ollama's OpenAI compatibility layer.
It communicates with Ollama's /v1/* endpoints using the same request format
as the OpenAI API, allowing drop-in replacement of OpenAI client libraries.

The Ollama server automatically provides these endpoints:
    - POST /v1/chat/completions  (ChatMiddleware -> ChatHandler)
    - POST /v1/completions       (CompletionsMiddleware -> GenerateHandler)
    - POST /v1/embeddings        (EmbeddingsMiddleware -> EmbedHandler)
    - GET  /v1/models            (ListMiddleware -> ListHandler)
    - GET  /v1/models/{model}    (RetrieveMiddleware -> ShowHandler)

See: server/routes.go:L1560-1660 for route registration.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Generator, Optional

import requests

logger = logging.getLogger(__name__)


class OllamaOpenAIClient:
    """Client for Ollama's OpenAI-compatible API endpoints.

    This client sends requests in OpenAI format to Ollama's /v1/ endpoints.
    The Ollama server's middleware (middleware/openai.go) handles translating
    these requests to/from Ollama's native format transparently.

    Args:
        base_url: Ollama server URL (default: http://localhost:11434).
        api_key: Optional API key (Ollama doesn't require one, but some
                 frameworks expect this parameter).
        timeout: Request timeout in seconds.

    Example:
        >>> client = OllamaOpenAIClient(base_url="http://localhost:11434")
        >>> response = client.chat_completion(
        ...     model="llama3.2",
        ...     messages=[{"role": "user", "content": "Hello!"}],
        ... )
        >>> print(response["choices"][0]["message"]["content"])
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        api_key: str = "ollama",
        timeout: int = 120,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update(
            {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            }
        )

    def chat_completion(
        self,
        model: str,
        messages: list[dict[str, Any]],
        stream: bool = False,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop: Optional[str | list[str]] = None,
        tools: Optional[list[dict]] = None,
        response_format: Optional[dict] = None,
        seed: Optional[int] = None,
        frequency_penalty: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        **kwargs: Any,
    ) -> dict | Generator[dict, None, None]:
        """Create a chat completion via Ollama's OpenAI-compatible endpoint.

        Sends a request to POST /v1/chat/completions, which is handled by
        ChatMiddleware (middleware/openai.go:L396-447) that translates the
        OpenAI request to Ollama's native ChatRequest format.

        Args:
            model: Model name (e.g., "llama3.2", "mistral").
            messages: List of message dicts with "role" and "content".
            stream: Whether to stream the response.
            temperature: Sampling temperature (0.0 to 2.0).
            top_p: Nucleus sampling parameter.
            max_tokens: Maximum tokens to generate.
            stop: Stop sequence(s).
            tools: Tool/function definitions for function calling.
            response_format: Response format constraint (e.g., JSON mode).
            seed: Random seed for reproducibility.
            frequency_penalty: Frequency penalty (-2.0 to 2.0).
            presence_penalty: Presence penalty (-2.0 to 2.0).
            **kwargs: Additional OpenAI-compatible parameters.

        Returns:
            ChatCompletion dict (non-streaming) or generator of
            ChatCompletionChunk dicts (streaming).
        """
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": stream,
        }

        if temperature is not None:
            payload["temperature"] = temperature
        if top_p is not None:
            payload["top_p"] = top_p
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if stop is not None:
            payload["stop"] = stop
        if tools is not None:
            payload["tools"] = tools
        if response_format is not None:
            payload["response_format"] = response_format
        if seed is not None:
            payload["seed"] = seed
        if frequency_penalty is not None:
            payload["frequency_penalty"] = frequency_penalty
        if presence_penalty is not None:
            payload["presence_penalty"] = presence_penalty
        payload.update(kwargs)

        url = f"{self.base_url}/v1/chat/completions"
        logger.info("POST %s model=%s stream=%s", url, model, stream)

        if stream:
            return self._stream_response(url, payload)
        else:
            resp = self._session.post(url, json=payload, timeout=self.timeout)
            resp.raise_for_status()
            return resp.json()

    def completion(
        self,
        model: str,
        prompt: str,
        stream: bool = False,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop: Optional[str | list[str]] = None,
        suffix: str = "",
        **kwargs: Any,
    ) -> dict | Generator[dict, None, None]:
        """Create a text completion via Ollama's OpenAI-compatible endpoint.

        Sends a request to POST /v1/completions, which is handled by
        CompletionsMiddleware (middleware/openai.go:L310-344).

        Args:
            model: Model name.
            prompt: The prompt to complete.
            stream: Whether to stream the response.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.
            stop: Stop sequence(s).
            suffix: Text to append after the completion.
            **kwargs: Additional parameters.

        Returns:
            Completion dict or generator of CompletionChunk dicts.
        """
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": stream,
        }

        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if stop is not None:
            payload["stop"] = stop
        if suffix:
            payload["suffix"] = suffix
        payload.update(kwargs)

        url = f"{self.base_url}/v1/completions"
        logger.info("POST %s model=%s", url, model)

        if stream:
            return self._stream_response(url, payload)
        else:
            resp = self._session.post(url, json=payload, timeout=self.timeout)
            resp.raise_for_status()
            return resp.json()

    def embeddings(
        self,
        model: str,
        input: str | list[str],
        encoding_format: str = "float",
        dimensions: Optional[int] = None,
    ) -> dict:
        """Create embeddings via Ollama's OpenAI-compatible endpoint.

        Sends a request to POST /v1/embeddings, which is handled by
        EmbeddingsMiddleware (middleware/openai.go:L345-395).

        Args:
            model: Model name (e.g., "nomic-embed-text").
            input: Text or list of texts to embed.
            encoding_format: "float" or "base64".
            dimensions: Optional embedding dimensions.

        Returns:
            EmbeddingList dict with embedding vectors.
        """
        payload: dict[str, Any] = {
            "model": model,
            "input": input,
        }

        if encoding_format != "float":
            payload["encoding_format"] = encoding_format
        if dimensions is not None:
            payload["dimensions"] = dimensions

        url = f"{self.base_url}/v1/embeddings"
        logger.info("POST %s model=%s", url, model)

        resp = self._session.post(url, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def list_models(self) -> dict:
        """List available models via Ollama's OpenAI-compatible endpoint.

        Sends a request to GET /v1/models, which is handled by
        ListMiddleware (middleware/openai.go:L277-288).

        Returns:
            ListCompletion dict with available models.
        """
        url = f"{self.base_url}/v1/models"
        logger.info("GET %s", url)

        resp = self._session.get(url, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def retrieve_model(self, model: str) -> dict:
        """Retrieve model info via Ollama's OpenAI-compatible endpoint.

        Sends a request to GET /v1/models/{model}, which is handled by
        RetrieveMiddleware (middleware/openai.go:L289-308).

        Args:
            model: Model name to retrieve info for.

        Returns:
            Model info dict.
        """
        url = f"{self.base_url}/v1/models/{model}"
        logger.info("GET %s", url)

        resp = self._session.get(url, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def _stream_response(
        self, url: str, payload: dict
    ) -> Generator[dict, None, None]:
        """Stream SSE responses from the server.

        Ollama streams responses as Server-Sent Events with "data: " prefix
        lines, terminated by "data: [DONE]".

        Args:
            url: Endpoint URL.
            payload: Request payload.

        Yields:
            Parsed response chunk dicts.
        """
        resp = self._session.post(
            url, json=payload, stream=True, timeout=self.timeout
        )
        resp.raise_for_status()

        for line in resp.iter_lines(decode_unicode=True):
            if not line:
                continue
            if line.startswith("data: "):
                data = line[6:]
                if data.strip() == "[DONE]":
                    return
                try:
                    yield json.loads(data)
                except json.JSONDecodeError:
                    logger.warning("Failed to parse SSE chunk: %s", data)

    def close(self) -> None:
        """Close the underlying HTTP session."""
        self._session.close()

    def __enter__(self) -> OllamaOpenAIClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
