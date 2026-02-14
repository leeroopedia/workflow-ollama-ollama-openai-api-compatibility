"""Translates Ollama API responses into OpenAI-compatible format.

This module implements the response translation logic from Ollama's
middleware/openai.go and openai/openai.go, converting Ollama's native
response format into OpenAI-compatible responses.

Key translations:
    - Ollama ChatResponse -> OpenAI ChatCompletion / ChatCompletionChunk
    - Ollama GenerateResponse -> OpenAI Completion / CompletionChunk
    - Ollama EmbedResponse -> OpenAI EmbeddingList
    - Ollama ListResponse -> OpenAI ListCompletion
    - Ollama done_reason -> OpenAI finish_reason
    - Ollama metrics -> OpenAI usage statistics
"""

from __future__ import annotations

import base64
import json
import logging
import struct
import time
from typing import Any

logger = logging.getLogger(__name__)


class ResponseTranslator:
    """Translates Ollama-format responses to OpenAI-format responses.

    This mirrors the ToChatCompletion, ToChunk, ToCompletion, ToEmbeddingList,
    and ToListCompletion functions found in openai/openai.go and the writer
    classes in middleware/openai.go in the Ollama source code.
    """

    @staticmethod
    def to_chat_completion(completion_id: str, response: dict) -> dict:
        """Convert Ollama ChatResponse to OpenAI ChatCompletion.

        Mirrors ToChatCompletion (openai/openai.go:L262-294).

        Args:
            completion_id: Unique completion identifier (e.g., "chatcmpl-123").
            response: Ollama-format chat response dict.

        Returns:
            OpenAI-format ChatCompletion dict.
        """
        message = response.get("message", {})
        tool_calls = _translate_tool_calls_to_openai(
            message.get("tool_calls", [])
        )
        usage = _extract_chat_usage(response)
        finish_reason = _determine_finish_reason(
            response.get("done_reason", ""), tool_calls
        )

        logprobs = None
        if response.get("logprobs"):
            logprobs = {"content": response["logprobs"]}

        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": _parse_timestamp(response.get("created_at", "")),
            "model": response.get("model", ""),
            "system_fingerprint": "fp_ollama",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": message.get("role", "assistant"),
                        "content": message.get("content", ""),
                        **(
                            {"reasoning": message["thinking"]}
                            if message.get("thinking")
                            else {}
                        ),
                        **({"tool_calls": tool_calls} if tool_calls else {}),
                    },
                    "finish_reason": finish_reason,
                    **({"logprobs": logprobs} if logprobs else {}),
                }
            ],
            "usage": usage,
        }

    @staticmethod
    def to_chat_chunk(
        completion_id: str, response: dict, tool_call_sent: bool = False
    ) -> dict:
        """Convert Ollama ChatResponse to OpenAI ChatCompletionChunk.

        Mirrors ToChunk (openai/openai.go:L295-326).

        Args:
            completion_id: Unique completion identifier.
            response: Ollama-format chat response dict.
            tool_call_sent: Whether a tool call was already sent in this stream.

        Returns:
            OpenAI-format ChatCompletionChunk dict.
        """
        message = response.get("message", {})
        tool_calls = _translate_tool_calls_to_openai(
            message.get("tool_calls", [])
        )

        finish_reason = None
        done_reason = response.get("done_reason", "")
        if done_reason:
            if tool_call_sent or tool_calls:
                finish_reason = "tool_calls"
            else:
                finish_reason = done_reason

        logprobs = None
        if response.get("logprobs"):
            logprobs = {"content": response["logprobs"]}

        return {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": response.get("model", ""),
            "system_fingerprint": "fp_ollama",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "content": message.get("content", ""),
                        **(
                            {"reasoning": message["thinking"]}
                            if message.get("thinking")
                            else {}
                        ),
                        **({"tool_calls": tool_calls} if tool_calls else {}),
                    },
                    "finish_reason": finish_reason,
                    **({"logprobs": logprobs} if logprobs else {}),
                }
            ],
        }

    @staticmethod
    def to_completion(completion_id: str, response: dict) -> dict:
        """Convert Ollama GenerateResponse to OpenAI Completion.

        Mirrors ToCompletion (openai/openai.go:L336-357).

        Args:
            completion_id: Unique completion identifier (e.g., "cmpl-123").
            response: Ollama-format generate response dict.

        Returns:
            OpenAI-format Completion dict.
        """
        finish_reason = response.get("done_reason") or None
        usage = _extract_generate_usage(response)

        return {
            "id": completion_id,
            "object": "text_completion",
            "created": _parse_timestamp(response.get("created_at", "")),
            "model": response.get("model", ""),
            "system_fingerprint": "fp_ollama",
            "choices": [
                {
                    "text": response.get("response", ""),
                    "index": 0,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": usage,
        }

    @staticmethod
    def to_completion_chunk(completion_id: str, response: dict) -> dict:
        """Convert Ollama GenerateResponse to OpenAI CompletionChunk.

        Mirrors ToCompleteChunk (openai/openai.go:L358-376).

        Args:
            completion_id: Unique completion identifier.
            response: Ollama-format generate response dict.

        Returns:
            OpenAI-format CompletionChunk dict.
        """
        finish_reason = response.get("done_reason") or None

        return {
            "id": completion_id,
            "object": "text_completion",
            "created": int(time.time()),
            "model": response.get("model", ""),
            "system_fingerprint": "fp_ollama",
            "choices": [
                {
                    "text": response.get("response", ""),
                    "index": 0,
                    "finish_reason": finish_reason,
                }
            ],
        }

    @staticmethod
    def to_embedding_list(
        model: str, response: dict, encoding_format: str = "float"
    ) -> dict:
        """Convert Ollama EmbedResponse to OpenAI EmbeddingList.

        Mirrors ToEmbeddingList (openai/openai.go:L398-430).

        Args:
            model: Model name.
            response: Ollama-format embed response dict.
            encoding_format: "float" or "base64".

        Returns:
            OpenAI-format EmbeddingList dict.
        """
        embeddings = response.get("embeddings", [])
        if not embeddings:
            return {"object": "list", "data": [], "model": model, "usage": {}}

        data = []
        for i, embedding in enumerate(embeddings):
            if encoding_format.lower() == "base64":
                encoded = _floats_to_base64(embedding)
                data.append(
                    {"object": "embedding", "embedding": encoded, "index": i}
                )
            else:
                data.append(
                    {"object": "embedding", "embedding": embedding, "index": i}
                )

        prompt_tokens = response.get("prompt_eval_count", 0)
        return {
            "object": "list",
            "data": data,
            "model": model,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "total_tokens": prompt_tokens,
            },
        }

    @staticmethod
    def to_model_list(response: dict) -> dict:
        """Convert Ollama ListResponse to OpenAI ListCompletion.

        Mirrors ToListCompletion (openai/openai.go:L379-397).

        Args:
            response: Ollama-format list response dict.

        Returns:
            OpenAI-format ListCompletion dict.
        """
        models = response.get("models", [])
        data = []
        for m in models:
            name = m.get("name", "")
            # Extract namespace (part before /) as owned_by
            owned_by = "library"
            if "/" in name:
                owned_by = name.split("/")[0]
            data.append(
                {
                    "id": name,
                    "object": "model",
                    "created": _parse_timestamp(m.get("modified_at", "")),
                    "owned_by": owned_by,
                }
            )

        return {"object": "list", "data": data}

    @staticmethod
    def format_sse_chunk(data: dict) -> str:
        """Format a response dict as a Server-Sent Events data line.

        Args:
            data: Response dict to serialize.

        Returns:
            SSE-formatted string: "data: {...}\\n\\n"
        """
        return f"data: {json.dumps(data)}\n\n"

    @staticmethod
    def format_sse_done() -> str:
        """Return the SSE stream terminator.

        Returns:
            SSE-formatted done marker: "data: [DONE]\\n\\n"
        """
        return "data: [DONE]\n\n"


def _translate_tool_calls_to_openai(tool_calls: list[dict]) -> list[dict]:
    """Translate Ollama tool calls to OpenAI format.

    Mirrors ToToolCalls (openai/openai.go:L242-259).

    Args:
        tool_calls: Ollama-format tool call dicts.

    Returns:
        OpenAI-format tool call dicts.
    """
    if not tool_calls:
        return []

    result = []
    for i, tc in enumerate(tool_calls):
        func = tc.get("function", {})
        arguments = func.get("arguments", {})
        if isinstance(arguments, dict):
            arguments = json.dumps(arguments)

        result.append(
            {
                "id": tc.get("id", f"call_{i}"),
                "index": func.get("index", i),
                "type": "function",
                "function": {
                    "name": func.get("name", ""),
                    "arguments": arguments,
                },
            }
        )
    return result


def _determine_finish_reason(
    done_reason: str, tool_calls: list[dict]
) -> str | None:
    """Map Ollama done_reason to OpenAI finish_reason.

    Args:
        done_reason: Ollama's done_reason string.
        tool_calls: Translated tool calls (if any).

    Returns:
        OpenAI finish_reason string or None.
    """
    if tool_calls:
        return "tool_calls"
    if done_reason:
        return done_reason
    return None


def _extract_chat_usage(response: dict) -> dict:
    """Extract token usage from Ollama ChatResponse.

    Mirrors ToUsage (openai/openai.go:L233-239).

    Args:
        response: Ollama chat response dict.

    Returns:
        OpenAI-format usage dict.
    """
    prompt_tokens = response.get("prompt_eval_count", 0)
    completion_tokens = response.get("eval_count", 0)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def _extract_generate_usage(response: dict) -> dict:
    """Extract token usage from Ollama GenerateResponse.

    Args:
        response: Ollama generate response dict.

    Returns:
        OpenAI-format usage dict.
    """
    prompt_tokens = response.get("prompt_eval_count", 0)
    completion_tokens = response.get("eval_count", 0)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def _parse_timestamp(timestamp_str: str) -> int:
    """Parse an ISO timestamp string to Unix epoch seconds.

    Args:
        timestamp_str: ISO 8601 timestamp or empty string.

    Returns:
        Unix timestamp as integer, or current time if parsing fails.
    """
    if not timestamp_str:
        return int(time.time())
    try:
        from datetime import datetime, timezone

        # Handle Go-style timestamps with nanoseconds
        if "." in timestamp_str:
            # Truncate nanoseconds to microseconds
            parts = timestamp_str.split(".")
            frac = parts[1].rstrip("Z")
            if len(frac) > 6:
                frac = frac[:6]
            timestamp_str = f"{parts[0]}.{frac}Z"

        dt = datetime.fromisoformat(timestamp_str.replace("Z", "+00:00"))
        return int(dt.timestamp())
    except (ValueError, IndexError):
        return int(time.time())


def _floats_to_base64(floats: list[float]) -> str:
    """Encode a list of floats to a base64 string (little-endian float32).

    Mirrors floatsToBase64 (openai/openai.go:L431-435).

    Args:
        floats: List of float values.

    Returns:
        Base64-encoded string of packed float32 values.
    """
    packed = struct.pack(f"<{len(floats)}f", *floats)
    return base64.b64encode(packed).decode("ascii")
