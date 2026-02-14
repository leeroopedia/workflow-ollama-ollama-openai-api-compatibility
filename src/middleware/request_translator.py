"""Translates OpenAI API requests into Ollama native requests.

This module implements the request translation logic from Ollama's
middleware/openai.go and openai/openai.go, converting OpenAI-format
requests (ChatCompletionRequest, CompletionRequest, EmbedRequest)
into Ollama's native request format.

Key translations:
    - OpenAI message roles/content -> Ollama messages
    - OpenAI tool definitions -> Ollama tools
    - OpenAI parameters (temperature, top_p, max_tokens) -> Ollama options
    - OpenAI response_format -> Ollama format field
    - OpenAI image_url content parts -> Ollama base64 images
"""

from __future__ import annotations

import base64
import json
import logging
from typing import Any

from src.models.ollama_types import (
    OllamaChatRequest,
    OllamaEmbedRequest,
    OllamaGenerateRequest,
    OllamaMessage,
)

logger = logging.getLogger(__name__)


class RequestTranslator:
    """Translates OpenAI-format requests to Ollama-format requests.

    This mirrors the FromChatRequest, FromCompleteRequest, and embedding
    translation logic found in openai/openai.go and middleware/openai.go
    in the Ollama source code.
    """

    @staticmethod
    def chat_completion_to_ollama(request: dict) -> OllamaChatRequest:
        """Convert an OpenAI ChatCompletionRequest to OllamaChatRequest.

        Mirrors openai.FromChatRequest (openai/openai.go:L448-616).

        Args:
            request: OpenAI-format chat completion request dict.

        Returns:
            Translated OllamaChatRequest.

        Raises:
            ValueError: If message format is invalid.
        """
        messages = _translate_messages(request.get("messages", []))
        options = _build_chat_options(request)
        fmt = _translate_response_format(request.get("response_format"))
        think = _translate_reasoning(request)

        stream = request.get("stream", False)

        return OllamaChatRequest(
            model=request.get("model", ""),
            messages=messages,
            format=fmt,
            options=options,
            stream=stream,
            tools=request.get("tools", []),
            think=think,
        )

    @staticmethod
    def completion_to_ollama(request: dict) -> OllamaGenerateRequest:
        """Convert an OpenAI CompletionRequest to OllamaGenerateRequest.

        Mirrors openai.FromCompleteRequest (openai/openai.go:L680-763).

        Args:
            request: OpenAI-format completion request dict.

        Returns:
            Translated OllamaGenerateRequest.
        """
        options = _build_completion_options(request)

        return OllamaGenerateRequest(
            model=request.get("model", ""),
            prompt=request.get("prompt", ""),
            options=options,
            stream=request.get("stream", False),
            suffix=request.get("suffix", ""),
        )

    @staticmethod
    def embedding_to_ollama(request: dict) -> OllamaEmbedRequest:
        """Convert an OpenAI EmbedRequest to OllamaEmbedRequest.

        Mirrors EmbeddingsMiddleware (middleware/openai.go:L345-395).

        Args:
            request: OpenAI-format embedding request dict.

        Returns:
            Translated OllamaEmbedRequest.
        """
        input_data = request.get("input", "")
        if input_data == "":
            input_data = [""]

        return OllamaEmbedRequest(
            model=request.get("model", ""),
            input=input_data,
            dimensions=request.get("dimensions"),
        )


def _translate_messages(messages: list[dict]) -> list[OllamaMessage]:
    """Translate OpenAI messages to Ollama messages.

    Handles string content, multi-part content (text + image_url),
    tool calls, and tool results.

    Args:
        messages: List of OpenAI-format message dicts.

    Returns:
        List of OllamaMessage instances.

    Raises:
        ValueError: If message content format is invalid.
    """
    ollama_messages: list[OllamaMessage] = []

    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content")
        tool_calls = msg.get("tool_calls", [])
        tool_call_id = msg.get("tool_call_id", "")
        reasoning = msg.get("reasoning", "")

        # Determine tool name for tool-role messages
        tool_name = ""
        if role == "tool":
            tool_name = msg.get("name", "")
            if not tool_name and tool_call_id:
                tool_name = _find_tool_name_by_id(messages, tool_call_id)

        if isinstance(content, str):
            ollama_tool_calls = _translate_tool_calls(tool_calls)
            ollama_messages.append(
                OllamaMessage(
                    role=role,
                    content=content,
                    tool_calls=ollama_tool_calls,
                    tool_name=tool_name,
                    tool_call_id=tool_call_id,
                    thinking=reasoning,
                )
            )
        elif isinstance(content, list):
            # Multi-part content (text + images)
            for part in content:
                if not isinstance(part, dict):
                    raise ValueError("Invalid message content part format")

                part_type = part.get("type", "")
                if part_type == "text":
                    text = part.get("text", "")
                    ollama_messages.append(
                        OllamaMessage(role=role, content=text)
                    )
                elif part_type == "image_url":
                    image_url = part.get("image_url", "")
                    if isinstance(image_url, dict):
                        url = image_url.get("url", "")
                    else:
                        url = str(image_url)
                    image_data = _decode_image_url(url)
                    ollama_messages.append(
                        OllamaMessage(role=role, images=[image_data])
                    )
                else:
                    raise ValueError(f"Unknown content part type: {part_type}")

            # Attach tool calls to the last message if present
            if ollama_messages and tool_calls:
                ollama_tool_calls = _translate_tool_calls(tool_calls)
                ollama_messages[-1].tool_calls = ollama_tool_calls
                ollama_messages[-1].tool_name = tool_name
                ollama_messages[-1].tool_call_id = tool_call_id
                ollama_messages[-1].thinking = reasoning
        elif content is None and tool_calls:
            # Content is optional when tool calls are present
            ollama_tool_calls = _translate_tool_calls(tool_calls)
            ollama_messages.append(
                OllamaMessage(
                    role=role,
                    tool_calls=ollama_tool_calls,
                    tool_call_id=tool_call_id,
                    thinking=reasoning,
                )
            )
        elif content is None:
            ollama_messages.append(OllamaMessage(role=role))
        else:
            raise ValueError(f"Invalid message content type: {type(content).__name__}")

    return ollama_messages


def _translate_tool_calls(tool_calls: list[dict]) -> list[dict]:
    """Translate OpenAI tool calls to Ollama format.

    Mirrors FromCompletionToolCall (openai/openai.go:L665-677).

    Args:
        tool_calls: OpenAI-format tool call dicts.

    Returns:
        Ollama-format tool call dicts.
    """
    result = []
    for tc in tool_calls:
        func = tc.get("function", {})
        arguments = func.get("arguments", "{}")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = {}
        result.append(
            {
                "id": tc.get("id", ""),
                "function": {
                    "name": func.get("name", ""),
                    "arguments": arguments,
                },
            }
        )
    return result


def _find_tool_name_by_id(messages: list[dict], tool_call_id: str) -> str:
    """Find the tool function name by tool_call_id.

    Iterates backwards through messages (last-one-wins for duplicates),
    matching the Go implementation in nameFromToolCallID.

    Args:
        messages: List of message dicts to search.
        tool_call_id: The tool call ID to look up.

    Returns:
        The function name, or empty string if not found.
    """
    for msg in reversed(messages):
        for tc in msg.get("tool_calls", []):
            if tc.get("id") == tool_call_id:
                return tc.get("function", {}).get("name", "")
    return ""


def _decode_image_url(url: str) -> str:
    """Decode an image URL to base64 string.

    Mirrors decodeImageURL (openai/openai.go:L632-662).
    Supports data URIs with image MIME types. HTTP URLs are not supported.

    Args:
        url: Data URI string (e.g., "data:image/png;base64,...").

    Returns:
        Base64-encoded image data string.

    Raises:
        ValueError: If URL format is invalid or uses HTTP.
    """
    if url.startswith(("http://", "https://")):
        raise ValueError(
            "Image URLs are not currently supported, "
            "please use base64 encoded data instead"
        )

    valid_types = ["jpeg", "jpg", "png", "webp"]

    # Support blank MIME type
    if url.startswith("data:;base64,"):
        return url[len("data:;base64,") :]

    for t in valid_types:
        prefix = f"data:image/{t};base64,"
        if url.startswith(prefix):
            return url[len(prefix) :]

    raise ValueError("Invalid image input")


def _build_chat_options(request: dict) -> dict[str, Any]:
    """Build Ollama options dict from OpenAI chat parameters.

    Mirrors the option-building logic in FromChatRequest
    (openai/openai.go:L526-567).

    Args:
        request: OpenAI-format request dict.

    Returns:
        Ollama options dict.
    """
    options: dict[str, Any] = {}

    # Stop sequences
    stop = request.get("stop")
    if isinstance(stop, str):
        options["stop"] = [stop]
    elif isinstance(stop, list):
        options["stop"] = [s for s in stop if isinstance(s, str)]

    # Max tokens -> num_predict
    if request.get("max_tokens") is not None:
        options["num_predict"] = request["max_tokens"]

    # Temperature (default 1.0)
    if request.get("temperature") is not None:
        options["temperature"] = request["temperature"]
    else:
        options["temperature"] = 1.0

    # Seed
    if request.get("seed") is not None:
        options["seed"] = request["seed"]

    # Frequency penalty
    if request.get("frequency_penalty") is not None:
        options["frequency_penalty"] = request["frequency_penalty"]

    # Presence penalty
    if request.get("presence_penalty") is not None:
        options["presence_penalty"] = request["presence_penalty"]

    # Top-p (default 1.0)
    if request.get("top_p") is not None:
        options["top_p"] = request["top_p"]
    else:
        options["top_p"] = 1.0

    return options


def _build_completion_options(request: dict) -> dict[str, Any]:
    """Build Ollama options dict from OpenAI completion parameters.

    Mirrors the option-building logic in FromCompleteRequest
    (openai/openai.go:L680-739).

    Args:
        request: OpenAI-format completion request dict.

    Returns:
        Ollama options dict.
    """
    options: dict[str, Any] = {}

    # Stop sequences
    stop = request.get("stop")
    if isinstance(stop, str):
        options["stop"] = [stop]
    elif isinstance(stop, list):
        options["stop"] = [s for s in stop if isinstance(s, str)]

    # Max tokens -> num_predict
    if request.get("max_tokens") is not None:
        options["num_predict"] = request["max_tokens"]

    # Temperature (default 1.0)
    if request.get("temperature") is not None:
        options["temperature"] = request["temperature"]
    else:
        options["temperature"] = 1.0

    # Seed
    if request.get("seed") is not None:
        options["seed"] = request["seed"]

    # Frequency/presence penalty
    options["frequency_penalty"] = request.get("frequency_penalty", 0.0)
    options["presence_penalty"] = request.get("presence_penalty", 0.0)

    # Top-p (default 1.0)
    top_p = request.get("top_p", 0.0)
    options["top_p"] = top_p if top_p != 0.0 else 1.0

    return options


def _translate_response_format(response_format: dict | None) -> Any:
    """Translate OpenAI response_format to Ollama format field.

    Mirrors the response format handling in FromChatRequest
    (openai/openai.go:L569-580).

    Args:
        response_format: OpenAI response_format dict or None.

    Returns:
        Ollama format value (None, "json", or a JSON schema dict).
    """
    if response_format is None:
        return None

    fmt_type = response_format.get("type", "").lower().strip()

    if fmt_type == "json_object":
        return "json"
    elif fmt_type == "json_schema":
        schema = response_format.get("json_schema", {})
        if isinstance(schema, dict):
            return schema.get("schema", schema)
    return None


def _translate_reasoning(request: dict) -> Any:
    """Translate OpenAI reasoning/thinking parameters.

    Mirrors the reasoning handling in FromChatRequest
    (openai/openai.go:L582-601).

    Args:
        request: OpenAI-format request dict.

    Returns:
        Ollama think value (None, False, or effort string).
    """
    effort = ""
    reasoning = request.get("reasoning")
    if isinstance(reasoning, dict):
        effort = reasoning.get("effort", "")
    elif request.get("reasoning_effort"):
        effort = request["reasoning_effort"]

    if not effort:
        return None

    valid_efforts = ["high", "medium", "low", "none"]
    if effort not in valid_efforts:
        raise ValueError(
            f"Invalid reasoning value: '{effort}' "
            f'(must be "high", "medium", "low", or "none")'
        )

    if effort == "none":
        return False
    return effort
