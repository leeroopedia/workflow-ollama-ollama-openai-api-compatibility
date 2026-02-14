"""Tests for the request translator middleware.

Verifies that OpenAI-format requests are correctly translated to
Ollama's native format, matching the behavior of FromChatRequest
and FromCompleteRequest in the Go source.
"""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.middleware.request_translator import RequestTranslator


class TestChatCompletionTranslation:
    """Test OpenAI ChatCompletionRequest -> OllamaChatRequest."""

    def test_basic_message(self) -> None:
        request = {
            "model": "llama3.2",
            "messages": [{"role": "user", "content": "Hello"}],
        }
        result = RequestTranslator.chat_completion_to_ollama(request)

        assert result.model == "llama3.2"
        assert len(result.messages) == 1
        assert result.messages[0].role == "user"
        assert result.messages[0].content == "Hello"

    def test_system_and_user_messages(self) -> None:
        request = {
            "model": "llama3.2",
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Hi"},
            ],
        }
        result = RequestTranslator.chat_completion_to_ollama(request)

        assert len(result.messages) == 2
        assert result.messages[0].role == "system"
        assert result.messages[1].role == "user"

    def test_temperature_default(self) -> None:
        """Temperature defaults to 1.0 when not specified (OpenAI behavior)."""
        request = {
            "model": "llama3.2",
            "messages": [{"role": "user", "content": "Hi"}],
        }
        result = RequestTranslator.chat_completion_to_ollama(request)
        assert result.options["temperature"] == 1.0

    def test_temperature_explicit(self) -> None:
        request = {
            "model": "llama3.2",
            "messages": [{"role": "user", "content": "Hi"}],
            "temperature": 0.5,
        }
        result = RequestTranslator.chat_completion_to_ollama(request)
        assert result.options["temperature"] == 0.5

    def test_top_p_default(self) -> None:
        """Top-p defaults to 1.0 when not specified."""
        request = {
            "model": "llama3.2",
            "messages": [{"role": "user", "content": "Hi"}],
        }
        result = RequestTranslator.chat_completion_to_ollama(request)
        assert result.options["top_p"] == 1.0

    def test_max_tokens_to_num_predict(self) -> None:
        """max_tokens should be translated to num_predict."""
        request = {
            "model": "llama3.2",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 100,
        }
        result = RequestTranslator.chat_completion_to_ollama(request)
        assert result.options["num_predict"] == 100

    def test_stop_string(self) -> None:
        """A single stop string should be wrapped in a list."""
        request = {
            "model": "llama3.2",
            "messages": [{"role": "user", "content": "Hi"}],
            "stop": "\n",
        }
        result = RequestTranslator.chat_completion_to_ollama(request)
        assert result.options["stop"] == ["\n"]

    def test_stop_list(self) -> None:
        request = {
            "model": "llama3.2",
            "messages": [{"role": "user", "content": "Hi"}],
            "stop": ["\n", "END"],
        }
        result = RequestTranslator.chat_completion_to_ollama(request)
        assert result.options["stop"] == ["\n", "END"]

    def test_stream_flag(self) -> None:
        request = {
            "model": "llama3.2",
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": True,
        }
        result = RequestTranslator.chat_completion_to_ollama(request)
        assert result.stream is True

    def test_response_format_json_object(self) -> None:
        """json_object type should map to Ollama's 'json' format."""
        request = {
            "model": "llama3.2",
            "messages": [{"role": "user", "content": "Hi"}],
            "response_format": {"type": "json_object"},
        }
        result = RequestTranslator.chat_completion_to_ollama(request)
        assert result.format == "json"

    def test_response_format_json_schema(self) -> None:
        schema = {"type": "object", "properties": {"name": {"type": "string"}}}
        request = {
            "model": "llama3.2",
            "messages": [{"role": "user", "content": "Hi"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"schema": schema},
            },
        }
        result = RequestTranslator.chat_completion_to_ollama(request)
        assert result.format == schema

    def test_tools_passed_through(self) -> None:
        tools = [{"type": "function", "function": {"name": "test"}}]
        request = {
            "model": "llama3.2",
            "messages": [{"role": "user", "content": "Hi"}],
            "tools": tools,
        }
        result = RequestTranslator.chat_completion_to_ollama(request)
        assert result.tools == tools

    def test_multipart_content_text(self) -> None:
        """Multi-part content with text type."""
        request = {
            "model": "llama3.2",
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "Describe this"}],
                }
            ],
        }
        result = RequestTranslator.chat_completion_to_ollama(request)
        assert result.messages[0].content == "Describe this"

    def test_image_url_base64(self) -> None:
        """Base64 image URL should be extracted."""
        b64_data = "data:image/png;base64,iVBORw0KGgo="
        request = {
            "model": "llava",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is this?"},
                        {"type": "image_url", "image_url": {"url": b64_data}},
                    ],
                }
            ],
        }
        result = RequestTranslator.chat_completion_to_ollama(request)
        assert len(result.messages) == 2
        assert result.messages[1].images == ["iVBORw0KGgo="]

    def test_image_http_url_rejected(self) -> None:
        """HTTP image URLs should be rejected."""
        request = {
            "model": "llava",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": "https://example.com/image.png"},
                        }
                    ],
                }
            ],
        }
        with pytest.raises(ValueError, match="Image URLs are not currently supported"):
            RequestTranslator.chat_completion_to_ollama(request)

    def test_tool_role_message(self) -> None:
        """Tool role messages should set tool_name."""
        request = {
            "model": "llama3.2",
            "messages": [
                {"role": "user", "content": "Hi"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city": "SF"}'},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "content": '{"temp": 72}',
                },
            ],
        }
        result = RequestTranslator.chat_completion_to_ollama(request)
        # The tool message should have the function name resolved
        assert result.messages[2].tool_name == "get_weather"
        assert result.messages[2].tool_call_id == "call_1"


class TestCompletionTranslation:
    """Test OpenAI CompletionRequest -> OllamaGenerateRequest."""

    def test_basic_completion(self) -> None:
        request = {
            "model": "llama3.2",
            "prompt": "Once upon a time",
        }
        result = RequestTranslator.completion_to_ollama(request)

        assert result.model == "llama3.2"
        assert result.prompt == "Once upon a time"

    def test_suffix(self) -> None:
        request = {
            "model": "llama3.2",
            "prompt": "def hello():",
            "suffix": "\n    return 'world'",
        }
        result = RequestTranslator.completion_to_ollama(request)
        assert result.suffix == "\n    return 'world'"


class TestEmbeddingTranslation:
    """Test OpenAI EmbedRequest -> OllamaEmbedRequest."""

    def test_basic_embedding(self) -> None:
        request = {
            "model": "nomic-embed-text",
            "input": "Hello world",
        }
        result = RequestTranslator.embedding_to_ollama(request)

        assert result.model == "nomic-embed-text"
        assert result.input == "Hello world"

    def test_empty_input_default(self) -> None:
        """Empty string input should default to ['']."""
        request = {
            "model": "nomic-embed-text",
            "input": "",
        }
        result = RequestTranslator.embedding_to_ollama(request)
        assert result.input == [""]
