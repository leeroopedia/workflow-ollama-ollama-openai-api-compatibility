"""Tests for the response translator middleware.

Verifies that Ollama-format responses are correctly translated to
OpenAI format, matching the behavior of ToChatCompletion, ToChunk,
ToCompletion, and ToEmbeddingList in the Go source.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.middleware.response_translator import ResponseTranslator


class TestChatCompletionResponse:
    """Test Ollama ChatResponse -> OpenAI ChatCompletion."""

    def test_basic_response(self) -> None:
        response = {
            "model": "llama3.2",
            "created_at": "2024-01-01T00:00:00Z",
            "message": {"role": "assistant", "content": "Hello there!"},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 10,
            "eval_count": 5,
        }
        result = ResponseTranslator.to_chat_completion("chatcmpl-1", response)

        assert result["id"] == "chatcmpl-1"
        assert result["object"] == "chat.completion"
        assert result["model"] == "llama3.2"
        assert result["system_fingerprint"] == "fp_ollama"
        assert len(result["choices"]) == 1
        assert result["choices"][0]["message"]["content"] == "Hello there!"
        assert result["choices"][0]["message"]["role"] == "assistant"
        assert result["choices"][0]["finish_reason"] == "stop"
        assert result["usage"]["prompt_tokens"] == 10
        assert result["usage"]["completion_tokens"] == 5
        assert result["usage"]["total_tokens"] == 15

    def test_tool_call_response(self) -> None:
        response = {
            "model": "llama3.2",
            "created_at": "2024-01-01T00:00:00Z",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "function": {
                            "name": "get_weather",
                            "arguments": {"city": "SF"},
                        },
                    }
                ],
            },
            "done": True,
            "done_reason": "stop",
        }
        result = ResponseTranslator.to_chat_completion("chatcmpl-2", response)

        assert result["choices"][0]["finish_reason"] == "tool_calls"
        tool_calls = result["choices"][0]["message"]["tool_calls"]
        assert len(tool_calls) == 1
        assert tool_calls[0]["function"]["name"] == "get_weather"
        assert tool_calls[0]["type"] == "function"

    def test_thinking_response(self) -> None:
        """Thinking/reasoning content should be included."""
        response = {
            "model": "llama3.2",
            "created_at": "2024-01-01T00:00:00Z",
            "message": {
                "role": "assistant",
                "content": "The answer is 42.",
                "thinking": "Let me think about this...",
            },
            "done": True,
            "done_reason": "stop",
        }
        result = ResponseTranslator.to_chat_completion("chatcmpl-3", response)
        assert result["choices"][0]["message"]["reasoning"] == "Let me think about this..."


class TestChatChunkResponse:
    """Test Ollama ChatResponse -> OpenAI ChatCompletionChunk."""

    def test_basic_chunk(self) -> None:
        response = {
            "model": "llama3.2",
            "message": {"role": "assistant", "content": "Hi"},
            "done": False,
        }
        result = ResponseTranslator.to_chat_chunk("chatcmpl-1", response)

        assert result["object"] == "chat.completion.chunk"
        assert result["choices"][0]["delta"]["content"] == "Hi"
        assert result["choices"][0]["finish_reason"] is None

    def test_done_chunk(self) -> None:
        response = {
            "model": "llama3.2",
            "message": {"role": "assistant", "content": ""},
            "done": True,
            "done_reason": "stop",
        }
        result = ResponseTranslator.to_chat_chunk("chatcmpl-1", response)
        assert result["choices"][0]["finish_reason"] == "stop"

    def test_tool_call_sent_flag(self) -> None:
        """When tool_call_sent is True, finish_reason should be 'tool_calls'."""
        response = {
            "model": "llama3.2",
            "message": {"role": "assistant", "content": ""},
            "done": True,
            "done_reason": "stop",
        }
        result = ResponseTranslator.to_chat_chunk(
            "chatcmpl-1", response, tool_call_sent=True
        )
        assert result["choices"][0]["finish_reason"] == "tool_calls"


class TestCompletionResponse:
    """Test Ollama GenerateResponse -> OpenAI Completion."""

    def test_basic_completion(self) -> None:
        response = {
            "model": "llama3.2",
            "created_at": "2024-01-01T00:00:00Z",
            "response": " there was a",
            "done": False,
        }
        result = ResponseTranslator.to_completion("cmpl-1", response)

        assert result["id"] == "cmpl-1"
        assert result["object"] == "text_completion"
        assert result["choices"][0]["text"] == " there was a"

    def test_done_completion(self) -> None:
        response = {
            "model": "llama3.2",
            "created_at": "2024-01-01T00:00:00Z",
            "response": ".",
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 5,
            "eval_count": 20,
        }
        result = ResponseTranslator.to_completion("cmpl-1", response)
        assert result["choices"][0]["finish_reason"] == "stop"
        assert result["usage"]["total_tokens"] == 25


class TestEmbeddingResponse:
    """Test Ollama EmbedResponse -> OpenAI EmbeddingList."""

    def test_float_embeddings(self) -> None:
        response = {
            "embeddings": [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
            "prompt_eval_count": 10,
        }
        result = ResponseTranslator.to_embedding_list(
            "nomic-embed-text", response, "float"
        )

        assert result["object"] == "list"
        assert len(result["data"]) == 2
        assert result["data"][0]["embedding"] == [0.1, 0.2, 0.3]
        assert result["data"][1]["index"] == 1
        assert result["usage"]["prompt_tokens"] == 10

    def test_base64_embeddings(self) -> None:
        response = {
            "embeddings": [[1.0, 2.0]],
            "prompt_eval_count": 5,
        }
        result = ResponseTranslator.to_embedding_list(
            "nomic-embed-text", response, "base64"
        )

        # Should be a base64 string, not a list
        assert isinstance(result["data"][0]["embedding"], str)

    def test_empty_embeddings(self) -> None:
        response = {"embeddings": []}
        result = ResponseTranslator.to_embedding_list("model", response, "float")
        assert result["data"] == []


class TestModelListResponse:
    """Test Ollama ListResponse -> OpenAI ListCompletion."""

    def test_model_list(self) -> None:
        response = {
            "models": [
                {"name": "llama3.2:latest", "modified_at": "2024-01-01T00:00:00Z"},
                {"name": "mistral:latest", "modified_at": "2024-01-02T00:00:00Z"},
            ]
        }
        result = ResponseTranslator.to_model_list(response)

        assert result["object"] == "list"
        assert len(result["data"]) == 2
        assert result["data"][0]["id"] == "llama3.2:latest"
        assert result["data"][0]["object"] == "model"


class TestSSEFormatting:
    """Test SSE stream formatting."""

    def test_format_chunk(self) -> None:
        data = {"id": "test", "choices": []}
        result = ResponseTranslator.format_sse_chunk(data)
        assert result.startswith("data: ")
        assert result.endswith("\n\n")
        parsed = json.loads(result[6:].strip())
        assert parsed["id"] == "test"

    def test_format_done(self) -> None:
        result = ResponseTranslator.format_sse_done()
        assert result == "data: [DONE]\n\n"
