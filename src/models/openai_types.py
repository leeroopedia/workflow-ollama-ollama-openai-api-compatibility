"""OpenAI-compatible request and response types.

These types mirror the OpenAI API specification and are used for
translating between the OpenAI format and Ollama's internal format.
Modeled after the Go types in openai/openai.go from the Ollama source.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ErrorResponse:
    """OpenAI-compatible error response."""

    message: str
    type: str
    param: Any = None
    code: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "error": {
                "message": self.message,
                "type": self.type,
                "param": self.param,
                "code": self.code,
            }
        }


@dataclass
class ToolCallFunction:
    """Function details within a tool call."""

    name: str = ""
    arguments: str = ""


@dataclass
class ToolCall:
    """OpenAI tool call format."""

    id: str = ""
    index: int = 0
    type: str = "function"
    function: ToolCallFunction = field(default_factory=ToolCallFunction)


@dataclass
class Message:
    """OpenAI chat message format.

    Content can be a string or a list of content parts (text, image_url).
    """

    role: str = ""
    content: Any = None
    reasoning: Optional[str] = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    name: Optional[str] = None
    tool_call_id: Optional[str] = None


@dataclass
class Usage:
    """Token usage statistics."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass
class StreamOptions:
    """Options for streaming responses."""

    include_usage: bool = False


@dataclass
class ResponseFormat:
    """Response format specification."""

    type: str = ""
    json_schema: Optional[dict] = None


@dataclass
class ChatCompletionRequest:
    """OpenAI chat completion request.

    Maps to openai.ChatCompletionRequest in the Go source.
    """

    model: str = ""
    messages: list[Message] = field(default_factory=list)
    stream: bool = False
    stream_options: Optional[StreamOptions] = None
    max_tokens: Optional[int] = None
    seed: Optional[int] = None
    stop: Any = None
    temperature: Optional[float] = None
    frequency_penalty: Optional[float] = None
    presence_penalty: Optional[float] = None
    top_p: Optional[float] = None
    response_format: Optional[ResponseFormat] = None
    tools: list[dict] = field(default_factory=list)
    reasoning_effort: Optional[str] = None
    logprobs: Optional[bool] = None
    top_logprobs: int = 0


@dataclass
class ChoiceLogprobs:
    """Log probabilities for a choice."""

    content: list[dict] = field(default_factory=list)


@dataclass
class Choice:
    """A single choice in a chat completion response."""

    index: int = 0
    message: Message = field(default_factory=Message)
    finish_reason: Optional[str] = None
    logprobs: Optional[ChoiceLogprobs] = None


@dataclass
class ChunkChoice:
    """A single choice in a streaming chat completion chunk."""

    index: int = 0
    delta: Message = field(default_factory=Message)
    finish_reason: Optional[str] = None
    logprobs: Optional[ChoiceLogprobs] = None


@dataclass
class ChatCompletion:
    """OpenAI chat completion response."""

    id: str = ""
    object: str = "chat.completion"
    created: int = 0
    model: str = ""
    system_fingerprint: str = "fp_ollama"
    choices: list[Choice] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)


@dataclass
class ChatCompletionChunk:
    """OpenAI streaming chat completion chunk."""

    id: str = ""
    object: str = "chat.completion.chunk"
    created: int = 0
    model: str = ""
    system_fingerprint: str = "fp_ollama"
    choices: list[ChunkChoice] = field(default_factory=list)
    usage: Optional[Usage] = None


@dataclass
class CompletionRequest:
    """OpenAI text completion request (legacy)."""

    model: str = ""
    prompt: str = ""
    stream: bool = False
    stream_options: Optional[StreamOptions] = None
    max_tokens: Optional[int] = None
    seed: Optional[int] = None
    stop: Any = None
    temperature: Optional[float] = None
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    top_p: float = 0.0
    suffix: str = ""
    logprobs: Optional[int] = None


@dataclass
class CompleteChunkChoice:
    """A single choice in a completion response."""

    text: str = ""
    index: int = 0
    finish_reason: Optional[str] = None
    logprobs: Optional[ChoiceLogprobs] = None


@dataclass
class Completion:
    """OpenAI text completion response."""

    id: str = ""
    object: str = "text_completion"
    created: int = 0
    model: str = ""
    system_fingerprint: str = "fp_ollama"
    choices: list[CompleteChunkChoice] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)


@dataclass
class CompletionChunk:
    """OpenAI streaming text completion chunk."""

    id: str = ""
    object: str = "text_completion"
    created: int = 0
    model: str = ""
    system_fingerprint: str = "fp_ollama"
    choices: list[CompleteChunkChoice] = field(default_factory=list)
    usage: Optional[Usage] = None


@dataclass
class EmbedRequest:
    """OpenAI embedding request."""

    input: Any = None
    model: str = ""
    dimensions: Optional[int] = None
    encoding_format: str = "float"


@dataclass
class Embedding:
    """A single embedding result."""

    object: str = "embedding"
    embedding: Any = None
    index: int = 0


@dataclass
class EmbeddingUsage:
    """Usage statistics for embedding requests."""

    prompt_tokens: int = 0
    total_tokens: int = 0


@dataclass
class EmbeddingList:
    """OpenAI embedding list response."""

    object: str = "list"
    data: list[Embedding] = field(default_factory=list)
    model: str = ""
    usage: EmbeddingUsage = field(default_factory=EmbeddingUsage)


@dataclass
class ModelInfo:
    """OpenAI model info."""

    id: str = ""
    object: str = "model"
    created: int = 0
    owned_by: str = ""


@dataclass
class ListCompletion:
    """OpenAI model list response."""

    object: str = "list"
    data: list[ModelInfo] = field(default_factory=list)
