"""Ollama internal API request and response types.

These types represent Ollama's native API format. The middleware layer
translates between these types and the OpenAI-compatible types.
Modeled after the Go types in api/types.go from the Ollama source.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class OllamaMessage:
    """Ollama chat message format."""

    role: str = ""
    content: str = ""
    images: list[str] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    tool_name: str = ""
    tool_call_id: str = ""
    thinking: str = ""


@dataclass
class OllamaChatRequest:
    """Ollama native chat request (POST /api/chat)."""

    model: str = ""
    messages: list[OllamaMessage] = field(default_factory=list)
    format: Any = None
    options: dict = field(default_factory=dict)
    stream: Optional[bool] = None
    tools: list[dict] = field(default_factory=list)
    think: Any = None

    def to_dict(self) -> dict:
        d: dict[str, Any] = {"model": self.model}
        if self.messages:
            d["messages"] = [
                {k: v for k, v in msg.__dict__.items() if v} for msg in self.messages
            ]
        if self.format is not None:
            d["format"] = self.format
        if self.options:
            d["options"] = self.options
        if self.stream is not None:
            d["stream"] = self.stream
        if self.tools:
            d["tools"] = self.tools
        if self.think is not None:
            d["think"] = self.think
        return d


@dataclass
class OllamaMetrics:
    """Inference timing metrics from Ollama."""

    prompt_eval_count: int = 0
    eval_count: int = 0
    total_duration: int = 0
    load_duration: int = 0
    prompt_eval_duration: int = 0
    eval_duration: int = 0


@dataclass
class OllamaChatResponse:
    """Ollama native chat response."""

    model: str = ""
    created_at: str = ""
    message: OllamaMessage = field(default_factory=OllamaMessage)
    done: bool = False
    done_reason: str = ""
    metrics: OllamaMetrics = field(default_factory=OllamaMetrics)


@dataclass
class OllamaGenerateRequest:
    """Ollama native generate request (POST /api/generate)."""

    model: str = ""
    prompt: str = ""
    options: dict = field(default_factory=dict)
    stream: Optional[bool] = None
    suffix: str = ""

    def to_dict(self) -> dict:
        d: dict[str, Any] = {"model": self.model, "prompt": self.prompt}
        if self.options:
            d["options"] = self.options
        if self.stream is not None:
            d["stream"] = self.stream
        if self.suffix:
            d["suffix"] = self.suffix
        return d


@dataclass
class OllamaGenerateResponse:
    """Ollama native generate response."""

    model: str = ""
    created_at: str = ""
    response: str = ""
    done: bool = False
    done_reason: str = ""
    metrics: OllamaMetrics = field(default_factory=OllamaMetrics)


@dataclass
class OllamaEmbedRequest:
    """Ollama native embedding request (POST /api/embed)."""

    model: str = ""
    input: Any = None
    dimensions: Optional[int] = None

    def to_dict(self) -> dict:
        d: dict[str, Any] = {"model": self.model, "input": self.input}
        if self.dimensions is not None:
            d["dimensions"] = self.dimensions
        return d


@dataclass
class OllamaEmbedResponse:
    """Ollama native embedding response."""

    model: str = ""
    embeddings: list[list[float]] = field(default_factory=list)
    prompt_eval_count: int = 0


@dataclass
class OllamaModelInfo:
    """Ollama model metadata."""

    name: str = ""
    modified_at: str = ""
    size: int = 0
    digest: str = ""


@dataclass
class OllamaListResponse:
    """Ollama model list response (GET /api/tags)."""

    models: list[OllamaModelInfo] = field(default_factory=list)
