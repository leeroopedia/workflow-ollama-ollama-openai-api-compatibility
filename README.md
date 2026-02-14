# Ollama OpenAI API Compatibility

> Use Ollama as a drop-in replacement for the OpenAI API — run local LLMs with existing OpenAI client code and zero changes.

## Overview

### What is this?

This project demonstrates how Ollama provides OpenAI API compatibility, allowing applications built for the OpenAI API to work with locally-running models. It includes a Python client library, request/response translation middleware, and examples showing integration with popular frameworks.

### Why use this?

If you have code that uses the OpenAI API (directly or through frameworks like LangChain), switching to local inference normally requires rewriting your integration layer. Ollama solves this by providing `/v1/` endpoints that accept OpenAI-format requests and return OpenAI-format responses. This project shows how that translation works and provides ready-to-use Python code for it.

### When to use this?

Use this when you want to:
- Run an existing OpenAI-powered application against a local Ollama server
- Understand how Ollama's OpenAI compatibility middleware translates requests/responses
- Integrate Ollama with frameworks that have built-in OpenAI support (LangChain, LlamaIndex, Vercel AI SDK)

**Example use cases:**
- Switching a chatbot from OpenAI GPT-4 to a local Llama model without changing the client code
- Running OpenAI-compatible embeddings locally for RAG pipelines
- Using function/tool calling with local models through the OpenAI tool calling API
- Developing against the OpenAI API format while using free local inference

---

## Quick Start

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) installed and running
- A model pulled locally (e.g., `ollama pull llama3.2`)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-ollama-ollama-openai-api-compatibility.git
cd workflow-ollama-ollama-openai-api-compatibility
pip install -r requirements.txt
```

### Basic Usage

```bash
# Start Ollama (if not already running)
ollama serve

# Run a chat completion
python scripts/chat_completion.py --model llama3.2 --message "What is Python?"

# Stream a response
python scripts/chat_completion.py --model llama3.2 --message "Explain recursion" --stream

# List available models (OpenAI format)
python scripts/list_models.py

# Generate embeddings
python scripts/embeddings.py --model nomic-embed-text --text "Hello world"
```

### Using the Official OpenAI SDK

The simplest integration — point the OpenAI client at Ollama:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",  # Ollama doesn't require a real key
)

response = client.chat.completions.create(
    model="llama3.2",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)
```

---

## Project Structure

```
workflow-ollama-ollama-openai-api-compatibility/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml               # Default client configuration
├── src/
│   ├── __init__.py
│   ├── client/
│   │   ├── __init__.py
│   │   └── openai_compat_client.py # OpenAI-compatible client for Ollama
│   ├── middleware/
│   │   ├── __init__.py
│   │   ├── request_translator.py   # OpenAI -> Ollama request translation
│   │   └── response_translator.py  # Ollama -> OpenAI response translation
│   └── models/
│       ├── __init__.py
│       ├── openai_types.py         # OpenAI API data types
│       └── ollama_types.py         # Ollama API data types
├── scripts/
│   ├── chat_completion.py          # Chat completion entry point
│   ├── list_models.py              # Model listing entry point
│   ├── embeddings.py               # Embedding generation entry point
│   └── openai_sdk_example.py       # Using the official OpenAI SDK
├── examples/
│   ├── tool_calling.py             # Function/tool calling example
│   ├── json_mode.py                # Structured JSON output example
│   └── langchain_integration.py    # LangChain framework integration
└── tests/
    ├── __init__.py
    ├── test_request_translator.py   # Request translation tests
    └── test_response_translator.py  # Response translation tests
```

**Why this structure?** This is an API integration/compatibility layer, so the code is organized around the translation pattern: `models/` define the data types on both sides, `middleware/` handles the translation logic, and `client/` provides the user-facing interface. Scripts and examples demonstrate different usage patterns.

---

## Configuration

Settings are defined in `config/default.yaml`:

| Parameter | Description | Default |
|-----------|-------------|---------|
| `server.base_url` | Ollama server address | `http://localhost:11434` |
| `server.timeout` | Request timeout (seconds) | `120` |
| `model.chat_model` | Default chat model | `llama3.2` |
| `model.embedding_model` | Default embedding model | `nomic-embed-text` |
| `generation.temperature` | Sampling temperature | `0.7` |
| `generation.max_tokens` | Max tokens to generate | `2048` |

All parameters can also be set via CLI flags on the scripts.

---

## How It Works

Ollama's OpenAI compatibility follows a 5-step middleware translation pattern:

### Step 1: Server Configuration

Ollama automatically registers OpenAI-compatible routes alongside its native API:

| OpenAI Endpoint | Ollama Handler | Middleware |
|----------------|----------------|------------|
| `POST /v1/chat/completions` | `ChatHandler` | `ChatMiddleware` |
| `POST /v1/completions` | `GenerateHandler` | `CompletionsMiddleware` |
| `POST /v1/embeddings` | `EmbedHandler` | `EmbeddingsMiddleware` |
| `GET /v1/models` | `ListHandler` | `ListMiddleware` |
| `GET /v1/models/{id}` | `ShowHandler` | `RetrieveMiddleware` |

No additional configuration is needed — these endpoints are available on every Ollama server.

### Step 2: Request Translation

The middleware intercepts OpenAI-format requests and translates them:

```
OpenAI ChatCompletionRequest          Ollama ChatRequest
├── model: "llama3.2"           ->    ├── model: "llama3.2"
├── messages: [...]             ->    ├── messages: [...]  (reformatted)
├── temperature: 0.7            ->    ├── options.temperature: 0.7
├── max_tokens: 100             ->    ├── options.num_predict: 100
├── response_format.type:       ->    ├── format: "json"
│   "json_object"
└── tools: [...]                ->    └── tools: [...]
```

### Step 3: Internal Inference

The translated request is processed by Ollama's standard inference pipeline (model loading, prompt construction, token generation).

### Step 4: Response Translation

The Ollama response is translated back to OpenAI format:

```
Ollama ChatResponse                   OpenAI ChatCompletion
├── message.content             ->    ├── choices[0].message.content
├── done_reason: "stop"         ->    ├── choices[0].finish_reason: "stop"
├── prompt_eval_count: 10       ->    ├── usage.prompt_tokens: 10
└── eval_count: 50              ->    └── usage.completion_tokens: 50
```

For streaming, each chunk is formatted as an SSE event: `data: {...}\n\n`, terminated by `data: [DONE]\n\n`.

### Step 5: Embeddings and Model Listing

Non-inference endpoints follow the same pattern — translate request format, call the native handler, translate the response back.

---

## Detailed Usage

### Chat Completion

```bash
# Basic chat
python scripts/chat_completion.py --model llama3.2 --message "Hello!"

# With system prompt
python scripts/chat_completion.py --model llama3.2 \
    --system "You are a pirate." \
    --message "Tell me about the sea."

# JSON mode
python scripts/chat_completion.py --model llama3.2 \
    --message "List 3 colors as JSON" --json-mode

# Streaming with temperature control
python scripts/chat_completion.py --model llama3.2 \
    --message "Write a haiku" --stream --temperature 0.9
```

### Using the Python Client Directly

```python
from src.client import OllamaOpenAIClient

client = OllamaOpenAIClient(base_url="http://localhost:11434")

# Non-streaming
response = client.chat_completion(
    model="llama3.2",
    messages=[{"role": "user", "content": "Hello!"}],
    temperature=0.7,
)
print(response["choices"][0]["message"]["content"])

# Streaming
for chunk in client.chat_completion(
    model="llama3.2",
    messages=[{"role": "user", "content": "Count to 5"}],
    stream=True,
):
    print(chunk["choices"][0]["delta"].get("content", ""), end="")
```

### Tool/Function Calling

```bash
python examples/tool_calling.py
```

### Structured JSON Output

```bash
python examples/json_mode.py
```

### LangChain Integration

```bash
pip install langchain-openai
python examples/langchain_integration.py
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project uses standard Python conventions with type hints on all function signatures.

---

## Supported OpenAI Features

| Feature | Status | Notes |
|---------|--------|-------|
| Chat completions | Supported | Including multi-turn conversations |
| Text completions (legacy) | Supported | `/v1/completions` endpoint |
| Streaming (SSE) | Supported | `stream: true` parameter |
| Tool/function calling | Supported | Full tool call lifecycle |
| JSON mode | Supported | `response_format: {type: "json_object"}` |
| JSON schema | Supported | `response_format: {type: "json_schema", ...}` |
| Embeddings | Supported | Float and base64 encoding formats |
| Model listing | Supported | `/v1/models` endpoint |
| Vision (image input) | Supported | Base64 data URIs only |
| Reasoning/thinking | Supported | Via `reasoning_effort` parameter |
| Logprobs | Supported | `logprobs: true` parameter |

---

## References

- [Ollama](https://github.com/ollama/ollama) — The source implementation of the OpenAI compatibility layer
- [Ollama OpenAI Compatibility Blog](https://ollama.com/blog/openai-compatibility) — Official documentation
- [OpenAI API Reference](https://platform.openai.com/docs/api-reference) — The API format being emulated

---

## License

MIT
