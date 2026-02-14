#!/usr/bin/env python3
"""Run a chat completion using Ollama's OpenAI-compatible API.

This script demonstrates the core workflow of Ollama's OpenAI API
compatibility layer:

    1. Client sends an OpenAI-format request to /v1/chat/completions
    2. Ollama's ChatMiddleware translates it to native ChatRequest
    3. Ollama runs inference via its standard pipeline
    4. Response is translated back to OpenAI ChatCompletion format

Usage:
    python scripts/chat_completion.py --model llama3.2 --message "What is Python?"
    python scripts/chat_completion.py --model llama3.2 --message "Hello!" --stream
    python scripts/chat_completion.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client import OllamaOpenAIClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:11434",
        help="Ollama server URL (default: http://localhost:11434)",
    )
    parser.add_argument(
        "--model",
        default="llama3.2",
        help="Model name (default: llama3.2)",
    )
    parser.add_argument(
        "--message",
        default="Explain what an API compatibility layer is in 2-3 sentences.",
        help="User message to send",
    )
    parser.add_argument(
        "--system",
        default=None,
        help="Optional system prompt",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Enable streaming response",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature (0.0-2.0)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Maximum tokens to generate",
    )
    parser.add_argument(
        "--json-mode",
        action="store_true",
        help="Request JSON output format",
    )
    args = parser.parse_args()

    messages = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": args.message})

    response_format = None
    if args.json_mode:
        response_format = {"type": "json_object"}

    logger.info("Connecting to Ollama at %s", args.base_url)
    logger.info("Model: %s | Stream: %s", args.model, args.stream)

    with OllamaOpenAIClient(base_url=args.base_url) as client:
        response = client.chat_completion(
            model=args.model,
            messages=messages,
            stream=args.stream,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            response_format=response_format,
        )

        if args.stream:
            print("\n--- Streaming Response ---")
            full_content = ""
            for chunk in response:
                choices = chunk.get("choices", [])
                if choices:
                    delta = choices[0].get("delta", {})
                    content = delta.get("content", "")
                    if content:
                        print(content, end="", flush=True)
                        full_content += content
            print("\n--- End ---")
        else:
            print("\n--- Response ---")
            content = response["choices"][0]["message"]["content"]
            print(content)

            usage = response.get("usage", {})
            if usage:
                print(f"\n--- Usage ---")
                print(f"Prompt tokens:     {usage.get('prompt_tokens', 0)}")
                print(f"Completion tokens: {usage.get('completion_tokens', 0)}")
                print(f"Total tokens:      {usage.get('total_tokens', 0)}")

    logger.info("Completed successfully!")


if __name__ == "__main__":
    main()
