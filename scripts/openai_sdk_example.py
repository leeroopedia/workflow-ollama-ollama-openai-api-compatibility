#!/usr/bin/env python3
"""Demonstrate using the official OpenAI Python SDK with Ollama.

This is the most common use case: pointing an existing OpenAI client
at a local Ollama server by changing just the base_url. Ollama's
middleware handles all the translation transparently.

Prerequisites:
    pip install openai
    ollama pull llama3.2

Usage:
    python scripts/openai_sdk_example.py
    python scripts/openai_sdk_example.py --model mistral
"""

import argparse
import logging
import sys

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
        default="http://localhost:11434/v1",
        help="Ollama OpenAI-compatible base URL (default: http://localhost:11434/v1)",
    )
    parser.add_argument(
        "--model",
        default="llama3.2",
        help="Model name (default: llama3.2)",
    )
    args = parser.parse_args()

    try:
        from openai import OpenAI
    except ImportError:
        print("The openai package is required for this example.")
        print("Install it with: pip install openai")
        sys.exit(1)

    # Point the OpenAI client at the local Ollama server.
    # This is all you need to change - Ollama's middleware handles the rest.
    client = OpenAI(
        base_url=args.base_url,
        api_key="ollama",  # Ollama doesn't require a real API key
    )

    logger.info("Using OpenAI SDK with Ollama at %s", args.base_url)

    # --- Chat Completion (non-streaming) ---
    print("\n=== Chat Completion ===")
    response = client.chat.completions.create(
        model=args.model,
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is a large language model? Answer in 2 sentences."},
        ],
        temperature=0.7,
    )
    print(response.choices[0].message.content)
    print(f"(tokens: {response.usage.total_tokens})")

    # --- Chat Completion (streaming) ---
    print("\n=== Streaming Chat Completion ===")
    stream = client.chat.completions.create(
        model=args.model,
        messages=[
            {"role": "user", "content": "Count from 1 to 5 with brief descriptions."},
        ],
        stream=True,
    )
    for chunk in stream:
        if chunk.choices[0].delta.content:
            print(chunk.choices[0].delta.content, end="", flush=True)
    print()

    # --- Model Listing ---
    print("\n=== Available Models ===")
    models = client.models.list()
    for m in models.data:
        print(f"  - {m.id}")

    logger.info("Completed successfully!")


if __name__ == "__main__":
    main()
