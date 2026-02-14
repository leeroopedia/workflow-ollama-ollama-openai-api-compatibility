#!/usr/bin/env python3
"""Example: Using LangChain's ChatOpenAI with Ollama.

Demonstrates the primary use case for Ollama's OpenAI compatibility:
frameworks like LangChain that have built-in OpenAI support can connect
to Ollama by simply changing the base_url, with zero code changes to
the framework integration.

Prerequisites:
    pip install langchain-openai
    ollama pull llama3.2

Usage:
    python examples/langchain_integration.py
"""

import sys


def main() -> None:
    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        print("This example requires langchain-openai:")
        print("  pip install langchain-openai")
        sys.exit(1)

    # Point LangChain's ChatOpenAI at the local Ollama server.
    # Ollama's /v1/chat/completions endpoint handles the translation.
    llm = ChatOpenAI(
        base_url="http://localhost:11434/v1",
        api_key="ollama",
        model="llama3.2",
        temperature=0.7,
    )

    print("=== LangChain + Ollama via OpenAI Compatibility ===\n")

    # Simple invocation
    response = llm.invoke("What is the capital of France? Answer in one sentence.")
    print(f"Response: {response.content}")

    # Streaming
    print("\n=== Streaming ===")
    for chunk in llm.stream("Count from 1 to 3."):
        print(chunk.content, end="", flush=True)
    print()


if __name__ == "__main__":
    main()
