#!/usr/bin/env python3
"""Generate embeddings using Ollama's OpenAI-compatible /v1/embeddings endpoint.

This demonstrates the embedding portion of Step 5: EmbeddingsMiddleware
(middleware/openai.go:L345-395) translates the OpenAI embedding request
to Ollama's /api/embed endpoint and returns vectors in OpenAI format.

Usage:
    python scripts/embeddings.py --model nomic-embed-text --text "Hello world"
    python scripts/embeddings.py --model nomic-embed-text --text "Hello" --format base64
"""

import argparse
import logging
import sys
from pathlib import Path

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
        default="nomic-embed-text",
        help="Embedding model name (default: nomic-embed-text)",
    )
    parser.add_argument(
        "--text",
        default="The quick brown fox jumps over the lazy dog.",
        help="Text to embed",
    )
    parser.add_argument(
        "--format",
        choices=["float", "base64"],
        default="float",
        help="Encoding format for embeddings (default: float)",
    )
    args = parser.parse_args()

    logger.info("Generating embeddings from %s", args.base_url)

    with OllamaOpenAIClient(base_url=args.base_url) as client:
        response = client.embeddings(
            model=args.model,
            input=args.text,
            encoding_format=args.format,
        )

        data = response.get("data", [])
        if data:
            embedding = data[0].get("embedding")
            if isinstance(embedding, list):
                print(f"\nEmbedding dimensions: {len(embedding)}")
                print(f"First 5 values: {embedding[:5]}")
            else:
                print(f"\nBase64-encoded embedding: {str(embedding)[:80]}...")

            usage = response.get("usage", {})
            if usage:
                print(f"Prompt tokens: {usage.get('prompt_tokens', 0)}")
        else:
            print("No embeddings returned.")

    logger.info("Completed successfully!")


if __name__ == "__main__":
    main()
