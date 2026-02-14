#!/usr/bin/env python3
"""List available models using Ollama's OpenAI-compatible /v1/models endpoint.

This demonstrates Step 5 of the workflow: the ListMiddleware
(middleware/openai.go:L277-288) translates Ollama's model list
into OpenAI's model listing format.

Usage:
    python scripts/list_models.py
    python scripts/list_models.py --base-url http://remote-server:11434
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
    args = parser.parse_args()

    logger.info("Listing models from %s", args.base_url)

    with OllamaOpenAIClient(base_url=args.base_url) as client:
        response = client.list_models()

        models = response.get("data", [])
        if not models:
            print("No models found. Pull a model first: ollama pull llama3.2")
            return

        print(f"\nAvailable Models ({len(models)}):")
        print("-" * 60)
        for m in models:
            print(f"  {m['id']:<40} owned_by: {m.get('owned_by', 'N/A')}")
        print("-" * 60)

    logger.info("Completed successfully!")


if __name__ == "__main__":
    main()
