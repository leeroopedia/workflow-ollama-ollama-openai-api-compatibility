#!/usr/bin/env python3
"""Example: Structured JSON output through Ollama's OpenAI compatibility layer.

Demonstrates how OpenAI's response_format parameter is translated by
Ollama's middleware. The "json_object" type maps to Ollama's format: "json",
and "json_schema" passes the schema directly to Ollama.

Prerequisites:
    ollama pull llama3.2

Usage:
    python examples/json_mode.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client import OllamaOpenAIClient


def main() -> None:
    client = OllamaOpenAIClient()

    # --- JSON Object Mode ---
    print("=== JSON Object Mode ===")
    print("(response_format.type='json_object' -> Ollama format='json')\n")

    response = client.chat_completion(
        model="llama3.2",
        messages=[
            {
                "role": "system",
                "content": "You are a helpful assistant that responds in JSON.",
            },
            {
                "role": "user",
                "content": "List 3 programming languages with their year of creation. "
                "Return a JSON object with a 'languages' array.",
            },
        ],
        response_format={"type": "json_object"},
    )

    content = response["choices"][0]["message"]["content"]
    print("Raw response:")
    print(content)
    try:
        parsed = json.loads(content)
        print("\nParsed JSON:")
        print(json.dumps(parsed, indent=2))
    except json.JSONDecodeError:
        print("(Response was not valid JSON)")

    # --- JSON Schema Mode ---
    print("\n\n=== JSON Schema Mode ===")
    print("(response_format.type='json_schema' -> Ollama format=<schema>)\n")

    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
            "hobbies": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
        "required": ["name", "age", "hobbies"],
    }

    response = client.chat_completion(
        model="llama3.2",
        messages=[
            {
                "role": "user",
                "content": "Generate a fictional person profile.",
            },
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {"schema": schema},
        },
    )

    content = response["choices"][0]["message"]["content"]
    print("Raw response:")
    print(content)
    try:
        parsed = json.loads(content)
        print("\nParsed JSON:")
        print(json.dumps(parsed, indent=2))
    except json.JSONDecodeError:
        print("(Response was not valid JSON)")

    client.close()


if __name__ == "__main__":
    main()
