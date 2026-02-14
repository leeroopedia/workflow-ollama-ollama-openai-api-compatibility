#!/usr/bin/env python3
"""Example: Tool/function calling through Ollama's OpenAI compatibility layer.

Demonstrates how OpenAI-style tool definitions and tool call responses
are translated by Ollama's middleware. The ChatMiddleware converts
OpenAI tool definitions to Ollama's tool format, and the response
translator converts tool call results back to OpenAI format.

Prerequisites:
    ollama pull llama3.2

Usage:
    python examples/tool_calling.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client import OllamaOpenAIClient


def get_weather(location: str, unit: str = "celsius") -> dict:
    """Simulated weather lookup function."""
    # In a real application, this would call a weather API
    return {
        "location": location,
        "temperature": 22 if unit == "celsius" else 72,
        "unit": unit,
        "condition": "partly cloudy",
    }


def main() -> None:
    # Define tools in OpenAI format
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a location",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "City name, e.g., 'San Francisco'",
                        },
                        "unit": {
                            "type": "string",
                            "enum": ["celsius", "fahrenheit"],
                            "description": "Temperature unit",
                        },
                    },
                    "required": ["location"],
                },
            },
        }
    ]

    client = OllamaOpenAIClient()

    print("=== Step 1: Send message with tool definitions ===")
    messages = [
        {"role": "user", "content": "What's the weather in San Francisco?"},
    ]

    response = client.chat_completion(
        model="llama3.2",
        messages=messages,
        tools=tools,
    )

    assistant_message = response["choices"][0]["message"]
    print(f"Assistant response: {json.dumps(assistant_message, indent=2)}")

    # Check if the model wants to call a tool
    if assistant_message.get("tool_calls"):
        print("\n=== Step 2: Execute tool calls ===")
        messages.append(assistant_message)

        for tool_call in assistant_message["tool_calls"]:
            func_name = tool_call["function"]["name"]
            func_args = json.loads(tool_call["function"]["arguments"])
            print(f"Calling {func_name}({func_args})")

            if func_name == "get_weather":
                result = get_weather(**func_args)
            else:
                result = {"error": f"Unknown function: {func_name}"}

            # Send tool result back in OpenAI format
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "name": func_name,
                    "content": json.dumps(result),
                }
            )

        print("\n=== Step 3: Get final response ===")
        final_response = client.chat_completion(
            model="llama3.2",
            messages=messages,
            tools=tools,
        )
        print(final_response["choices"][0]["message"]["content"])
    else:
        print("Model responded directly without calling tools.")

    client.close()


if __name__ == "__main__":
    main()
