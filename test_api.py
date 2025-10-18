#!/usr/bin/env python3
"""
Simple test script to verify the Responses API is working correctly.
"""

import asyncio
import os
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

async def test_responses_api():
    """Test the Responses API with a simple query."""

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Error: OPENAI_API_KEY not found in environment")
        return

    print("Testing OpenAI Responses API...")
    print("=" * 80)

    client = AsyncOpenAI(api_key=api_key)

    try:
        print("\nSending request...")
        stream = await client.responses.create(
            model="o4-mini-deep-research-2025-06-26",
            input="What is photosynthesis? Give a brief 2-sentence answer.",
            tools=[{"type": "web_search_preview"}],
            stream=True
        )

        print("✓ Request sent successfully, streaming response...\n")
        print("=" * 80)
        print()

        event_count = 0
        text_chunks = []

        async for event in stream:
            event_count += 1

            if hasattr(event, 'type'):
                print(f"Event #{event_count}: {event.type}")

                # Print text deltas
                if event.type == 'response.output_text.delta':
                    if hasattr(event, 'delta'):
                        text = event.delta
                        if text:
                            text_chunks.append(text)
                            print(f"  Text: {text[:100] if len(text) > 100 else text}")

                # Print web search actions
                elif event.type.startswith('response.web_search_call'):
                    print(f"  Web search event")

        print("\n" + "=" * 80)
        print(f"\n✓ Test complete! Received {event_count} events")

        if text_chunks:
            print(f"\nFull response text:")
            print("".join(text_chunks))
        else:
            print("\nNo text content received - this might indicate an issue")

    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(test_responses_api())
