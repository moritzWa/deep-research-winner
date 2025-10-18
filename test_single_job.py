#!/usr/bin/env python3
"""
Test a single deep research job to see what we get.
"""

import asyncio
import os
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

async def test_single_job():
    """Test a single deep research job with full logging."""

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Error: OPENAI_API_KEY not found")
        return

    print("Starting single deep research job test...")
    print("=" * 80)

    client = AsyncOpenAI(api_key=api_key)

    query = "Why did humans evolve to die?"

    print(f"\nQuery: {query}")
    print("\nSending request to API...")
    print("=" * 80)

    try:
        stream = await client.responses.create(
            model="o4-mini-deep-research-2025-06-26",
            input=query,
            tools=[{"type": "web_search_preview"}],
            stream=True
        )

        print("\n✓ Stream created successfully!\n")

        event_count = 0
        text_chunks = []
        search_count = 0

        async for event in stream:
            event_count += 1

            if hasattr(event, 'type'):
                # Log every event type we see
                if event_count <= 20 or event_count % 50 == 0:
                    print(f"Event #{event_count}: {event.type}")

                # Web search events
                if event.type == 'response.web_search_call.searching':
                    search_count += 1
                    if hasattr(event, 'query'):
                        print(f"\n🔍 Search #{search_count}: {event.query}\n")

                # Text deltas
                elif event.type == 'response.output_text.delta':
                    if hasattr(event, 'delta'):
                        text = event.delta
                        if text:
                            text_chunks.append(text)
                            # Print first character of text to show we're getting it
                            if len(text_chunks) <= 10:
                                print(f"📝 Text chunk #{len(text_chunks)}: {text[:50]}...")

        print("\n" + "=" * 80)
        print(f"\n✓ Stream complete!")
        print(f"Total events: {event_count}")
        print(f"Total searches: {search_count}")
        print(f"Total text chunks: {len(text_chunks)}")

        if text_chunks:
            full_text = "".join(text_chunks)
            print(f"\nFirst 200 characters of response:")
            print(full_text[:200])
            print(f"\n... (total {len(full_text)} characters)")
        else:
            print("\n⚠️ No text received!")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(test_single_job())
