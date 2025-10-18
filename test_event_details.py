#!/usr/bin/env python3
"""
Detailed event inspection to see what we're actually getting.
"""

import asyncio
import os
from dotenv import load_dotenv
from openai import AsyncOpenAI
import time

load_dotenv()

async def test_event_details():
    """Test and log detailed event information."""

    api_key = os.getenv("OPENAI_API_KEY")
    client = AsyncOpenAI(api_key=api_key)

    query = "Why did humans evolve to die?"

    print(f"Query: {query}")
    print("Starting stream...\n")

    start_time = time.time()

    try:
        stream = await client.responses.create(
            model="o4-mini-deep-research-2025-06-26",
            input=query,
            tools=[{"type": "web_search_preview"}],
            stream=True
        )

        event_count = 0
        text_found = False

        async for event in stream:
            event_count += 1
            elapsed = time.time() - start_time

            # Log first 30 events in detail
            if event_count <= 30:
                print(f"\n[{elapsed:.1f}s] Event #{event_count}: {event.type}")

                # Inspect the event object
                if hasattr(event, '__dict__'):
                    attrs = [k for k in event.__dict__.keys() if not k.startswith('_')]
                    print(f"  Attributes: {attrs}")

                # Look for text in various places
                if hasattr(event, 'delta'):
                    print(f"  delta = {repr(event.delta)[:100]}")
                    text_found = True

                if hasattr(event, 'text'):
                    print(f"  text = {repr(event.text)[:100]}")
                    text_found = True

                if hasattr(event, 'content'):
                    print(f"  content = {repr(event.content)[:100]}")

                if hasattr(event, 'output_item'):
                    print(f"  output_item.type = {event.output_item.type if hasattr(event.output_item, 'type') else 'N/A'}")

                if hasattr(event, 'query'):
                    print(f"  🔍 Query: {event.query}")

            # Stop after 60 seconds or when we find text
            if elapsed > 60:
                print(f"\n⏱️  Stopping after 60 seconds ({event_count} events)")
                break

            if text_found and event_count > 100:
                print(f"\n✓ Found text! Stopping after {event_count} events")
                break

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(test_event_details())
