#!/usr/bin/env python3
"""
Parallel OpenAI Deep Research Runner
Runs two deep research jobs in parallel and chooses the better one based on the first 100 words.
"""

import asyncio
import os
from typing import AsyncIterator, Dict, List, Optional, Set
from dataclasses import dataclass
from enum import Enum
import time

from openai import AsyncOpenAI


class EventType(Enum):
    """Event types emitted by the research stream."""
    CITATION = "citation"
    NARRATIVE = "narrative"
    DECISION = "decision"
    DONE = "done"


@dataclass
class Citation:
    """Represents a citation from a research job."""
    job: str
    url: str
    title: str
    snippet: str
    timestamp: float


@dataclass
class NarrativeChunk:
    """Represents a chunk of narrative text from a job."""
    job: str
    text: str


@dataclass
class Decision:
    """Represents the decision of which job to continue."""
    winner: str
    reason: str


@dataclass
class StreamEvent:
    """Generic stream event."""
    type: EventType
    data: any


class DeepResearchRunner:
    """Manages parallel deep research jobs and selects the best one."""

    def __init__(self, api_key: Optional[str] = None, timeout: int = 300):
        """
        Initialize the Deep Research Runner.

        Args:
            api_key: OpenAI API key (defaults to OPENAI_API_KEY env var)
            timeout: Timeout for each job in seconds (default 300)
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key must be provided or set in OPENAI_API_KEY environment variable")

        self.client = AsyncOpenAI(api_key=self.api_key)
        self.timeout = timeout
        self.seen_urls: Set[str] = set()

    async def _run_single_job(
        self,
        job_id: str,
        query: str,
        output_queue: asyncio.Queue,
        word_buffer: List[str],
        buffer_lock: asyncio.Lock,
        cancel_event: asyncio.Event
    ):
        """
        Run a single deep research job.

        Args:
            job_id: Identifier for this job ("A" or "B")
            query: Research query
            output_queue: Queue to emit events to
            word_buffer: Shared buffer to collect first 100 words
            buffer_lock: Lock for word buffer access
            cancel_event: Event to signal job cancellation
        """
        max_retries = 2
        retry_count = 0

        while retry_count <= max_retries:
            try:
                print(f"[Job {job_id}] Starting deep research...", flush=True)

                # Create the deep research request using Responses API
                stream = await asyncio.wait_for(
                    self.client.responses.create(
                        model="o4-mini-deep-research-2025-06-26",
                        input=query,
                        tools=[{"type": "web_search_preview"}],
                        stream=True
                    ),
                    timeout=self.timeout
                )

                # Process the streaming response
                word_count = 0
                buffer_filled = False
                final_message_text = ""
                event_count = 0
                text_started = False

                async for event in stream:
                    event_count += 1

                    # Log progress every 50 events
                    if event_count % 50 == 0:
                        print(f"[Job {job_id}] Processing event #{event_count}...", flush=True)
                    # Check if this job has been cancelled
                    if cancel_event.is_set():
                        return

                    # Handle different event types from Responses API
                    if hasattr(event, 'type'):
                        # Handle web_search_call events
                        if event.type.startswith('response.web_search_call'):
                            # Log web search activity
                            if event.type == 'response.web_search_call.searching':
                                if hasattr(event, 'query'):
                                    print(f"[Job {job_id}] Searching: {event.query}", flush=True)

                            elif event.type == 'response.web_search_call.completed':
                                if hasattr(event, 'results'):
                                    # Extract citations from search results
                                    for result in event.results[:5]:  # Top 5 results
                                        if hasattr(result, 'url'):
                                            url = result.url
                                            title = getattr(result, 'title', 'Untitled')
                                            snippet = getattr(result, 'snippet', '')

                                            citation_obj = Citation(
                                                job=job_id,
                                                url=url,
                                                title=title,
                                                snippet=snippet,
                                                timestamp=time.time()
                                            )

                                            # Deduplicate by URL
                                            if citation_obj.url not in self.seen_urls:
                                                self.seen_urls.add(citation_obj.url)
                                                await output_queue.put(StreamEvent(
                                                    type=EventType.CITATION,
                                                    data=citation_obj
                                                ))

                        # Handle message content (the actual response text)
                        elif event.type == 'response.output_item.added':
                            if hasattr(event, 'output_item'):
                                item = event.output_item
                                if hasattr(item, 'type') and item.type == 'message':
                                    if hasattr(item, 'content') and len(item.content) > 0:
                                        for content_block in item.content:
                                            if hasattr(content_block, 'type') and content_block.type == 'output_text':
                                                text = getattr(content_block, 'text', '')
                                                if text:
                                                    final_message_text += text

                                                    # Emit narrative chunk
                                                    await output_queue.put(StreamEvent(
                                                        type=EventType.NARRATIVE,
                                                        data=NarrativeChunk(job=job_id, text=text)
                                                    ))

                                                    # Buffer first 100 words
                                                    if not buffer_filled:
                                                        words = text.split()
                                                        async with buffer_lock:
                                                            if word_count < 100:
                                                                words_to_add = min(100 - word_count, len(words))
                                                                word_buffer.extend(words[:words_to_add])
                                                                word_count += words_to_add

                                                                if word_count >= 100:
                                                                    buffer_filled = True

                                                # Extract annotations (citations)
                                                if hasattr(content_block, 'annotations'):
                                                    for annotation in content_block.annotations:
                                                        citation_obj = Citation(
                                                            job=job_id,
                                                            url=annotation.url,
                                                            title=getattr(annotation, 'title', ''),
                                                            snippet='',
                                                            timestamp=time.time()
                                                        )

                                                        # Deduplicate by URL
                                                        if citation_obj.url not in self.seen_urls:
                                                            self.seen_urls.add(citation_obj.url)
                                                            await output_queue.put(StreamEvent(
                                                                type=EventType.CITATION,
                                                                data=citation_obj
                                                            ))

                        # Handle text deltas for streaming text - CORRECT EVENT TYPE
                        elif event.type == 'response.output_text.delta':
                            if hasattr(event, 'delta'):
                                # delta is a string directly, not an object
                                text = event.delta
                                if text:
                                    if not text_started:
                                        text_started = True
                                        print(f"[Job {job_id}] ✓ Text generation started at event #{event_count}", flush=True)

                                    final_message_text += text

                                    # Emit narrative chunk
                                    await output_queue.put(StreamEvent(
                                        type=EventType.NARRATIVE,
                                        data=NarrativeChunk(job=job_id, text=text)
                                    ))

                                    # Buffer first 100 words
                                    if not buffer_filled:
                                        words = text.split()
                                        async with buffer_lock:
                                            if word_count < 100:
                                                words_to_add = min(100 - word_count, len(words))
                                                word_buffer.extend(words[:words_to_add])
                                                word_count += words_to_add

                                                if word_count >= 100:
                                                    buffer_filled = True
                                                    print(f"[Job {job_id}] Collected 100 words for comparison", flush=True)

                # Job completed successfully
                return

            except asyncio.TimeoutError:
                retry_count += 1
                if retry_count > max_retries:
                    raise
                await asyncio.sleep(1)  # Brief pause before retry

            except Exception as e:
                retry_count += 1
                if retry_count > max_retries:
                    raise
                await asyncio.sleep(1)

    async def _decide_winner(
        self,
        buffer_a: List[str],
        buffer_b: List[str],
        query: str
    ) -> Decision:
        """
        Use GPT-4 to decide which response is better based on the first 100 words.

        Args:
            buffer_a: First 100 words from Job A
            buffer_b: First 100 words from Job B
            query: Original research query

        Returns:
            Decision object with winner and reason
        """
        text_a = " ".join(buffer_a)
        text_b = " ".join(buffer_b)

        decision_prompt = f"""You are evaluating two research responses to determine which one is stronger and more promising.

Research Query: "{query}"

Response A (first 100 words):
{text_a}

Response B (first 100 words):
{text_b}

Based on these initial excerpts, which response demonstrates:
1. Better structure and clarity
2. More authoritative and well-researched content
3. More direct relevance to the query
4. Better potential to fully answer the question

Respond with ONLY a JSON object in this exact format:
{{"winner": "A", "reason": "Brief explanation of why this response is stronger"}}

OR

{{"winner": "B", "reason": "Brief explanation of why this response is stronger"}}
"""

        max_retries = 2
        retry_count = 0

        while retry_count <= max_retries:
            try:
                response = await self.client.chat.completions.create(
                    model="gpt-4o",
                    messages=[
                        {
                            "role": "user",
                            "content": decision_prompt
                        }
                    ],
                    temperature=0.3
                )

                result = response.choices[0].message.content.strip()

                # Parse JSON response
                import json
                decision_data = json.loads(result)

                return Decision(
                    winner=decision_data["winner"],
                    reason=decision_data["reason"]
                )

            except Exception as e:
                retry_count += 1
                if retry_count > max_retries:
                    # Fallback to Job A if decision fails
                    return Decision(
                        winner="A",
                        reason="Decision model failed; defaulting to Job A"
                    )
                await asyncio.sleep(1)

    async def run_deep_research(
        self,
        query: str,
        opts: Optional[Dict] = None
    ) -> AsyncIterator[StreamEvent]:
        """
        Run two parallel deep research jobs and stream the better one.

        Args:
            query: Research question
            opts: Optional configuration (timeout, etc.)

        Yields:
            StreamEvent objects (citations, narrative chunks, decision, done)
        """
        if opts and 'timeout' in opts:
            self.timeout = opts['timeout']

        # Shared state
        output_queue = asyncio.Queue()
        buffer_a: List[str] = []
        buffer_b: List[str] = []
        buffer_lock = asyncio.Lock()

        cancel_event_a = asyncio.Event()
        cancel_event_b = asyncio.Event()

        # Start both jobs
        job_a = asyncio.create_task(
            self._run_single_job("A", query, output_queue, buffer_a, buffer_lock, cancel_event_a)
        )
        job_b = asyncio.create_task(
            self._run_single_job("B", query, output_queue, buffer_b, buffer_lock, cancel_event_b)
        )

        decision_made = False
        winner = None

        # Stream events until both jobs complete or decision is made
        while True:
            # Check if both buffers have 100 words and we haven't made a decision
            if not decision_made and len(buffer_a) >= 100 and len(buffer_b) >= 100:
                decision_made = True

                # Make decision
                decision = await self._decide_winner(buffer_a, buffer_b, query)
                winner = decision.winner

                # Emit decision
                yield StreamEvent(
                    type=EventType.DECISION,
                    data=decision
                )

                # Cancel the losing job
                if winner == "A":
                    cancel_event_b.set()
                    job_b.cancel()
                else:
                    cancel_event_a.set()
                    job_a.cancel()

            try:
                # Get next event with timeout
                event = await asyncio.wait_for(output_queue.get(), timeout=1.0)

                # Filter events after decision is made
                if decision_made:
                    # Only emit events from the winning job
                    if event.type == EventType.NARRATIVE:
                        if event.data.job == winner:
                            yield event
                    elif event.type == EventType.CITATION:
                        if event.data.job == winner:
                            yield event
                else:
                    # Before decision, emit all citations
                    if event.type == EventType.CITATION:
                        yield event

            except asyncio.TimeoutError:
                # Check if both jobs are done
                if job_a.done() and job_b.done():
                    break

        # Emit done event
        yield StreamEvent(
            type=EventType.DONE,
            data=None
        )


async def main():
    """Example usage with hardcoded query."""

    query = "Why did humans evolve to die?"

    print(f"Running parallel deep research for query: '{query}'\n")
    print("=" * 80)
    print()

    runner = DeepResearchRunner(timeout=300)

    try:
        async for event in runner.run_deep_research(query):
            if event.type == EventType.CITATION:
                citation = event.data
                print(f"\n[CITATION - Job {citation.job}]")
                print(f"  Title: {citation.title}")
                print(f"  URL: {citation.url}")
                if citation.snippet:
                    print(f"  Snippet: {citation.snippet[:100]}...")
                print()

            elif event.type == EventType.DECISION:
                decision = event.data
                print("\n" + "=" * 80)
                print(f"\n🎯 DECISION: Job {decision.winner} selected")
                print(f"Reason: {decision.reason}\n")
                print("=" * 80)
                print("\nContinuing with winning job's response:\n")

            elif event.type == EventType.NARRATIVE:
                # Print narrative chunks from the winning job
                print(event.data.text, end='', flush=True)

            elif event.type == EventType.DONE:
                print("\n\n" + "=" * 80)
                print("Research complete!")
                print("=" * 80)

    except Exception as e:
        print(f"\nError during research: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # Load environment variables
    from dotenv import load_dotenv
    load_dotenv()

    asyncio.run(main())
