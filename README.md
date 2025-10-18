# Parallel OpenAI Deep Research Runner

A Python script that runs two OpenAI Deep Research jobs in parallel, compares their initial outputs, and streams the better response.

## Features

- **Parallel Execution**: Runs two independent deep research jobs simultaneously (Job A & Job B)
- **Real-time Citation Streaming**: Emits citations as they arrive from both jobs
- **Smart Selection**: Uses GPT-4 to evaluate the first 100 words from each job and selects the stronger response
- **Automatic Cancellation**: Stops the losing job after making the decision
- **Citation Deduplication**: Prevents duplicate URLs from being emitted
- **Retry Logic**: Automatically retries failed API calls (max 2 retries)
- **Streaming Output**: Streams the winning job's narrative in real-time

## Requirements

- Python 3.9+
- OpenAI API key with access to Deep Research models

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Set up your OpenAI API key:
```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
```

## Usage

### Basic Usage

Run the script with the hardcoded example query:

```bash
python deep_research_runner.py
```

The default query is: "Why did humans evolve to die?"

### Programmatic Usage

```python
import asyncio
from deep_research_runner import DeepResearchRunner, EventType

async def run_research():
    runner = DeepResearchRunner(timeout=300)
    query = "Your research question here"

    async for event in runner.run_deep_research(query):
        if event.type == EventType.CITATION:
            print(f"Citation: {event.data.url}")

        elif event.type == EventType.DECISION:
            print(f"Winner: Job {event.data.winner}")
            print(f"Reason: {event.data.reason}")

        elif event.type == EventType.NARRATIVE:
            print(event.data.text, end='')

        elif event.type == EventType.DONE:
            print("\nDone!")

asyncio.run(run_research())
```

### Custom Timeout

```python
runner = DeepResearchRunner(timeout=600)  # 10 minutes
```

Or pass it in the options:

```python
async for event in runner.run_deep_research(query, opts={'timeout': 600}):
    # ...
```

## How It Works

1. **Launch**: Two parallel deep research jobs start immediately with the same query
2. **Stream Citations**: As each job searches the web and finds sources, citations are streamed and deduplicated by URL
3. **Buffer Words**: The first 100 words from each job's narrative are collected
4. **Make Decision**: Once both jobs have produced 100 words, GPT-4 evaluates them based on:
   - Structure and clarity
   - Authoritative and well-researched content
   - Relevance to the query
   - Potential to fully answer the question
5. **Continue Winner**: The winning job's narrative continues streaming, while the losing job is cancelled
6. **Complete**: A `DONE` event is emitted when the research is complete

## Event Types

The async stream emits the following event types:

- **`CITATION`**: Citation from either job (before decision) or winning job (after decision)
  - Contains: `job`, `url`, `title`, `snippet`, `timestamp`

- **`DECISION`**: Announcement of which job won
  - Contains: `winner` ("A" or "B"), `reason`

- **`NARRATIVE`**: Text chunks from the winning job's response
  - Contains: `job`, `text`

- **`DONE`**: End of stream signal

## Example Output

```
Running parallel deep research for query: 'Why did humans evolve to die?'

================================================================================

[CITATION - Job A]
  Title: The Evolution of Aging
  URL: https://example.com/aging-evolution
  Snippet: Research into the evolutionary biology of senescence...

[CITATION - Job B]
  Title: Why Do We Age and Die?
  URL: https://example.com/why-we-die
  Snippet: The programmed theory of aging suggests...

================================================================================

🎯 DECISION: Job B selected
Reason: Response B provides a more structured introduction with clearer scientific
foundation and better addresses the evolutionary perspective of the query.

================================================================================

Continuing with winning job's response:

The evolution of death in humans is a complex topic that involves trade-offs
between reproduction and longevity. Several theories explain why aging and death
evolved...

[Response continues streaming...]

================================================================================
Research complete!
================================================================================
```

## Configuration

- **Timeout**: Default 300 seconds (5 minutes), configurable per request
- **Max Retries**: 2 retries for failed API calls
- **Decision Model**: GPT-4o with temperature 0.3
- **Research Model**: o3-deep-research-2025-06-26

## Error Handling

- API timeouts trigger automatic retries (max 2)
- Failed jobs propagate exceptions after retry exhaustion
- Decision model failures default to Job A
- All errors are logged with stack traces

## License

MIT
