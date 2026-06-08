# Aether Worker Pool

A distributed LLM-backed worker service that is part of the **Project Aether** orchestration mesh. It continuously polls Redis queues, processes jobs through the Anthropic Claude API, and publishes structured results downstream for the telemetry pipeline.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   aether-worker-pool                    │
│                                                         │
│  Redis (aether:ingest:*)                                │
│       │  rpop                                           │
│       ▼                                                 │
│  BaseWorker._poll_loop()                                │
│       │  asyncio.Semaphore (MAX_CONCURRENT_WORKERS)     │
│       ▼                                                 │
│  LLMWorker.process()                                    │
│       │  ContextProcessor.extract_content()             │
│       │  ContextProcessor.build_prompt()                │
│       │  anthropic.beta.prompt_caching.messages.create()│
│       │    └─ Exponential backoff retry (max 3)         │
│       ▼                                                 │
│  ResultPublisher.publish_result()                       │
│       │  lpush aether:worker:results:{session_id}       │
│       │  lpush aether:telemetry:metrics                 │
│       ▼                                                 │
│  aether-telemetry-pipeline (downstream consumer)        │
└─────────────────────────────────────────────────────────┘
```

### Key design decisions

| Concern | Approach |
|---|---|
| Concurrency | `asyncio.Semaphore` bounded to `MAX_CONCURRENT_WORKERS` |
| LLM cost reduction | Prompt caching via `anthropic-beta: prompt-caching-2024-07-31` |
| Fault tolerance | Exponential backoff retry (3 attempts) on HTTP 429/5xx |
| Observability | Structured JSON logs via `structlog` |
| Configuration | Pydantic `BaseSettings` with env-var + `.env` file support |
| Graceful shutdown | SIGTERM/SIGINT handlers drain in-flight tasks before exit |

---

## Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `ANTHROPIC_API_KEY` | Yes | — | Anthropic API secret key |
| `REDIS_URL` | No | `redis://localhost:6379/0` | Redis connection URL |
| `MODEL` | No | `claude-sonnet-4-6` | Claude model identifier |
| `MAX_TOKENS` | No | `1024` | Maximum tokens per LLM completion |
| `MAX_CONCURRENT_WORKERS` | No | `5` | Concurrent job coroutine limit |
| `QUEUE_POLL_INTERVAL_MS` | No | `200` | Milliseconds between Redis polls |
| `LOG_LEVEL` | No | `INFO` | Logging verbosity |

---

## Redis Key Schema

| Key Pattern | Operation | Description |
|---|---|---|
| `aether:ingest:*` | `RPOP` | Inbound job frames (written by ingest services) |
| `aether:worker:results:{session_id}` | `LPUSH` | Processed job results |
| `aether:telemetry:metrics` | `LPUSH` | Worker telemetry metrics |

---

## Concurrency Model

The worker uses a single-process async event loop with bounded concurrency:

```
Event Loop
   │
   ├── _poll_loop()          # one coroutine, scans keys every QUEUE_POLL_INTERVAL_MS
   │       │
   │       └── asyncio.create_task(_run_job(job))   # N tasks, up to MAX_CONCURRENT_WORKERS
   │               │
   │               └── asyncio.Semaphore.acquire()  # blocks if limit reached
   │                       │
   │                       └── LLMWorker.process()  # Anthropic API call
```

Backpressure is applied naturally: if all semaphore slots are occupied, new
tasks are created but immediately parked at `Semaphore.acquire()` — Redis
polling continues uninterrupted.

---

## Local Setup

### Prerequisites
- Python 3.11+
- Redis 7+ (local or Docker)
- Anthropic API key

### Quick start

```bash
# 1. Clone and enter the repo
cd aether-worker-pool

# 2. Create a virtual environment
python3 -m venv .venv && source .venv/bin/activate

# 3. Install dependencies
make install

# 4. Configure environment
cp .env.example .env          # then edit .env with your API key
export ANTHROPIC_API_KEY=sk-...

# 5. Start Redis (Docker)
docker run -d -p 6379:6379 redis:7-alpine

# 6. Run the worker
make run
```

### Running tests

```bash
make test
```

### Docker

```bash
make docker-build
docker run --rm --env-file .env aether-worker-pool:latest
```

---

## Project Structure

```
aether-worker-pool/
├── workers/
│   ├── base.py            # Abstract BaseWorker with semaphore + signal handling
│   └── llm_worker.py      # LLMWorker: Anthropic API, retry, prompt caching
├── processors/
│   ├── context_processor.py  # Payload extraction & prompt construction
│   └── result_publisher.py   # Redis result & metric publishing
├── models/
│   └── job.py             # Pydantic v2: Job, JobResult, JobStatus
├── core/
│   ├── config.py          # Pydantic BaseSettings singleton
│   └── logging.py         # structlog JSON logging setup
├── tests/
│   ├── conftest.py        # Shared fixtures (mock Redis, mock Anthropic)
│   └── test_worker.py     # Unit tests
└── main.py                # Async entry point with signal handling
```
