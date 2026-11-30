# Agentic Workflow Runtime

A small, durable runtime for multi-agent workflows. A planner turns a goal into a typed DAG, an executor runs independent branches concurrently, and a critic accepts each result, asks for a bounded replan, or escalates. Steps that write or call out of process stop at a human checkpoint that survives a process restart.

The default language-model backend is deterministic and offline. Set `OPENAI_API_KEY` when you want an OpenAI-compatible chat-completions endpoint instead.

## Architecture

```mermaid
flowchart LR
  subgraph control [Control plane]
    CLI[CLI]
    API[FastAPI]
  end
  RT[WorkflowRuntime]
  LOOP[Agent loop]
  P[Planner]
  E[Executor]
  C[Critic]
  LLM[LLM provider]
  POL[Policy and rate limits]
  REG[Tool registry]
  DB[(SQLite checkpoints)]
  TR[Trace]

  CLI --> RT
  API --> RT
  RT --> LOOP
  RT --> DB
  LOOP --> P
  LOOP --> E
  LOOP --> C
  LOOP --> TR
  P --> LLM
  C --> LLM
  E --> POL
  POL --> REG
```

| Piece | Responsibility |
| --- | --- |
| Planner | Asks the model for a JSON DAG. Validates ids, edges, cycles, and tool schemas. Raises a step's risk to the tool's risk so a model cannot mark `http_fetch` as `read`. |
| Executor | Runs ready steps with `asyncio`, a parallelism cap, per-tool timeouts, a sliding-window rate limit, and exponential backoff on transient failures. |
| Critic | Scores a step against its acceptance criteria and returns `approve`, `replan`, or `escalate`. |
| Policy | Allowlist, denylist, and a maximum risk. This is an in-process guardrail, not a VM. |
| Checkpoint store | SQLite snapshot of the run, step statuses, tool-call trace, approvals, and spans. Saved after every transition. |
| Control plane | `GET /health`, `POST /runs`, `GET /runs`, `GET /runs/{id}`, `POST /runs/{id}/approve`, `POST /runs/{id}/reject`, `GET /tools`. |

Upstream values move through explicit references, not string templates:

```json
{"text": {"$ref": "steps.search_runbooks.output.context"}}
```

## Run state machine

```mermaid
stateDiagram-v2
  [*] --> PLANNING
  PLANNING --> RUNNING: plan validated
  PLANNING --> FAILED: plan invalid or budget exceeded
  RUNNING --> WAITING_APPROVAL: a ready step is write, external, or requires_approval
  RUNNING --> RUNNING: critic requests a replan inside budget
  RUNNING --> SUCCEEDED: every remaining step succeeded
  RUNNING --> FAILED: step failure or budget exhausted
  RUNNING --> REJECTED: a reviewer rejected a step
  RUNNING --> ESCALATED: critic escalated, or replan budget is exhausted
  WAITING_APPROVAL --> RUNNING: approve or reject
  SUCCEEDED --> [*]
  FAILED --> [*]
  REJECTED --> [*]
  ESCALATED --> [*]
```

`read` steps that are already ready keep running while a sibling waits for approval. The run status becomes `waiting_approval` when nothing else can start. Approving a step resumes from the checkpoint. Rejecting it skips every dependent step. If any step was rejected, the run finishes as `rejected` even when earlier read steps succeeded.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env

agentic-runtime --database runtime.db run \
  --goal "Triage the checkout API incident" \
  --provider mock
```

Exit code `0` means the run succeeded, `2` means it is waiting for a person, and `1` means it failed, was rejected, or escalated. Add `--auto-approve` only for a local demo. The HTTP API never auto-approves.

```bash
agentic-runtime --database runtime.db serve
curl -s localhost:8000/health
```

Packaged workflows:

```bash
python examples/incident_triage.py
python examples/research_and_draft.py

agentic-runtime --database runtime.db run --workflow incident-triage --provider mock --json
agentic-runtime --database runtime.db run --workflow research-and-draft --provider mock
```

`incident-triage` searches a local runbook, extracts severity, estimates impact, fetches a stubbed status page, and drafts a ticket. The status fetch (`external`) and the ticket (`write`) each wait for approval. `research-and-draft` searches notes, extracts a recommendation, and pauses once, before the brief is drafted.

## Human approval

Start the research workflow and leave the gate closed:

```bash
agentic-runtime --database runtime.db run \
  --workflow research-and-draft \
  --provider mock \
  --json
```

The body has `"status": "waiting_approval"` and one entry in `pending_approvals`. The process can exit. A new process reads the same file:

```bash
agentic-runtime --database runtime.db status RUN_ID
agentic-runtime --database runtime.db approve RUN_ID --comment "ship the brief"
agentic-runtime --database runtime.db reject RUN_ID --comment "do not send"
```

The same transitions over HTTP:

```bash
curl -s -X POST localhost:8000/runs \
  -H 'content-type: application/json' \
  -d '{"goal":"Research checkout latency and draft a brief"}'

curl -s -X POST localhost:8000/runs/RUN_ID/approve \
  -H 'content-type: application/json' \
  -d '{"comment":"ship the brief"}'
```

`step_id` is optional when exactly one approval is pending. `GET /runs/{id}` returns step statuses, tool-call inputs and outputs, critic scores, the span trace, and a Mermaid graph of the DAG.

A crash is not an approval. `agentic-runtime recover RUN_ID` closes spans that were still open, resets steps left in `running` back to `pending`, and continues. Tool execution is at-least-once, so tools should be safe to run twice. The built-in ticket tool only renders a draft and returns a deterministic id, so a retry does not file anything.

## Tools

| Tool | Risk | What it does |
| --- | --- | --- |
| `calculator` | read | Arithmetic via an AST walk. Names, calls, and attributes are rejected. Exponents above 32 are rejected. |
| `document_search` | read | Keyword search over an in-memory corpus that ships with the examples. |
| `structured_extract` | read | Pulls requested fields from `key: value` lines or a JSON object. |
| `http_fetch` | external | GET against an allowlist. Returns built-in stubs unless `HTTP_ALLOW_NETWORK=true`. |
| `ticket_draft` | write | Renders a draft ticket. It does not submit it. |

`GET /tools` publishes each tool's JSON Schema, timeout, rate limit, and risk. A step reference the model marks as `read` is raised when the tool is `write` or `external`. Those risks, and any step with `requires_approval: true`, pause before the tool runs.

Retries apply only to timeouts and errors raised as transient. Policy denials, bad arguments, and rate-limit rejections fail the attempt immediately. The delay before retry `n` is `min(base * 2^(n-1), max_delay)`, optionally scaled by jitter.

## Configuration

Settings load from the environment and an optional `.env` file. See `.env.example`.

| Variable | Default | Meaning |
| --- | --- | --- |
| `DATABASE_PATH` | `runtime.db` | SQLite checkpoint file. |
| `OPENAI_API_KEY` | unset | When set, planning and critique use `OPENAI_BASE_URL`. |
| `OPENAI_MODEL` | `gpt-4o-mini` | Chat-completions model name. |
| `MAX_STEPS` | `25` | Steps the executor may start. |
| `MAX_TOKENS` | `100000` | Prompt plus completion tokens. |
| `MAX_REPLANS` | `2` | Critic replans before the run escalates. |
| `MAX_TOOL_CALLS` | `100` | Tool invocations, including failed attempts. |
| `MAX_PARALLEL` | `8` | Concurrent steps inside one batch. |
| `HTTP_ALLOW_NETWORK` | `false` | Allow `http_fetch` to leave the stub table. Hosts stay allowlisted. |
| `TOOL_ALLOWLIST` | empty | Comma-separated names. Empty allows every registered tool. |

Budgets are reserved before the work starts, so two parallel branches cannot both pass the same limit. Crossing a budget fails the run and skips steps that have not started.

The offline mock routes goals that mention an incident to the triage DAG and goals that mention research or a draft to the brief DAG. Anything else searches the corpus and extracts a summary. Tests inject `ScriptedLLMProvider` when they need an exact sequence of model responses.

## Production notes

These are the limits of this runtime, and the behaviors it does guarantee.

- **Checkpoint on every transition.** Planning, step start, tool result, critic verdict, approval request, and terminal status are committed in one SQLite transaction. `PRAGMA journal_mode=WAL` is on for file databases. A crash loses at most the call that was in flight.
- **At-least-once tools.** `recover` retries a step left in `running`. Do not register a tool that charges a card or posts a message unless the call itself is idempotent. `ticket_draft` and the HTTP stub are.
- **Approval is durable.** The pending approval row is written before the run returns `waiting_approval`. The decision is written before resumed work executes.
- **Bounded autonomy.** Replans replace the rejected step and the pending steps that depend on it. Succeeded steps stay. When `MAX_REPLANS` is exhausted, the run escalates instead of looping.
- **Single writer.** SQLite is the right store for one runtime process. The `CheckpointStore` protocol is the seam for a Postgres implementation if you run more than one worker. Do not point two processes at one database file.
- **In-process sandbox.** The policy engine, timeouts, rate limits, the calculator AST, and the HTTP allowlist are the guardrails. They are not a container boundary. Run untrusted code somewhere else.
- **Traces are the audit log.** Spans record latency, token counts, retry attempts, tool inputs and outputs, and critic scores. `GET /runs/{id}` returns that JSON plus a Mermaid flowchart colored by step status. Treat tool arguments as sensitive: redact them before they enter a plan if they must not be stored.
- **Network is off by default.** `http_fetch` serves a fixed stub table. Turning on `HTTP_ALLOW_NETWORK` still refuses hosts outside `status.example.com` and `docs.example.com` unless you construct the tool with a wider allowlist.
- **Callers decide the next run.** A failed or rejected checkpoint stays as it is. Starting another attempt is a new `POST /runs`.

Google Ads conversion-action primary and secondary status is not part of this runtime. That setting stays in the Google Ads UI.

## Development

```bash
pip install -e ".[dev]"
ruff check .
ruff format --check .
pytest
```

The suite is offline. It covers DAG scheduling, parallel branches, exponential backoff, step and token and tool-call budgets, critic replans, escalation, approval across a reopened SQLite file, crash recovery, the OpenAI-compatible client via `httpx.MockTransport`, and the FastAPI routes.

Docker:

```bash
docker compose up --build
curl -s localhost:8000/health
```

## Layout

```text
src/agentic_runtime/
  agents/        planner, executor, critic, scheduler
  llm/           mock, scripted, and OpenAI-compatible providers
  tools/         registry, policy, rate limit, built-ins
  state/         checkpoint protocol and SQLite store
  observability/ spans and Mermaid execution graph
  api/           FastAPI control plane
  cli.py
examples/        incident triage and research-and-draft
tests/
```

## License

MIT. See `LICENSE`.
