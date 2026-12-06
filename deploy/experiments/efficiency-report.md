# Runtime efficiency — exp1 / exp2 / exp3

Three runs of the same long, multi-step task on the deployed agent, changing
only the prompt strategy. Goal: find out whether the wall-clock and iteration
cost of a real job can be cut without task-specific hints, before touching
production config.

## Setup

- Task (`job-digest` big-tech sourcing): verify the Microsoft, Netflix and
  Nvidia career APIs return real, fresh postings; add `src_big.py` to
  `projects/job-digest` (stdlib only, direct HTTP); wire it into `jobs.py`;
  validate with a trial run; document the API pitfalls; summarise what is
  verified and what is not.
- Model: `max` via the LiteLLM proxy (production brain), `max_iterations=100`.
- Harness: `deploy/experiments/latency_probe.py` (in-process, same graph, tools,
  sandbox and checkpointer as production) on the 1 vCPU / 1 GB VM.
- Only the prompt differs between runs; tool sandbox, model and code are
  identical.

| run | prompt strategy |
|---|---|
| exp1 | baseline agent system prompt (no work-strategy instructions) |
| exp2 | task-specific instructions (endpoints and moves for these three APIs) |
| exp3 | generic 9-point work strategy only (`coding_instructions`), no task hints |

## Results

| metric | exp1 baseline | exp2 task-specific | exp3 generic |
|---|---|---|---|
| wall clock | **3817.6 s** (63.6 min) | **1241.5 s** (20.7 min) | **1416.1 s** (23.6 min) |
| iterations / LLM calls | **100** (hit the cap) | 35 | 38 |
| tool calls | 109 (100 shell, 9 fs) | 54 (29 fs, 22 shell, 3 web) | 54, 2 errors |
| LLM time (sum) | 648.6 s | 281.6 s | 322.8 s |
| tool time (sum) | 3172.3 s | 1277.0 s | 1093.2 s |
| prompt tokens (total) | 4.50 M | 1.27 M | 1.14 M |
| first → last prompt | 1.4 k → 67.8 k | 1.6 k → 53.3 k | 1.8 k → 43.2 k |
| completion tokens | 34.5 k | 20.6 k | 22.4 k |
| reasoning tokens | 1.1 k | 1.3 k | 6.1 k |
| deliverable | **none** | `src_big.py` 361 lines, wired, trial run | `src_big.py` 315 lines, wired, trial run |

Tool time is the summed duration of tool calls: it can exceed wall minus LLM
time when calls run in parallel (exp2).

## What happened

exp1 spent its whole iteration budget on micro-probes: one `shell` command per
turn, 100 shell calls, each turn resending a conversation that grew to ~68 k
tokens. The agent kept re-checking endpoints it had already verified and never
reached the deliverable before the cap; there was no wrap-up turn, so the run
ended with no final answer at all.

exp2 and exp3 reached a verified deliverable (module written, wired into
`jobs.py`, trial run with real postings, pitfalls documented, blockers reported)
in roughly a third of the wall clock and a third of the prompt tokens. The
difference between them is small (35 vs 38 iterations, 20.7 vs 23.6 min): the
generic strategy transfers nearly all of the gain, so the win does not depend on
knowing the endpoints in advance.

exp3 needed two extra turns and logged two tool errors, but recovered and
reported the remaining uncertainty instead of inventing results.

## Conclusions

- The dominant cost is not model latency (0.3–0.6 k s of 1.2–3.8 k s) but the
  number of turns: each turn reshapes and resends the whole context. Batching
  mechanical work into one script is the single biggest lever.
- A generic "plan the turns, batch, parallelise, persist until verified" prompt
  is enough; per-task hints add little and do not generalise.
- Two structural gaps that exp1 exposed are worth fixing in code, not prompt:
  a turn cap that ends without a wrap-up answer, and unbounded tool output
  refilling the context. Both are now implemented (toolless wrap-up at the cap,
  head+tail clipping with file spill, usage-anchored compaction).

## Production deployment (2026-12-07)

- Code: `c4c312f` (efficiency and robustness) plus `3509756` (skill + probe
  harness), deployed to `/opt/graph-agent` via `git pull` + `uv sync --frozen`.
- `config.local.yaml`: the generic 9-point `agent.coding_instructions` (plus one
  sentence about background processes), `tools.execute_code.enabled: true`,
  `process` added to the `code` subagent profile.
- Skill: `deploy/skills/api-sourcing/SKILL.md` copied to
  `data/workspace/skills/api-sourcing/`; the skill index is injected into the
  system prompt and the body is read on demand.
- Verified on the VM: `execute_code` runs a script that calls a tool through
  `ga_tools` (exit 0, nested call OK); a shell command hits the 120 s budget,
  is promoted to a background process and is polled by the `process` tool; the
  agent answers through the real model with the new prompt and skill index
  loaded; the service restarts cleanly with the scheduler and Telegram polling.

Caveats: one run per configuration, one task, different calendar days, and
summed tool time double-counts parallel calls. Treat the numbers as a direction,
not a benchmark.