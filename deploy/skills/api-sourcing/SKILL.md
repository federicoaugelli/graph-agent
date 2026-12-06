---
name: api-sourcing
description: Verify and integrate big-tech career APIs (Microsoft, Netflix, Nvidia and other Eightfold/Workday boards) for job sourcing. Use when probing career endpoints, building fetchers for job-digest, or debugging 403/429/empty results from job boards.
---

# Career API sourcing

Verified on 2026-12-03 against live boards. Re-verify freshness before trusting
any endpoint: boards rotate platforms and kill legacy APIs without notice.

## Working endpoints

### Microsoft (Eightfold PCSX)
- `GET https://apply.careers.microsoft.com/api/pcsx/search?domain=microsoft.com&query=<q>&start=<offset>&num=10`
- Freshness: `postedTs` (epoch ms). Beware: `postedTs` != `creationTs` (reopened
  jobs get a new postedTs).
- Permalink: `https://jobs.careers.microsoft.com/global/en/job/<id>` redirects
  to home (NOT a permalink); use `https://apply.careers.microsoft.com/careers/job/<id>`.
- Dead ends: `gcsservices.careers.microsoft.com` (TLS hostname mismatch, dead);
  `/api/apply/v2/jobs` on this host -> 403.
- Rate limit: 429 on bursts. Pace ~8s between calls, retry with backoff.

### Netflix (Eightfold legacy v2)
- `GET https://explore.jobs.netflix.net/api/apply/v2/jobs?domain=netflix.com&query=<q>&start=<offset>&num=10`
- `/api/pcsx/search` on this host -> 403: the two Eightfold platforms are NOT
  interchangeable per tenant.
- `num>10` is silently ignored; `sort_by=timestamp` does not really sort ->
  filter freshness client-side on `t_create`.
- Rate limit: aggressive, 429 with a TEXT body (not JSON). Pace ~18s before
  each call, retry with backoff; do not parallelize Netflix queries.

### Nvidia (Workday CXS)
- `POST https://nvidia.wd5.myworkdayjobs.com/wday/cxs/nvidia/NVIDIA/jobs`
  body: `{"appliedFacets": {}, "limit": 20, "offset": 0, "searchText": "<q>"}`
- GET -> 400. `limit>20` -> 400 (error body may be gzipped).
- Dates are RELATIVE ("Posted Today", "Posted N Days Ago") -> convert
  conservatively; absolute date only in the single-job detail endpoint
  (`/wday/cxs/nvidia/NVIDIA/job/<path>`).

## General pattern (Eightfold / Workday)
- Eightfold tenants expose either `/api/pcsx/search` or `/api/apply/v2/jobs`;
  try one, fall back to the other on 403. `domain=<tenant>.com` is required.
- Workday CXS is always POST, `limit<=20`, offset pagination, relative dates.
- Verify with REAL data: check `postedTs`/posted dates include today/yesterday,
  and fetch one permalink to confirm HTTP 200.

## How to probe efficiently
1. Write ONE batch probe script (stdlib only) that sweeps queries/pages for all
   target boards with internal pacing, retries and backoff. Run it in a single
   shell call (or execute_code); print a compact summary table, save full JSON
   to workspace files.
2. Never hammer a board with rapid sequential tool calls: per-IP rate limits
   have short windows and bursts poison later probes.
3. Dedup jobs by stable id with a source prefix (`ms:<id>`, `nflx:<id>`,
   `nvda:<JR>`).
4. Fetchers must fail soft: one board's 429/404 must not abort the whole digest.
5. Known dead sources (2026-12): zk/ashby/axiom board -> 404; check the project
   README's source census before wiring anything.
