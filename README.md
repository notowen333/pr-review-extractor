# pr-review-extractor

Mines durable review knowledge from trusted GitHub maintainers into **Amazon Bedrock AgentCore Memory**, so an AI PR reviewer can retrieve a repo's real rules, API Bar Raiser rulings, and "don't flag this" waivers with plain filtered retrieval.

Built for `strands-agents/harness-SDK` ([config](configs/harness-sdk.yaml)) and works for any GitHub repo ([template](configs/generic-example.yaml)). Scope: one-shot historical backfill.

## How it works

```mermaid
flowchart LR
    A["GitHub PR history"] --> B["Trust + Stage 1 filters"]
    B --> C["Stage 2 Decider"]
    C --> D["Admission gate"]
    D --> E["Events<br/>PR × module, oldest first"]
    E --> F[("AgentCore Memory<br/>standards · preferences")]
    F --> G["PR reviewer<br/>plain filtered retrieval"]
```

1. **Trust + Stage 1 filters:** keep only trusted humans (senior / high-volume / team) and drop zero-value noise: bots, LGTMs, commands, status replies, and AI-ghostwritten reviews. When a bot opens a thread, its comment is kept only as context for the human reply.
2. **Stage 2 Decider:** an LLM classifier reads the whole thread and keeps durable, hand-written engineering judgment. In bot threads it keeps only human pushback.
3. **Admission gate:** a per-tier quality bar, with a boost when a merged PR's code changed in response to the comment.
4. **Events:** one AgentCore event per PR × module (the package derived from file paths), sent oldest-first.
5. **AgentCore Memory:** extracts and consolidates atomic rules, never merging across modules or review tags.
6. **PR reviewer:** queries with metadata filters only. No reranking or extra model calls.

Step details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). The reasoning behind every choice is in [docs/DESIGN_LOG.md](docs/DESIGN_LOG.md).

## What's in memory

| Namespace | Holds |
| :--- | :--- |
| `/review-knowledge/repo:<owner>/<repo>/standards/` | `[RULE]` technical invariants, API contracts, bug pitfalls |
| `/review-knowledge/repo:<owner>/<repo>/preferences/` | `[PREFER]` style/process tastes and `[WAIVER]` things reviewers should not flag |

Filterable keys: `module` (absent = general rule), `review_tag` (e.g. `api-bar-raiser`), `sdk_language`, `enforcement` (`blocking` / `advisory` / `review_waiver`), `trust_tier`, `review_area`. Each record also carries approximate `source_prs`.

## How a reviewer queries it

For a new PR diff:

- **Module rules:** for each touched module, query `standards` with `module = <m>` and `sdk_language CONTAINS <lang>`.
- **General rules:** the same query with `module NOT_EXISTS`.
- **API changes:** add `review_tag = api-bar-raiser` to pull past API Bar Raiser rulings.
- **Before posting:** check drafts against `preferences` with `enforcement = review_waiver`.

Take the top 5 per query with no `min_score` floor: scores barely separate useful rules from noise, and a 0.45 floor cut PRs getting a useful rule from 75% to 12% in the backtest. Keep a small static checklist in a versioned `REVIEW_GUIDELINES.md`; `playbook --general` drafts one from memory.

## Quickstart

```bash
uv sync --extra dev

# Scrape and score locally (GITHUB_TOKEN / GH_TOKEN / `gh auth token`)
uv run pr-review-extractor scrape -c configs/harness-sdk.yaml
uv run pr-review-extractor score  -c configs/harness-sdk.yaml

# Preview without AWS calls
uv run pr-review-extractor setup-memory -c configs/harness-sdk.yaml --dry-run
uv run pr-review-extractor ingest       -c configs/harness-sdk.yaml --dry-run

# Provision, ingest, dedup
uv run pr-review-extractor setup-memory -c configs/harness-sdk.yaml --role-arn <EXECUTION_ROLE_ARN>
uv run pr-review-extractor ingest       -c configs/harness-sdk.yaml --memory-id <MEMORY_ID>
# Rebuild in place, same memory ID (deletes only this repo's records + events, then re-ingests)
uv run pr-review-extractor ingest       -c configs/harness-sdk.yaml --memory-id <MEMORY_ID> --replace
# ...or add our strategies to a memory you already have (UpdateMemory; idempotent, add --dry-run to preview)
uv run pr-review-extractor setup-memory -c configs/harness-sdk.yaml --attach-to <EXISTING_MEMORY_ID> --role-arn <EXECUTION_ROLE_ARN>
uv run pr-review-extractor dedup        -c configs/harness-sdk.yaml --memory-id <MEMORY_ID> --apply

# Query (--path derives the module from a changed file; --general = module-less rules)
uv run pr-review-extractor query "AbortController cancellation in tool callbacks" \
  -c configs/harness-sdk.yaml --memory-id <MEMORY_ID> --language typescript \
  --path strands-ts/src/tools/tool-caller.ts --min-score 0.45
```

One-shot run: `uv run pr-review-extractor run -c configs/harness-sdk.yaml --role-arn <ROLE_ARN>`. It defaults to Bedrock Haiku for Stage 2; add `--ephemeral-decider --decider-region us-west-2 --sagemaker-role-arn <ARN>` (after `uv sync --extra sagemaker`) to use a temporary Strands Decider v2 endpoint that is auto-deleted.

## More

- `iam-policy --account-id <ID>`: execution-role policy template. `decider-cleanup --endpoint <NAME>`: delete a leftover SageMaker endpoint.
- Tests and lint: `uv run pytest && uv run ruff check src tests`.
