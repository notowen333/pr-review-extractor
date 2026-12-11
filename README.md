# pr-review-extractor

Extracts historical PR review knowledge from trusted GitHub maintainers into an **Amazon Bedrock AgentCore Memory** resource. Geared toward `strands-agents/harness-SDK` (`configs/harness-sdk.yaml`) and configurable for any GitHub repo.

One-shot historical pass only (no webhook/streaming ingestion yet).

## How It Works

1. **Scrape** historical `MERGED`/`CLOSED` PRs, inline diff threads, `CODEOWNERS`, and contributor stats from GitHub (`scrape`).
2. **Filter & weight** comments by **author trust** (maintainer signals + YAML overrides) × **hand-written substance** (Stage-1 heuristics + optional Stage-2 **Strands Decider v2** on SageMaker) (`score`).
3. **Provision & ingest** into a domain-configured AgentCore Memory (`setup-memory`, `ingest`) under `actorId = repo:<owner>/<repo>`.

## Downstream Access Patterns

Built backwards from how AI code reviewers actually consume past learnings on a new PR (rather than dumping raw diffs into vector search):

- **Playbook injection** *(Qodo Rule Miner / `best_practices.md`)* — Pull the full consolidated repo playbook via `list_memory_records` (`playbook`) and inject into the reviewer prompt. Our prompts cap records at ≤40-word `[RULE]`/`[PREFER]` entries and turn `episodic` off by default so the playbook stays compact.
- **On-demand agent tool** *(CodeRabbit / Strands agent loop)* — Give the reviewing agent a `retrieve_memory_records` tool (`query`) to look up specific concepts (*"async cancellation"*, *"backwards compatibility"*) across flat repo-level `/standards/` and `/preferences/` namespaces.
- **Post-review judge** *(Qodo Judge / Greptile)* — Check draft review comments against learned waivers/exceptions before posting. Preferences explicitly extract `[DO_NOT_NITPICK]` rules indexed by `polarity` (`ENFORCE` | `PREFER` | `DO_NOT_NITPICK`) alongside `combined_weight` and `trust_tier`.

## Quickstart

```bash
uv sync --extra dev

# 1. Scrape & score locally (uses GITHUB_TOKEN / GH_TOKEN / `gh auth token`)
uv run pr-review-extractor scrape -c configs/harness-sdk.yaml
uv run pr-review-extractor score  -c configs/harness-sdk.yaml

# 2. Preview AgentCore Memory & prepared events (no AWS calls)
uv run pr-review-extractor setup-memory -c configs/harness-sdk.yaml --dry-run
uv run pr-review-extractor ingest       -c configs/harness-sdk.yaml --dry-run

# 3. Provision & ingest (live AWS)
uv run pr-review-extractor setup-memory -c configs/harness-sdk.yaml --role-arn <EXECUTION_ROLE_ARN>
uv run pr-review-extractor ingest       -c configs/harness-sdk.yaml --memory-id <MEMORY_ID>
```

Or run end-to-end: `uv run pr-review-extractor run -c configs/harness-sdk.yaml --role-arn <EXECUTION_ROLE_ARN>`.

---

## Reference Details

### Using Strands Decider v2 (Stage-2 Classifier)

Heuristics drop obvious noise for $0 (bots, untrusted authors, LGTM/commands, repeated macros); Stage-2 Strands Decider v2 catches terse high-value comments and rejects verbose PR trivia using calibrated probabilities (cached locally).

```bash
# Ephemeral JumpStart endpoint (auto-creates, scores, deletes endpoint/config/model on exit or Ctrl+C)
uv sync --extra sagemaker
uv run pr-review-extractor score -c configs/harness-sdk.yaml \
  --ephemeral-decider --sagemaker-role-arn <SAGEMAKER_ROLE_ARN>

# Or reuse an existing endpoint
uv run pr-review-extractor score -c configs/harness-sdk.yaml --decider-endpoint <ENDPOINT_NAME>

# Manual safety cleanup if a process was SIGKILLed
uv run pr-review-extractor decider-cleanup --endpoint <ENDPOINT_NAME> --region us-west-2
```

### Reading Back from AgentCore Memory

```bash
# Pattern 1: full high-conviction playbook
uv run pr-review-extractor playbook -c configs/harness-sdk.yaml --memory-id <ID> --min-weight 0.70

# Pattern 2: conceptual lookup
uv run pr-review-extractor query "async cancellation" -c configs/harness-sdk.yaml --memory-id <ID> --min-weight 0.70

# Pattern 3: judge check against anti-nitpick exceptions
uv run pr-review-extractor query "abstract helper into base class" -c configs/harness-sdk.yaml --memory-id <ID> --strategy preferences --polarity DO_NOT_NITPICK
```

### AgentCore Memory Layout

- **Strategies (`customMemoryStrategy`):**
  - `pr_review_standards` (`semanticOverride`) → `/review-knowledge/{actorId}/standards/`
  - `maintainer_preferences` (`userPreferenceOverride`, maintainer mapped to `USER`) → `/review-knowledge/{actorId}/preferences/`
  - `pr_review_episodes` (`episodicOverride`, opt-in via `enable_episodic_strategy: true`) → `/review-knowledge/{actorId}/episodes/{sessionId}/` + `/reflections/`
- **Indexed metadata (`indexedKeys`):** `combined_weight`, `author_weight`, `handwritten_weight`, `trust_tier`, `polarity`, `review_area`, `repo`.
- **IAM policy template:** `uv run pr-review-extractor iam-policy -c configs/harness-sdk.yaml --account-id <ACCOUNT_ID>`.

### Trust & Weighting Signals

- **Author trust (`trust.py`):** drops bots/AI reviewers; combines GitHub `authorAssociation`, `mergedBy` count, `CODEOWNERS`, log-scaled commits, and review activity, plus manual overrides under `trust.users`.
- **Hand-written score (`weighting.py`):** scores human prose depth, rationale keywords, and inline code refs; penalizes pure ```` ```suggestion ```` blocks, code dumps, AI templates, and cross-PR repeated macros.
- **Combined weight:** `author_weight × handwritten_score` × context boosts (`CHANGES_REQUESTED`, inline diff thread, `CODEOWNER` file match, multi-turn thread, recency decay).

### Other Repos & Tests

- Copy `configs/generic-example.yaml` (or pass `--repo owner/repo`).
- Tests & lint: `uv run pytest && uv run ruff check src tests`.
