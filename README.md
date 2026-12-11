# pr-review-extractor

Extracts **weighted historical PR review knowledge** from trusted GitHub maintainers into an **Amazon Bedrock AgentCore Memory** resource configured specifically for code-review standards, maintainer preferences, and recurring review episodes.

Designed as a historical-first one-shot pass (no streaming/webhook ingestion pipeline yet), geared immediately toward `strands-agents/harness-SDK` while remaining fully configurable for any GitHub repository.

---

## Architecture

```text
GitHub (GraphQL + REST)               Local Filtering & Dual-Axis Weighting              Bedrock AgentCore Memory
───────────────────────               ─────────────────────────────────────              ────────────────────────
Historical PRs (MERGED/CLOSED)   ──▶  1. Hybrid Contributor Trust (trust.py)        ──▶  1. Control Plane (provisioner.py)
  + Inline Review Threads                • Association (OWNER/MEMBER/COLLABORATOR)         • customMemoryStrategy:
  + Review Bodies & Comments             • Merge authority (mergedBy)                        - pr_review_standards (semanticOverride)
  + CODEOWNERS & Commit Counts           • CODEOWNERS ownership                              - maintainer_preferences (userPreferenceOverride)
                                         • Log-scaled commits & reviews                      - pr_review_episodes (episodicOverride + reflection)
                                         • Bot exclusion + YAML overrides                  • Indexed metadata schema (trust_tier,
                                                                                             author_weight, handwritten_weight,
                                      2. Hand-Written Weighting (weighting.py)               combined_weight, review_area, repo)
                                         • Drops LGTM/commands/bots/templates
                                         • Penalizes pure suggestion blocks,            2. Data Plane (ingestor.py)
                                           code dumps, AI summaries, cross-PR              • Ranked PR sessions via create_event
                                           repeated boilerplate                            • ASSISTANT = PR diff/context
                                         • Boosts reasoned prose, inline code              • USER = trusted maintainer feedback
                                           reviews, CHANGES_REQUESTED,                       annotated with trust & weight headers
                                           CODEOWNER path matches & discussions            • Idempotent clientToken per session chunk
```

### Why the AgentCore Memory Configuration Fits Code Reviews

1. **Three Complementary Custom Strategies** (with domain-tuned extraction, consolidation, and reflection prompts):
   - **`pr_review_standards`** (`/review-knowledge/{actorId}/standards/`): Extracts durable architectural invariants, API contracts, error-handling norms, and testing standards; resolves conflicts in favor of higher `AUTHOR_WEIGHT` / `TRUST_TIER` and more recent reviews.
   - **`maintainer_preferences`** (`/review-knowledge/{actorId}/preferences/`): Maps trusted maintainer feedback to the `USER` role so AgentCore's preference strategy natively captures how top maintainers expect code to be structured, named, tested, and scoped.
   - **`pr_review_episodes`** (`/review-knowledge/{actorId}/episodes/{sessionId}/` + `/review-knowledge/{actorId}/reflections/`): Captures concrete historical bugs/design critiques and reflects across PRs to synthesize recurring failure modes.
2. **Typed, Indexed Metadata Schema (`indexedKeys` + `memoryRecordSchema`)**:
   - Indexes `combined_weight`, `author_weight`, `handwritten_weight`, `trust_tier`, `review_area`, and `repo` directly on extracted long-term memory records, enabling filtered retrieval (`combined_weight >= 0.7`, `trust_tier == "core_maintainer"`, `review_area CONTAINS "error-handling"`).
3. **Repo-Scoped `actorId` (`repo:<owner>/<repo>`)**:
   - Isolates each repository cleanly under a single AgentCore Memory resource so one memory resource can even serve multiple repos if desired.

---

## Quickstart

### 1. Install

```bash
uv sync --extra dev
```

### 2. Preview the AgentCore Memory Resource (Dry Run)

```bash
uv run pr-review-extractor setup-memory -c configs/harness-sdk.yaml --dry-run
```

Need the IAM execution role for `strategy_mode: custom`? Print the minimal trust & permissions policies:

```bash
uv run pr-review-extractor iam-policy -c configs/harness-sdk.yaml --account-id 123456789012
```

### 3. Scrape & Inspect Trust + Weights Locally (No AWS Calls)

Requires either `GITHUB_TOKEN` / `GH_TOKEN` or an authenticated `gh` CLI (`gh auth login`).

```bash
# Step A: Scrape historical PRs to local JSON cache
uv run pr-review-extractor scrape -c configs/harness-sdk.yaml

# Step B: Compute contributor trust scores & hand-written feedback weights
uv run pr-review-extractor score -c configs/harness-sdk.yaml --top 15

# Step B (optional): Enable Stage-2 Strands Decider v2 on SageMaker JumpStart
# Option 1 — Ephemeral endpoint (auto-creates JumpStart endpoint, scores, and deletes on exit/Ctrl+C):
uv sync --extra sagemaker
uv run pr-review-extractor score -c configs/harness-sdk.yaml \
  --ephemeral-decider \
  --sagemaker-role-arn arn:aws:iam::<ACCOUNT_ID>:role/<SAGEMAKER_ROLE>

# Option 2 — Existing endpoint:
uv run pr-review-extractor score -c configs/harness-sdk.yaml \
  --decider-endpoint <ENDPOINT_NAME>

# Emergency manual teardown (if a process was SIGKILLed):
uv run pr-review-extractor decider-cleanup --endpoint <ENDPOINT_NAME> --region us-west-2

# Step C: Dry-run ingestion & export prepared AgentCore events JSON for inspection
uv run pr-review-extractor ingest -c configs/harness-sdk.yaml --dry-run
```

After reviewing the `Trusted Contributors` table from `score`, you can add any manual maintainer overrides under `trust.users` in `configs/harness-sdk.yaml` and re-run `score` without re-scraping GitHub!

### 4. Provision AgentCore Memory & Ingest Historical Reviews (Live AWS)

```bash
# Provision (or reuse) the AgentCore Memory resource
uv run pr-review-extractor setup-memory \
  -c configs/harness-sdk.yaml \
  --role-arn arn:aws:iam::<ACCOUNT_ID>:role/<YOUR_ROLE>

# Ingest the scored historical PR review events
uv run pr-review-extractor ingest \
  -c configs/harness-sdk.yaml \
  --memory-id <MEMORY_ID>
```

Or run the entire historical pipeline in one command:

```bash
uv run pr-review-extractor run \
  -c configs/harness-sdk.yaml \
  --role-arn arn:aws:iam::<ACCOUNT_ID>:role/<YOUR_ROLE>
```

### 5. Query Extracted Review Knowledge

```bash
uv run pr-review-extractor query \
  "error handling and async lifecycle conventions" \
  -c configs/harness-sdk.yaml \
  --memory-id <MEMORY_ID> \
  --strategy standards \
  --min-weight 0.70 \
  --trust-tier core_maintainer
```

---

## Generalizing to Another Repo

Copy `configs/generic-example.yaml` (or pass `--repo another-org/another-repo` to any command) and customize `memory.memory_name`, `memory.domain_context`, and optional `trust.users` overrides.

---

## Running Tests

```bash
uv run pytest
uv run ruff check src tests
```
