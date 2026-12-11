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

1. **Two Default Custom Strategies (+ Opt-In Episodic):**
   - **`pr_review_standards`** (`/review-knowledge/{actorId}/standards/`): Extracts compact, prescriptive rules (`[RULE] <rule>. When: <scope>. Why: <rationale>.`, ≤40 words) and aggressively merges/prunes one-offs during consolidation, resolving conflicts in favor of higher `AUTHOR_WEIGHT` / `TRUST_TIER` and newer reviews.
   - **`maintainer_preferences`** (`/review-knowledge/{actorId}/preferences/`): Maps trusted maintainer feedback to the `USER` role so AgentCore natively extracts both positive maintainer tastes (`[PREFER]`) and explicit anti-nitpick / intentional-exception signals (`[DO_NOT_NITPICK]`).
   - **`pr_review_episodes`** *(opt-in, `enable_episodic_strategy: false` by default)*: Optional per-PR episodes (`/episodes/{sessionId}/`) and cross-PR reflections (`/reflections/`). Kept off by default to avoid per-PR record bloat and ~33% extra extraction cost when a compact playbook is the primary goal.
2. **Typed, Indexed Metadata Schema (`indexedKeys` + `memoryRecordSchema`):**
   - Indexes `combined_weight`, `author_weight`, `handwritten_weight`, `trust_tier`, `polarity` (`ENFORCE` | `PREFER` | `DO_NOT_NITPICK`), `review_area`, and `repo` directly on extracted long-term memory records.
3. **Repo-Scoped `actorId` (`repo:<owner>/<repo>`):**
   - Keeps general learnings at the repository level rather than fragmenting by file path or individual reviewer, so one memory resource cleanly serves multiple repos while surfacing general principles by concept.

---

## Downstream Access Patterns (Working Backwards from a New PR)

Rather than passing a raw PR diff into vector search (where diff syntax and imports dilute embeddings), production AI code-review tools converge on three access patterns. The extraction prompts, namespaces, and indexed metadata here were designed specifically to support all three:

| Access Pattern | Industry Inspiration | How a Reviewing Agent Uses This Memory | How Our Extraction Fits It |
| :--- | :--- | :--- | :--- |
| **1. Prompt-Injected Playbook** | **Qodo Merge** (Rule Miner / `best_practices.md`) | On a new PR, call `list_memory_records` (e.g. `combined_weight >= 0.70`) and inject the consolidated repo playbook directly into the reviewer's system prompt — zero retrieval miss rate. | Custom prompts enforce compact ≤40-word `[RULE]` / `[PREFER]` records, aggressive deduplication, and opt-in `episodic` so the entire repo playbook stays small (~30–60 records). Use `pr-review-extractor playbook`. |
| **2. On-Demand Agentic Retrieval** | **CodeRabbit** (Living Memory) / **Strands** tool loops | Give the reviewing agent a `retrieve_review_memory(query)` tool backed by `retrieve_memory_records`. As the agent inspects the PR, it queries specific concepts (*"async cancellation"*, *"backwards compatibility"*). | Flat repo-level namespaces (`/standards/`, `/preferences/`) let general principles surface by concept regardless of file path, with `review_area` and `combined_weight` metadata filters. Use `pr-review-extractor query`. |
| **3. Post-Review Judge Filter** | **Qodo Merge** (Judge Agent) / **Greptile** (Adaptive Noise Filtering) | Generate draft review comments first, then check each draft comment against memory to suppress known false positives and verify maintainer conviction before posting. | `maintainer_preferences` explicitly extracts `[DO_NOT_NITPICK]` waivers/intentional tradeoffs and tags them with `polarity=DO_NOT_NITPICK`, so a judge pass can filter directly on `polarity` and `trust_tier`. |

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

### 5. Access Extracted Review Knowledge (Playbook, Query, or Judge)

```bash
# Pattern 1: Pull the full high-conviction review playbook via list_memory_records
uv run pr-review-extractor playbook \
  -c configs/harness-sdk.yaml \
  --memory-id <MEMORY_ID> \
  --min-weight 0.70

# Pattern 2: Semantic query for an agent tool
uv run pr-review-extractor query \
  "error handling and async lifecycle conventions" \
  -c configs/harness-sdk.yaml \
  --memory-id <MEMORY_ID> \
  --strategy standards \
  --min-weight 0.70 \
  --trust-tier core_maintainer

# Pattern 3: Post-review judge check against maintainer anti-nitpick exceptions
uv run pr-review-extractor query \
  "should we abstract this helper into a base class?" \
  -c configs/harness-sdk.yaml \
  --memory-id <MEMORY_ID> \
  --strategy preferences \
  --polarity DO_NOT_NITPICK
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
