# pr-review-extractor

Extracts curated, durable PR review knowledge from trusted GitHub maintainers into an **Amazon Bedrock AgentCore Memory** resource so downstream AI code-review agents can retrieve repo-specific invariants, API Bar Raiser rulings, and anti-nitpick waivers.

Geared toward `strands-agents/harness-SDK` ([configs/harness-sdk.yaml](configs/harness-sdk.yaml)) and configurable for any GitHub repository ([configs/generic-example.yaml](configs/generic-example.yaml)). Scope: one-shot historical PR backfill (no webhook/streaming ingestion yet).

---

## System Architecture

```mermaid
flowchart LR
    GH["GitHub Historical PRs\n(MERGED/CLOSED, labels, CODEOWNERS)"] --> S1["Stage 1: Trust & $0 Filter\n(bots, AI templates, LGTM, macros)"]
    S1 --> S2["Stage 2: Decider Classifier\n(Strands Decider v2 or Haiku 4.5)"]
    S2 --> G["Write-Time Admission Gate\n(per-tier quality bar + combined_weight)"]
    G --> EV["PR Session Shaping\n(ASSISTANT=diff, USER=maintainer + review_tag)"]
    EV --> AC["AgentCore Memory\n(standards + preferences, Sonnet 4.6)"]
    AC --> Q["Downstream PR Reviewer\n(Stage A domain -> Stage B diff -> Waivers)"]
```

### 1. Ingestion & Curation Rules

- **Contributor trust ([trust.py](src/pr_review_extractor/trust.py)):** Drops bots (`*[bot]`, `*-bot`, `*-agent`, `^agent-*`, `exclude_users`) and outsiders; assigns 3 discrete buckets:
  - **`senior` (`1.00`)** — explicit `trust.senior_engineers` list.
  - **`high_volume` (`0.78`)** — active org/collaborator/CODEOWNER reviewers (`>=50` merges or `>=100` reviews).
  - **`team` (`0.65`)** — other active org members (`>=3` merges, `>=5` reviews, or `>=10` commits).
- **Stage 1 ($0 pre-filter, [weighting.py](src/pr_review_extractor/weighting.py)):** Drops draft PRs, PR self-comments (kept only as reply context inside a trusted reviewer's thread, except replies to an automated reviewer; see below), LGTM/emoji approvals, slash/bot commands, comments repeated across `>=3` PRs, commit-status replies (`"Done/Inlined/Renamed ... in <sha>"`), and AI-ghostwritten templates (`<!-- ops-week-review -->`, `prepared/written by an AI agent`, `on behalf of @`, `[<user>-ai]`, `Agent Review Recommendation`, `**Assessment**: Request Changes`, tool signatures like `Generated with Claude Code`).
- **Automated-reviewer threads:** comments from bot/excluded agent accounts are kept only as context-only turns, and a trusted human's reply to them (including the PR author's) is the source. Stage 2 keeps only substantive **pushback** against the bot (why it's wrong / intentional tradeoff) and rejects confirmations (`fixed`, `good catch`).
- **Stage 2 (Decider classifier, [decider.py](src/pr_review_extractor/decider.py)):** Evaluates the **full curated thread** (so debates include their final resolution) on 4 calibrated axes (`is_generalizable`, `is_handwritten_judgment`, `substance_level`, `knowledge_category`). Rejects ephemeral PR chatter, git/branch housekeeping (`rebase onto main`, PR description test counts), and unmarked AI-ghostwritten reviews. Caches decisions locally per provider with 100-item checkpoints.
- **Weighting & write-time admission gate ([config.py](src/pr_review_extractor/config.py), [weighting.py](src/pr_review_extractor/weighting.py)):**
  - `quality_score = 0.75 × decider + 0.25 × heuristic`, × `acted_on_boost` (`1.10`) for inline threads on **merged** PRs whose commented lines changed afterwards (GitHub `isOutdated`; `isResolved` is ignored because every thread must be resolved pre-merge).
  - `combined_weight = min(1.0, author_weight × quality_score × context_boosts × recency_decay)`, `context_boosts` cover `CHANGES_REQUESTED` (`1.20`), `CODEOWNER` match (`1.15`), inline diff (`1.10`), multi-turn thread (`1.08`), and `recency_decay` decays gently toward `0.70` (540-day half-life).
  - **Why gating happens at write time, not read time:** AgentCore Memory's `retrieve_memory_records` ranks by vector similarity + hard metadata filters (no native numeric score-boosting). Instead of bolting read-time float math onto callers, a **per-tier quality gate** on `quality_score` (`senior >= 0.67`, `high_volume >= 0.72`, `team >= 0.79`) controls what earns a seat. On the full build, ~71% of senior units that *reach* the gate pass it, but only **26% of all senior review items** are stored after Stage 1 + Stage 2 (1,009/3,836). `min_weight >= 0.30` is a safety floor that never binds under the default gates—keeping the memory compact and senior-heavy so plain native retrieval naturally favors senior guidance.
- **Event shaping & deterministic PR tags ([ingestor.py](src/pr_review_extractor/ingestor.py)):**
  - Grouped per PR **and module** (`actorId = repo:<owner>/<repo>`, `sessionId = pr-<N>[-<module>]`, capped at `15` units/PR, chunked at `18k` chars, deterministic UUIDv5 `clientToken` for idempotency), and emitted **oldest-first** so consolidation's "newer `PR_DATE` supersedes" matches arrival order.
  - **Deterministic `module`:** each reviewed file path is normalized to its package by stripping `memory.module_path_roots` and taking the first directory (`src/strands/models/*`, `strands-py/src/strands/models/*`, `strands-ts/src/models/*` → `models`). It is sent as `STRICTLY_CONSISTENT` event metadata, so records are exact-filterable and never merge across modules. Units with no file (review bodies, PR comments) carry no module and become **general rules**.
  - Role mapping: **`ASSISTANT`** = PR diff context (+ PR author replies); **`OTHER`** = automated-reviewer comment (context only); **`USER`** = trusted maintainer feedback annotated with `PR_DATE`, `REVIEW_TAG`, `DETECTED_LANGUAGES`, `TRUST_TIER`, and weights (so `userPreferenceOverride` natively models maintainer preferences).
  - `memory.priority_labels` maps GitHub PR labels (e.g. `api/needs-review`, `api/review-complete`, `breaking change` → `api-bar-raiser`; else `standard`) onto `CreateEvent.metadata["review_tag"]` for deterministic propagation.

### 2. AgentCore Memory Layout & Taxonomy ([memory_config.py](src/pr_review_extractor/memory_config.py))

Powered by `global.anthropic.claude-sonnet-4-6` using `customMemoryStrategy`:

| Strategy | Namespace | Purpose |
| :--- | :--- | :--- |
| `pr_review_standards` (`semanticOverride`) | `/review-knowledge/{actorId}/standards/` | Compact atomic `[RULE]` technical invariants, API contracts, bug/concurrency rules, cross-SDK parity. |
| `maintainer_preferences` (`userPreferenceOverride`) | `/review-knowledge/{actorId}/preferences/` | Strictly soft PR-workflow/style `[PREFER]` + explicit reviewer `[WAIVER]` exceptions (skips technical rules to avoid cross-strategy duplication). |
| `pr_review_episodes` (`episodicOverride`, opt-in) | `/review-knowledge/{actorId}/episodes/{sessionId}/` | Disabled by default (`enable_episodic_strategy: false`) to avoid per-PR episode bloat. |

- **Consolidation rules:** Strictly one narrow topic per record (no broad umbrella/grab-bag merges across unrelated subsystems). On contradiction, supersede the losing rule: newer `PR_DATE` wins unless overriding an older `senior` rule, which requires a newer `senior`/`high_volume` decision or explicit reversal.
- **Indexed metadata (`indexedKeys` + `memoryRecordSchema`; 6 of AgentCore's 10 indexed slots, which can never be removed):**
  - `review_tag` (`STRING`, `STRICTLY_CONSISTENT`) — deterministic tag from `priority_labels` (e.g., `api-bar-raiser` vs `standard`).
  - `module` (`STRING`, `STRICTLY_CONSISTENT`) — deterministic package derived from the reviewed file path; absent = general rule.
  - `review_area` (`STRINGLIST`, max 3) — 6 orthogonal domains: `correctness`, `design-api`, `security-reliability`, `performance`, `testing`, `maintainability` *(grounded in Google Eng-Practices, Bacchelli & Bird ICSE 2013, CodeRabbit, Qodo, Greptile)*.
  - `enforcement` (`STRING`) — `blocking` (`[RULE]`), `advisory` (`[PREFER]`), or `review_waiver` (`[WAIVER]`, strictly things reviewers should NOT flag—never coding prohibitions).
  - `sdk_language` (`STRINGLIST`) — language-specific rules tag ONLY their language (`["rust"]`); general/cross-SDK rules tag ALL `repo_languages` (`["python", "typescript", "rust"]`) so a single `CONTAINS` filter gives language-relevant + cross-SDK hits with zero polyglot bleed.
  - `trust_tier` (`senior | high_volume | team`).
  - `source_prs` (`STRINGLIST`, **not indexed**) — approximate provenance (≤ 5 PR numbers, LLM-inferred, re-inferred on consolidation) for citations and human review.
  - Weight floats are **not** stored on records: they gate admission at ingestion and appear in event headers only. `repo` is not a key because the namespace already isolates by repo.

---

## Consumer Query Contract (Downstream PR Review Agent)

Working backwards from a new PR diff, callers do **plain native `retrieve_memory_records`** (no `trust_tier` or custom weight-boosting math required):

1. **Stage A — Domain/subsystem lookup (`standards`):**
   - Synthesize 1 concise phrase (8–18 words) describing the subsystem and behavior being changed. **Do NOT include generic meta-words** like *"engineering principles"*, *"architecture invariants"*, or *"cross-SDK consistency"* (those cause broad design rules to false-match unrelated PRs).
   - Filter: `namespace = /review-knowledge/repo:<owner>/<repo>/standards/`, `sdk_language CONTAINS <pr_lang>`, `min_score >= 0.45`, `topK = 5`.
   - Scope: one query per touched module (`module EQUALS_TO <m>`, derived from diff paths with the same `module_for_path` + `module_path_roots`) plus one `module NOT_EXISTS` query for general rules. Filters are AND-only, so modules can't be OR'd in one call.
2. **Stage B — Diff-specific pitfalls (`standards`):**
   - Synthesize 1–2 concise queries targeting concrete symbols, concurrency/cancellation/error paths, or schema/wire-format edge cases in the diff.
   - Filter: same `standards` namespace + `sdk_language CONTAINS <pr_lang>`, `min_score >= 0.45`, deduped by `memoryRecordId`.
3. **API Bar Raiser branch (when the PR carries `api/needs-review` or modifies public API):**
   - Run an additional `standards` lookup with **`review_tag EQUALS_TO "api-bar-raiser"`** (+ `sdk_language`) to pull exclusively past API Bar Raiser rulings without mixing in internal refactor rules.
4. **Call 3 — Post-review Judge (`preferences` waivers):**
   - Before posting draft comments, query `namespace = .../preferences/` with `enforcement EQUALS_TO "review_waiver"`, `sdk_language CONTAINS <pr_lang>`, `min_score >= 0.42` to suppress known intentional tradeoffs and anti-nitpick exceptions.

*(Note: Keep any small static ~15–25 rule repo-wide checklist in a versioned `REVIEW_GUIDELINES.md` rather than dumping `list_memory_records`—AC Memory is optimized for targeted semantic retrieval, not global corpus ranking. `playbook --general` lists the module-less records as a starting draft for that file.)*

---

## Quickstart & CLI Reference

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

### Full End-to-End One-Shot Run

```bash
# Default (Bedrock Claude Haiku 4.5 Stage-2, 0s cold start)
uv run pr-review-extractor run -c configs/harness-sdk.yaml --role-arn <MEMORY_ROLE_ARN>

# Production pass with ephemeral SageMaker Strands Decider v2 (auto-deletes endpoint on exit)
uv sync --extra sagemaker
uv run pr-review-extractor run -c configs/harness-sdk.yaml \
  --role-arn <MEMORY_ROLE_ARN> \
  --ephemeral-decider --decider-region us-west-2 \
  --sagemaker-role-arn <SAGEMAKER_ROLE_ARN>
```

### Querying AgentCore Memory via CLI

```bash
# Stage A/B: change-specific lookup filtered to TypeScript (+ cross-SDK rules), scoped to the touched module
uv run pr-review-extractor query "AbortController cancellation in direct tool call generator" \
  -c configs/harness-sdk.yaml --memory-id <ID> --language typescript --min-score 0.45 \
  --path strands-ts/src/tools/tool-caller.ts

# General (module-less) rules for the same PR
uv run pr-review-extractor query "AbortController cancellation in direct tool call generator" \
  -c configs/harness-sdk.yaml --memory-id <ID> --language typescript --min-score 0.45 --general

# API Bar Raiser branch: past API-BR rulings only
uv run pr-review-extractor query "public AgentResult structured output typing" \
  -c configs/harness-sdk.yaml --memory-id <ID> --language python --review-tag api-bar-raiser --min-score 0.45

# Call 3: post-review judge waiver check
uv run pr-review-extractor query "abstract helper into base class" \
  -c configs/harness-sdk.yaml --memory-id <ID> --strategy preferences --enforcement review_waiver --language python --min-score 0.42
```

### Other Commands, Docs & Tests

- **Post-ingest dedup:** `uv run pr-review-extractor dedup -c configs/harness-sdk.yaml --memory-id <ID>` (dry-run report; add `--apply` to delete). Removes exact/near-duplicates within a module/review_tag partition; contradictions are left alone (see DESIGN_LOG §9).
- **Stage-2 overrides:** `--no-decider` (offline heuristics), `--decider-provider bedrock|sagemaker`, `--decider-endpoint <NAME>`, `decider-cleanup --endpoint <NAME> --region <REGION>`.
- **IAM policy template:** `uv run pr-review-extractor iam-policy -c configs/harness-sdk.yaml --account-id <ACCOUNT_ID>`.
- **Empirical benchmarks & decision log:** See [docs/DESIGN_LOG.md](docs/DESIGN_LOG.md) for all experiment runs, corpus metrics, SageMaker capacity notes, and design justifications.
- **Taxonomy references:** [Google Code Reviewer's Guide](https://google.github.io/eng-practices/review/reviewer/looking-for.html) · [Bacchelli & Bird (ICSE 2013)](https://www.microsoft.com/en-us/research/publication/expectations-outcomes-and-challenges-of-modern-code-review/) · [CodeRabbit](https://docs.coderabbit.ai/reference/review-commands) · [Qodo Merge](https://qodo-merge-docs.qodo.ai/) · [Greptile](https://www.greptile.com/docs/code-review-bot/configuration).
- **Tests & lint:** `uv run pytest && uv run ruff check src tests`.
