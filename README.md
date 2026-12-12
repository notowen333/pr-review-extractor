# pr-review-extractor

Extracts historical PR review knowledge from trusted GitHub maintainers into an **Amazon Bedrock AgentCore Memory** resource. Geared toward `strands-agents/harness-SDK` (`configs/harness-sdk.yaml`) and configurable for any GitHub repo.

One-shot historical pass only (no webhook/streaming ingestion yet).

## Ingestion Architecture & Rules

```mermaid
flowchart LR
    GH["GitHub Historical PRs\n(MERGED/CLOSED + CODEOWNERS)"] --> S1["Stage 1: Trust & $0 Filter\n(bots, untrusted, LGTM, macros)"]
    S1 --> S2["Stage 2: Decider Classifier\n(Bedrock Haiku 4.5 or Strands Decider v2)"]
    S2 --> W["Dual Weighting\n(author x handwritten x context)"]
    W --> EV["PR Session Shaping\n(ASSISTANT=diff, USER=maintainer)"]
    EV --> AC["AgentCore Memory\n(create_event -> custom strategies)"]
```

**Ingestion rules:**
- **Who gets in:** Non-bot contributors in 3 discrete buckets: **`senior` (`1.00`)** from `trust.senior_engineers`, **`high_volume` (`0.78`)** for active org/collab reviewers (`≥50` merges or `≥100` reviews), and **`team` (`0.65`)** for the rest of active org members (`≥3` merges, `≥5` reviews, or `≥10` commits). PR self-comments are never standalone units—only kept as reply context inside a trusted reviewer's thread.
- **What gets dropped:** Draft PRs, empty/LGTM/emoji approvals, slash/bot commands, comments repeated verbatim across ≥3 PRs, and—when Stage-2 Decider is off—pure ```` ```suggestion ```` blocks/code dumps/AI templates. With Stage-2 Decider on, terse comments pass Stage 1 and are kept/dropped by calibrated Decider probabilities (`generalizable`, `handwritten`, `ephemeral_noise`).
- **Weighting & cutoff:** `combined_weight = author_weight × handwritten_score × boosts` (`CHANGES_REQUESTED`, inline diff, `CODEOWNER` path match, multi-turn thread, mild recency decay). Units below `min_weight` (`0.30`) are dropped; survivors are ranked highest-weight first.
- **Event shaping & idempotency:** Grouped per PR (`actorId = repo:<owner>/<repo>`, `sessionId = pr-<N>`, capped at `15` units/PR and chunked at `18k` chars). Each turn pairs `ASSISTANT` (PR diff context) with `USER` (trusted maintainer comment + `[REVIEW_METADATA ...]` weight header) and uses a deterministic `clientToken` so re-runs don't duplicate events.
- **Memory extraction:** AgentCore's custom prompts weight `core_maintainer` / high `COMBINED_WEIGHT` feedback as authoritative, resolve conflicts by authority then recency, and tag records with `combined_weight`, `trust_tier`, `enforcement`, and `review_area`.

## Downstream Access Patterns

Built backwards from how AI code reviewers actually consume past learnings on a new PR (rather than dumping raw diffs into vector search):

- **Playbook injection** *(Qodo Rule Miner / `best_practices.md`)* — Pull the full consolidated repo playbook via `list_memory_records` (`playbook`) and inject into the reviewer prompt. Our prompts cap records at ≤40-word `[RULE]`/`[PREFER]` entries and turn `episodic` off by default so the playbook stays compact.
- **On-demand agent tool** *(CodeRabbit / Strands agent loop)* — Give the reviewing agent a `retrieve_memory_records` tool (`query`) to look up specific concepts (*"async cancellation"*, *"backwards compatibility"*) across flat repo-level `/standards/` and `/preferences/` namespaces.
- **Post-review judge** *(Qodo Judge / Greptile)* — Check draft review comments against learned waivers/exceptions before posting. Preferences explicitly extract `[DO_NOT_NITPICK]` rules indexed by `enforcement` (`blocking` | `advisory` | `do_not_nitpick`) alongside `combined_weight` and `trust_tier`.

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

### Stage-2 Decider Providers (Bedrock Haiku 4.5 vs. SageMaker Strands Decider v2)

Heuristics drop obvious noise for $0 (bots, untrusted authors, LGTM/commands, repeated macros); Stage 2 catches terse high-value comments and rejects verbose PR trivia (results are cached locally).

```bash
# Default: serverless Bedrock Claude Haiku 4.5 (0s cold start, pennies per 1,000 PRs)
uv run pr-review-extractor score -c configs/harness-sdk.yaml

# Heuristics-only (offline, no AWS calls)
uv run pr-review-extractor score -c configs/harness-sdk.yaml --no-decider

# Optional: SageMaker Strands Decider v2 (existing endpoint or ephemeral JumpStart)
uv run pr-review-extractor score -c configs/harness-sdk.yaml --decider-endpoint <ENDPOINT_NAME>
uv sync --extra sagemaker
uv run pr-review-extractor score -c configs/harness-sdk.yaml \
  --ephemeral-decider --sagemaker-role-arn <SAGEMAKER_ROLE_ARN>
uv run pr-review-extractor decider-cleanup --endpoint <ENDPOINT_NAME> --region us-east-1
```

### Reading Back from AgentCore Memory

```bash
# Pattern 1: full high-conviction playbook
uv run pr-review-extractor playbook -c configs/harness-sdk.yaml --memory-id <ID> --min-weight 0.70

# Pattern 2: conceptual lookup
uv run pr-review-extractor query "async cancellation" -c configs/harness-sdk.yaml --memory-id <ID> --min-weight 0.70

# Pattern 3: judge check against anti-nitpick exceptions
uv run pr-review-extractor query "abstract helper into base class" -c configs/harness-sdk.yaml --memory-id <ID> --strategy preferences --enforcement do_not_nitpick
```

### AgentCore Memory Layout & Taxonomy

- **Strategies (`customMemoryStrategy`):**
  - `pr_review_standards` (`semanticOverride`) → `/review-knowledge/{actorId}/standards/`
  - `maintainer_preferences` (`userPreferenceOverride`, maintainer mapped to `USER`) → `/review-knowledge/{actorId}/preferences/`
  - `pr_review_episodes` (`episodicOverride`, opt-in via `enable_episodic_strategy: true`) → `/review-knowledge/{actorId}/episodes/{sessionId}/` + `/reflections/`
- **Indexed metadata (`indexedKeys`):** `combined_weight`, `author_weight`, `handwritten_weight`, `trust_tier`, `enforcement`, `review_area`, `repo`.
- **Why this 2-axis taxonomy (`review_area` × `enforcement`):**
  - **`review_area` (6 orthogonal buckets):** `correctness`, `design-api`, `security-reliability`, `performance`, `testing`, `maintainability`. Adapted from **CodeRabbit's** 6-category taxonomy (*Functional Correctness, Security & Privacy, Performance, Stability, Data Integrity, Maintainability*), **Qodo's** core quality dimensions (*Correctness/Reliability, Security, Maintainability*), and **Google Engineering Practices** (*Functionality, Design, Complexity, Tests, Style/Docs*) + **Bacchelli & Bird's** empirical code review taxonomy (*Defects, Design, Tests, Code Improvements, Knowledge Transfer*). Keeping buckets coarse and non-overlapping avoids tag dilution at retrieval time.
  - **`enforcement` (`blocking` | `advisory` | `do_not_nitpick`):** Separates *what area* from *how strict*, following **Google's** *Blocking vs. Nit* triage, **Greptile's** P0–P2 severity & adaptive noise suppression, and **Qodo's** post-review judge pattern.
  - **References:** [Google Code Reviewer's Guide](https://google.github.io/eng-practices/review/reviewer/looking-for.html) · [Bacchelli & Bird (ICSE 2013)](https://www.microsoft.com/en-us/research/publication/expectations-outcomes-and-challenges-of-modern-code-review/) · [CodeRabbit Learnings & Taxonomy](https://docs.coderabbit.ai/reference/review-commands) · [Qodo Merge Best Practices](https://qodo-merge-docs.qodo.ai/) · [Greptile Configuration & Learning](https://www.greptile.com/docs/code-review-bot/configuration)
- **IAM policy template:** `uv run pr-review-extractor iam-policy -c configs/harness-sdk.yaml --account-id <ACCOUNT_ID>`.

### Trust & Weighting Signals

- **Author trust (`trust.py`):** drops bots/AI reviewers and assigns 3 discrete buckets: `senior` (`1.00`, configured in `trust.senior_engineers`), `high_volume` (`0.78`), and `team` (`0.65`), plus optional per-user overrides under `trust.users`.
- **Hand-written score (`weighting.py`):** scores human prose depth, rationale keywords, and inline code refs; penalizes pure ```` ```suggestion ```` blocks, code dumps, AI templates, and cross-PR repeated macros.
- **Combined weight:** `author_weight × handwritten_score` × context boosts (`CHANGES_REQUESTED`, inline diff thread, `CODEOWNER` file match, multi-turn thread, recency decay).

### Other Repos & Tests

- Copy `configs/generic-example.yaml` (or pass `--repo owner/repo`).
- Tests & lint: `uv run pytest && uv run ruff check src tests`.
