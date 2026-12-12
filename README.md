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
- **Weighting & write-time admission gate:** `combined_weight = author_weight × handwritten_score × boosts` (`CHANGES_REQUESTED`, inline diff, `CODEOWNER` path match, multi-turn thread, mild recency decay). Author tier controls **what earns a seat in memory** via a per-tier quality bar (`senior >= 0.67` ~top 80%, `high_volume >= 0.72` ~top half, `team >= 0.79` ~top third), plus `min_weight` (`0.30`)—so senior feedback naturally dominates plain retrieval without read-time weight hacks.
- **Event shaping & idempotency:** Grouped per PR (`actorId = repo:<owner>/<repo>`, `sessionId = pr-<N>`, capped at `15` units/PR and chunked at `18k` chars). Each turn pairs `ASSISTANT` (PR diff context) with `USER` (trusted maintainer comment + `[REVIEW_METADATA ...]` weight header) and uses a deterministic `clientToken` so re-runs don't duplicate events.
- **Memory extraction:** AgentCore's custom prompts weight `senior` / high `COMBINED_WEIGHT` feedback as authoritative, supersede older conflicting rules using `PR_DATE`, and tag records with `combined_weight`, `trust_tier`, `enforcement`, `review_area`, and `sdk_language`.

## Downstream Access Patterns

Built backwards from how an AI code reviewer uses past learnings on a new PR (see [docs/DESIGN_LOG.md](file:///Users/okapl/workplace/pr-review-extractor/docs/DESIGN_LOG.md) for empirical benchmarks and decision rationale):

- **Top-rules playbook** *(Qodo Rule Miner / `best_practices.md`)* — Pull the top N highest-conviction rules via `list_memory_records` (`playbook --language <lang> --enforcement blocking`), where senior rules naturally fill the top slots.
- **Change-specific retrieval** *(CodeRabbit / Strands agent tool)* — Plain native `retrieve_memory_records` (`query --language <lang>`, defaults to atomic `standards`) for what the raised diff touches, returning language-specific + cross-SDK rules with zero bleed from other SDKs.
- **Post-review judge** *(Qodo Judge / Greptile)* — Check draft review comments against explicit `[WAIVER]` rules (`--enforcement review_waiver`) to suppress known false-positive nits before posting.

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
# Call 1: top high-conviction playbook for a Python PR (ranked by combined_weight DESC)
uv run pr-review-extractor playbook -c configs/harness-sdk.yaml --memory-id <ID> --language python --enforcement blocking --max-records 25

# Call 2: change-specific lookup filtered to TypeScript (+ cross-SDK rules; defaults to atomic standards)
uv run pr-review-extractor query "streaming cancellation" -c configs/harness-sdk.yaml --memory-id <ID> --language typescript --min-score 0.45

# Call 3: judge check against explicit reviewer waivers
uv run pr-review-extractor query "abstract helper into base class" -c configs/harness-sdk.yaml --memory-id <ID> --strategy preferences --enforcement review_waiver --language python
```

### AgentCore Memory Layout & Taxonomy

- **Strategies (`customMemoryStrategy`):**
  - `pr_review_standards` (`semanticOverride`) → `/review-knowledge/{actorId}/standards/`
  - `maintainer_preferences` (`userPreferenceOverride`, maintainer mapped to `USER`) → `/review-knowledge/{actorId}/preferences/`
  - `pr_review_episodes` (`episodicOverride`, opt-in via `enable_episodic_strategy: true`) → `/review-knowledge/{actorId}/episodes/{sessionId}/` + `/reflections/`
- **Indexed metadata (`indexedKeys`):** `combined_weight`, `author_weight`, `handwritten_weight`, `trust_tier`, `enforcement`, `review_area`, `sdk_language`, `repo`.
- **Why this taxonomy (`review_area` × `enforcement` × `sdk_language`):**
  - **`review_area` (6 orthogonal buckets):** `correctness`, `design-api`, `security-reliability`, `performance`, `testing`, `maintainability`. Adapted from **CodeRabbit**, **Qodo**, **Google Engineering Practices**, and **Bacchelli & Bird (ICSE 2013)**.
  - **`enforcement` (`blocking` | `advisory` | `review_waiver`):** Separates *what area* from *how strict*, following **Google's** *Blocking vs. Nit* triage, **Greptile's** severity & noise suppression, and **Qodo's** post-review judge pattern.
  - **`sdk_language` (`STRINGLIST`):** Language-specific rules tag only their language; general/cross-SDK rules tag all `repo_languages` so a single `CONTAINS` filter returns language-relevant + cross-SDK rules with zero polyglot bleed.
  - **References:** [Design Log](docs/DESIGN_LOG.md) · [Google Code Reviewer's Guide](https://google.github.io/eng-practices/review/reviewer/looking-for.html) · [Bacchelli & Bird (ICSE 2013)](https://www.microsoft.com/en-us/research/publication/expectations-outcomes-and-challenges-of-modern-code-review/) · [CodeRabbit](https://docs.coderabbit.ai/reference/review-commands) · [Qodo Merge](https://qodo-merge-docs.qodo.ai/) · [Greptile](https://www.greptile.com/docs/code-review-bot/configuration)
- **IAM policy template:** `uv run pr-review-extractor iam-policy -c configs/harness-sdk.yaml --account-id <ACCOUNT_ID>`.

### Trust & Weighting Signals

- **Author trust (`trust.py`):** drops bots/AI reviewers and assigns 3 discrete buckets: `senior` (`1.00`, configured in `trust.senior_engineers`), `high_volume` (`0.78`), and `team` (`0.65`), plus optional per-user overrides under `trust.users`.
- **Hand-written score (`weighting.py`):** scores human prose depth, rationale keywords, and inline code refs; penalizes pure ```` ```suggestion ```` blocks, code dumps, AI templates, and cross-PR repeated macros.
- **Combined weight:** `author_weight × handwritten_score` × context boosts (`CHANGES_REQUESTED`, inline diff thread, `CODEOWNER` file match, multi-turn thread, recency decay).

### Other Repos & Tests

- Copy `configs/generic-example.yaml` (or pass `--repo owner/repo`).
- Tests & lint: `uv run pytest && uv run ruff check src tests`.
