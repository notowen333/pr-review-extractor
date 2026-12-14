# Design & Experiment Log

Living record of empirical findings, corpus benchmarks, architecture adjustments, and justifications for `pr-review-extractor` (tested primarily on `strands-agents/harness-SDK`, designed to generalize).

---

## Corpus Benchmarks Summary

| Run | Corpus | Stage-2 Classifier | Input Units → Events | Extracted AC Records | Key Takeaway |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Run 1** | 75 recent PRs (`us-west-2`) | Heuristics only | 597 → 94 → 49 (after Stage-1 fixes) → 30 events | ~66 records | Caught AI agent accounts, team-only CODEOWNERS compression, and commit-status replies. |
| **Run 2** | 75 recent PRs (`us-west-2`) | Live Strands Decider v2 (`ml.g6.xlarge`) | 86 Stage-1 → 22 kept (21s inference) | 56 records (28 std / 28 pref in `us-east-1`) | Decider cut 28 verbose noise items and rescued `#6995` (fenced-code finding). `ml.g6.xlarge` had ~30m capacity wait. |
| **Run 3** | 75 recent PRs (`us-east-1`) | Live Bedrock Claude Haiku 4.5 | 86 Stage-1 → 33 kept (11s, 0s cold start) | — | 91% recall of Strands Decider v2 (`20/22` overlap); caught AI-ghostwritten `#4395` that fooled Decider v2. |
| **Run 4** | 3 unseen open PRs (`#7068`, `#7067`, `#7065`) | Live E2E review dry-run against `us-east-1` memory | — | 56-record memory | Surfaced real line-level catches (empty `InterruptResponses` bypass, missing model fallback, MIME normalization). |
| **Run 5** | 500 recent PRs (`us-east-1`) | Live Bedrock Claude Haiku 4.5 | 3,270 → 239 kept → 102 events (1m24s) | **446 records** (~31K tokens: 278 std / 168 pref) | Exposed 4 scale issues: unfiltered playbook bloat, 41% polyglot bleed, un-superseded temporal conflicts, and `do_not_nitpick` mistagging. |
| **Run 6** | 500 recent PRs (`us-east-1`, fresh `xKCVfJCwNs`) | Live Bedrock Claude Haiku 4.5 (same 239 units, new schema) | 3,270 → 239 kept → 103 events (32s) | **480 records** (293 std / 187 pref; 0 untagged) | Verified `sdk_language` isolation (0% wrong-language bleed), 100% pure `review_waiver` (15/15), and weight-ranked senior blocking playbook. Exposed grab-bag preference merges and cross-strategy supersede split. |
| **Run 7** | 500 recent PRs (`us-east-1`, fresh `SWS8Cy51PE`) | Live Bedrock Claude Haiku 4.5 + per-tier quality gate (`0.67/0.72/0.79`) | 3,270 → **109 kept** → 64 events (20s) | **245 records** (168 std / 77 pref; 47% senior) | Preferences cut 59% (`187→77`), grab-bag merges gone, `invocation_state` tie-breaker unified across both strategies, plain native TS/Rust/Python queries returned 5/5 razor-sharp rules with 0% bleed. |
| **Full Build** | **All 3,947 PRs** (`us-east-1`, `sDgPT75rcA`) | Live **Strands Decider v2** (`ml.g6.xlarge`, `us-west-2`, 42m total, auto-deleted) | 26,177 → 7,531 Stage-1 → **1,586 kept** → **685 events** (3m31s) | Pending post-auth audit | Full production store: `64%` senior (`1,009`), `33%` high-volume (`528`), `3%` team (`49`), 0 ghostwritten leaks. |

---

## Decisions & Adjustments

### 1. Contributor Trust: Continuous 5-Signal Formula → 3 Discrete Buckets
- **What we tried:** A 5-signal weighted formula (`association`, `mergedBy`, `CODEOWNERS`, log-commits, log-reviews), later tuned with power curves (`ratio^0.55`).
- **What broke on real data:**
  - `CODEOWNERS` in `harness-SDK` lists only a GitHub team (`@org/team`), giving 0 individual matches and silently compressing everyone's weights.
  - High-authority low-volume engineers (e.g., Senior Principal Engineer `clareliguori` with 10 merges / 2 reviews, `ferdingler` with 1 commit / 2 reviews) were severely underweighted or dropped.
  - AI agent accounts (`strandly-the-agent`, `strands-agent`, `agent-of-mkmeral`) held `COLLABORATOR` + hundreds of commits and passed naive bot filters.
- **Decision:** Replaced the continuous formula with **3 discrete buckets** (`senior: 1.00`, `high_volume: 0.78`, `team: 0.65`) + explicit `trust.senior_engineers` config + `[-_]agent$` / `^agent[-_]` bot filters. Easy to audit, no magic floats.

### 2. Stage-1 Pre-Filtering vs. Stage-2 Classifier
- **Observation:** Pure regex/prose heuristics missed two opposite failure modes:
  - *Verbose noise:* scheduling chatter (`"maybe we schedule a call"`), PR handoff comments (`"sorry for the long wait, I took this over"`), and human-takeover commit status replies on agent-authored PRs (`"Inlined in c882347d2"`, `"Renamed ... in 624846d9c"`).
  - *Terse/code-heavy gold:* `#6995` (fenced code block explaining `tool_specs` retry bug) and `#2258` (1-sentence swarm vs. graph skip semantics).
  - Also, `CHANGES_REQUESTED` was `0/22` of kept units while `issue_comments` were `32%` (`7/22`) — discounting `issue_comments` (`0.8x`) hurt recall.
- **Decision:**
  - Stage 1 ($0) drops only hard noise: bots, untrusted authors, empty/LGTM/commands, cross-PR repeated macros, AI-ghostwritten templates (`<!-- ops-week-review -->`, `"prepared by an AI agent"`), and commit-status replies. Removed the `issue_comments` penalty (`0.8x → 1.0x`).
  - Stage 2 evaluates the **full curated review thread** (so multi-maintainer debates include their resolution, not just turn 1).
  - Default Stage-2 provider is **Bedrock Claude Haiku 4.5** (0s cold start, 11s per 75 PRs) for fast iteration; **SageMaker Strands Decider v2** (`huggingface-decider-strands-decider-e4b-gemma4-v2-2611`, `ml.g6.xlarge`) remains wired for the final full-repo pass.
  - **SageMaker capacity note:** `ml.g6.xlarge` is the sole JumpStart-listed instance for E2B/E4B and hit `InsufficientInstanceCapacity` in `us-east-1` (~35m retry) and ~30m allocation lag in `us-west-2` (container boot itself was only 31s once allocated). Keep a single endpoint up across batch runs via `--decider-endpoint` or use Haiku during iteration.

### 3. AgentCore Memory Strategies & Role Mapping
- **Decision:**
  - Use `customMemoryStrategy` with `semanticOverride` (`/standards/`) and `userPreferenceOverride` (`/preferences/`), powered by `global.anthropic.claude-sonnet-4-6`. Made `episodicOverride` opt-in (`false` by default) to avoid per-PR episode bloat and ~33% extra token cost.
  - Map **PR diff context → `ASSISTANT`** and **trusted maintainer feedback → `USER`** so `userPreferenceOverride` natively learns maintainer preferences rather than PR author habits.
  - Use `namespacePath` (not `namespace`) for `strategy="all"` prefix queries across `/standards/` + `/preferences/`.
  - Keep `pr_review_standards` focused on hard technical invariants and `maintainer_preferences` focused on style/process + waivers (eliminated cross-strategy duplicate hits observed in Run 1 E2E probes).
  - Instruct extraction to record only the **final resolved decision** of multi-turn debates (eliminated the `#4340` contradictory-rule bug) and generalize one-off internal PR helper names.

### 4. Managed Memory Scaling Reality & Consumer Contract (Run 5 — 500 PRs)
- **What Run 5 proved:** Managed AgentCore Memory expands ~2x from input units (`239 units → 446 records`, ~31K tokens) because consolidation only merges close per-event duplicates—it does not globally distill a corpus into "top 50 rules."
- **Consumer contract (working backwards from a new PR):**
  1. **Call 1 — Top Rules Dump (`playbook`):** `list_memory_records` filtered by `trust_tier=senior`, `enforcement=blocking`, and `sdk_language CONTAINS <pr_lang>`, **sorted client-side by `combined_weight DESC`** and capped to top 15–30 rules (~2–5K tokens).
  2. **Call 2 — Change-Specific Retrieval (`query`):** `retrieve_memory_records` scoped by `sdk_language CONTAINS <pr_lang>` to surface relevant pitfalls and rules for the raised diff.
  3. **Call 3 — Post-Review Judge (`query --enforcement review_waiver`):** Checks draft AI comments against explicit maintainer waivers before posting.

### 5. Taxonomy Reform (`review_area` × `enforcement` × `sdk_language`) + Temporal Superseding
- **Review area (`review_area`, 6 orthogonal buckets):** Replaced an overlapping 10-tag list with `correctness`, `design-api`, `security-reliability`, `performance`, `testing`, `maintainability` (grounded in Google Eng-Practices, Bacchelli & Bird ICSE 2013, CodeRabbit, Qodo, and Greptile; also respects AWS's 10-item `stringListValidation` limit).
- **Enforcement (`enforcement`):** Replaced `polarity` / `do_not_nitpick` with `blocking` | `advisory` | `review_waiver` (`[WAIVER]`). Run 5 showed `"Do not ..."` coding rules (e.g., *"Do not use `events.slice(-2)`"*) were being mistagged as `do_not_nitpick`; renaming to `review_waiver` / `[WAIVER]` with explicit negative examples separates coding prohibitions from reviewer waivers.
- **Persistent language dimension (`sdk_language`, `STRINGLIST`):** Run 5 showed 41% of records (`182/446`) are language-specific and bled across pure-TS and pure-Rust queries. File extensions now inject `DETECTED_LANGUAGES` into event headers; language-specific records tag only their language (`["python"]`) while cross-SDK/general rules tag all `repo_languages` (`["python", "typescript", "rust"]`) so a single `CONTAINS` filter gives language-accurate + cross-SDK results with zero bleed.
- **Temporal superseding (`PR_DATE`):** Run 5 had conflicting `invocation_state` rules (`share reference` vs `shallow copy`) coexisting across PRs. Stamping `PR_DATE=YYYY-MM-DD` and instructing consolidation to **replace/supersede** older reversed decisions fixes stale contradictions.

### 6. Run 6 Verification (`strands_harness_sdk_pr_reviews-xKCVfJCwNs`) & Remaining Edge Cases
- **What passed cleanly:**
  - **`sdk_language` polyglot isolation:** 100% of records (`480/480`) tagged (`193` cross-SDK, `164` Python, `75` TS, `37` Py+TS, `10` Rust, `1` Rust+TS). Pure TypeScript and pure Rust queries returned **0% wrong-language bleed**.
  - **`review_waiver` purity:** `15/15` records are genuine reviewer waivers (`"Do not block this PR on..."`, `"Do not flag..."`); 0 coding prohibitions leaked in.
  - **Weight-ranked Call 1 (`playbook`):** `senior + blocking + python` returned strictly `combined_weight DESC` (`0.99 → 0.90`) high-signal architecture invariants.
- **Two subtle edge cases surfaced:**
  1. **Grab-bag `preferences` merges:** In `maintainer_preferences`, consolidation fused multiple unrelated cross-SDK rules into 4 near-duplicate mega-records (`"Cross-SDK consistency: event loop metering, AfterToolsEvent hook alignment, streaming tool call index keying..."`, `w=0.93`) that crowded slots 1–4 of TS/Rust `strategy="all"` queries.
  2. **Cross-strategy supersede split:** On the `invocation_state` conflict, `standards` sided with the older `senior` rule (`pass by reference`) while `preferences` sided with the newer `team` rule (`2026-11-17`, `shallow copy`) because the two strategies consolidate independently and weren't given a tie-breaker priority (`newer PR_DATE` vs `higher trust_tier`).

### 7. Write-Time Per-Tier Admission Gate & Consolidation Guardrails
- **Architecture alignment (why write-time gating beats read-time weight hacks):** Neither AgentCore Memory nor Bedrock Knowledge Bases natively boosts vector search rank by a numeric `author_weight` field, and forcing downstream callers to filter `trust_tier=senior` or hack client-side `similarity × weight` math fights the native retrieval model. Moving authority weighting to **write-time admission** keeps the memory compact and senior-heavy so plain native `retrieve_memory_records(query, sdk_language)` naturally favors senior feedback.
- **Why per-tier `tier_min_quality` instead of a single `combined_weight` cutoff:** Because `author_weight` (`1.00` vs `0.65`) spans wider than Stage-2 quality scores (`0.67–0.79`), any single `combined_weight` cutoff that trims the bottom 20% of `senior` (`0.72`) drops 100% of `team` (`max 0.71`). Per-tier quality gates (`senior >= 0.67`, `high_volume >= 0.72`, `team >= 0.79`) cleanly hit **~82% senior (`49/60`)** and **~33% team (`56/168`)** (`109/239` total units across 62 PRs on the 500-PR slice).
- **Consolidation & deduplication fixes (verified in Run 7 `SWS8Cy51PE`):**
  1. Narrowed `maintainer_preferences` extraction to skip technical/API/parity rules (`187 → 77` preferences, **−59%**).
  2. Prohibited broad umbrella/grab-bag merges in both consolidation prompts (zero grab-bag blobs left; plain native TS, Rust, and Python queries returned 5/5 crisp atomic rules).
  3. Aligned both consolidation prompts on the identical supersede tie-breaker (`PR_DATE` wins unless overriding an older `senior` rule): both `standards` and `preferences` now agree cleanly on `invocation_state` (*share by reference*).
  4. Total corpus cut in half (`480 → 245` records, `47%` senior vs `34%` before), `100%` language-tagged, `11/11` pure `review_waiver`.
- **Live open-PR evaluation (4 unseen PRs against `SWS8Cy51PE`, plain native queries with no tier/weight filters):**
  - `#7051` (*auxiliary model call hook pair*): bullseye (`0.547`, `4/5` senior — lazy async generator before `BeforeAuxiliaryModelCallEvent`, `After` hook skip on cancel, `stop_loop` naming).
  - `#7040` (*TS direct tool call `cancel()`*): bullseye (`0.471` — `controller.abort()` in tool callback `finally`).
  - `#7038` & `#7069` (unseen topics in 500-PR slice): padded `top_k=5` scored `0.38–0.44` and surfaced two PR-hygiene rules (*rebase onto main*, *update PR description test counts*).
  - **Fix:** Added explicit git/PR-hygiene exclusions to Decider + extraction prompts and optional `--min-score` (`0.45` recommended) on `query`.

### 8. Two-Stage Live Reviewer Eval, Ghostwriting Hardening & Deterministic `review_tag`
- **15-PR two-stage eval + 5-PR live LLM reviewer dry-run (Sonnet 4.6 on `SWS8Cy51PE`):**
  - Removing meta-words (*"engineering principles"*, *"cross-SDK consistency"*) from Stage A queries eliminated boilerplate false matches completely.
  - Across 5 open PRs (`#7051`, `#7040`, `#7032`, `#7068`, `#7033`), LLM-synthesized Stage A + Stage B (`min_score=0.45`, no tier/weight filters) produced **2 genuine line-level catches** (`#7051` post-call cancel check in `summarize.py`; `#7040` missing `abort()` in `tool-caller.ts` `finally`) and **3 clean `PASS`es** with **0 false-positive nits**.
  - **Dropped blind `playbook` dump as a primary pattern:** Across 3,947 PRs, hundreds of senior comments score `0.90–0.99`, so "top 25 by `combined_weight`" is an arbitrary slice of verbose PR comments rather than universal repo guidelines. Static universal checklists belong in a small versioned doc; AC Memory serves targeted semantic retrieval.
- **Full-corpus ghostwriting sweep (3,947 PRs):**
  - Discovered 4 additional AI-ghostwritten patterns posted under trusted human accounts (`written by an AI agent ... on behalf of @`, `<summary>Agent Review Recommendation`, `**Assessment**: Request Changes`, and 67 `[arielnabavian-ai]` comments). Added all patterns to Stage-1 `AI_TEMPLATE_MARKERS`, excluded `arielnabavian` in `configs/harness-sdk.yaml`, and hardened Stage-2 `DECIDER_QUESTIONS` (verified 4/4 on live Strands Decider v2 calibration probe).
- **Deterministic API Bar Raiser axis (`priority_labels` → `review_tag`):**
  - `review_area=design-api` matched ~59% of all standards (too broad to isolate API Bar Raiser rulings on `api/needs-review` PRs, of which 176 historical PRs exist in `harness-SDK`).
  - Added repo-generic `memory.priority_labels` mapping GitHub labels (`api/needs-review`, `api/review-complete`, `breaking change`) → `review_tag="api-bar-raiser"` (else `"standard"`), indexed as `STRICTLY_CONSISTENT` `STRING` metadata copied deterministically from `CreateEvent.metadata` (zero LLM tagging drift). Ready for fast ~5-min re-ingest from the cached Strands Decider v2 scores ($0 SageMaker).
