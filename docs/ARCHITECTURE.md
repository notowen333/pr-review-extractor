# System Architecture

```mermaid
flowchart LR
    A["GitHub PR history"] --> B["Trust + Stage 1 filters"]
    B --> C["Stage 2 Decider"]
    C --> D["Admission gate"]
    D --> E["Events<br/>PR × module, oldest first"]
    E --> F[("AgentCore Memory<br/>standards · preferences")]
    F --> G["PR reviewer<br/>plain filtered retrieval"]
```

All quality work happens before memory. The reviewer only does metadata-filtered `retrieve_memory_records`. Rationale for each step is in [DESIGN_LOG.md](DESIGN_LOG.md) §9.

| Step | What it does |
| :--- | :--- |
| **GitHub PR history** | Merged/closed PRs with review threads, review bodies, PR comments, labels, CODEOWNERS, and `isOutdated`. |
| **Trust + Stage 1 filters** | Trust tiers (`senior` / `high_volume` / `team`); drops bots, outsiders, LGTM, commands, repeated macros, commit-status replies, and AI ghostwriting. In bot-opened threads the bot comment is kept as context only. |
| **Stage 2 Decider** | Classifies the full thread: generalizable? hand-written? category. In bot threads, keeps only human pushback. |
| **Admission gate** | Per-tier quality bar; ×1.10 for merged PRs whose commented code changed afterwards. |
| **Events** | One event per PR × `module` (package derived from file paths), sent oldest-first. Roles: `USER` = maintainer, `ASSISTANT` = diff/author, `OTHER` = bot context. |
| **AgentCore Memory** | Sonnet extraction + consolidation into `standards` (`[RULE]`) and `preferences` (`[PREFER]` / `[WAIVER]`), never merging across `review_tag` or `module`. Post-ingest `dedup` removes near-duplicates. |
| **PR reviewer** | Queries per touched `module` + general rules (`module NOT_EXISTS`), `sdk_language`, `review_tag` for API Bar Raiser, and waivers before posting. |
