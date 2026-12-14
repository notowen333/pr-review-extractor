# System Architecture

End-to-end view of `pr-review-extractor`. The write side does all quality work: trust, filtering, classification, admission and event shaping. AgentCore Memory extracts and consolidates within deterministic partitions. The read side (the downstream PR reviewer) uses only plain native retrieval with metadata filters. See [DESIGN_LOG.md](DESIGN_LOG.md) §9 for the rationale behind each piece.

```mermaid
flowchart TB
    subgraph SRC["GitHub history"]
        GH["Merged / closed PRs<br/>threads · reviews · comments<br/>labels · CODEOWNERS · isOutdated"]
    end

    subgraph WRITE["Write side: pr-review-extractor"]
        direction TB
        T["Trust tiers<br/>senior · high_volume · team<br/>bots and agent accounts excluded"]
        S1["Stage 1: $0 filters<br/>LGTM · commands · repeated macros<br/>commit-status replies · AI ghostwriting"]
        BOT["Bot-opened threads<br/>bot comment kept as context only<br/>trusted human reply is the source"]
        S2["Stage 2: Decider<br/>full thread → generalizable? handwritten?<br/>bot threads: keep pushback only"]
        G["Admission gate per tier<br/>quality × 1.10 if merged and code changed"]
        EV["Event shaping<br/>split by PR × module · oldest first<br/>USER = maintainer · OTHER = bot context"]
    end

    subgraph AC["AgentCore Memory (namespace = repo)"]
        direction TB
        EXT["Extraction + consolidation · Sonnet<br/>partitioned by review_tag × module"]
        STD[("standards<br/>[RULE] invariants")]
        PREF[("preferences<br/>[PREFER] · [WAIVER]")]
        META["Record metadata<br/>exact: review_tag · module<br/>inferred: trust_tier · enforcement · review_area · sdk_language<br/>stored only: source_prs"]
    end

    subgraph READ["Read side: PR reviewer (plain retrieval only)"]
        direction TB
        DIFF["New PR diff"]
        QA["Stage A/B: standards<br/>module = m (per touched module)<br/>+ module NOT_EXISTS (general)<br/>sdk_language CONTAINS lang"]
        QBR["API Bar Raiser branch<br/>review_tag = api-bar-raiser"]
        QW["Pre-post judge<br/>preferences · enforcement = review_waiver"]
        OUT["Review comments"]
    end

    subgraph OPS["Lifecycle and evaluation"]
        DD["dedup sweep<br/>near-duplicates within partition"]
        BT["Temporal backtest<br/>hit rate · precision · coverage"]
        GL["REVIEW_GUIDELINES.md<br/>drafted from general rules"]
    end

    GH --> T --> S1
    S1 --> BOT
    S1 --> S2
    BOT --> S2
    S2 --> G --> EV
    EV -- "CreateEvent<br/>review_tag + module" --> EXT
    EXT --> STD
    EXT --> PREF
    STD -.- META
    PREF -.- META

    DIFF --> QA
    DIFF --> QBR
    QA --> STD
    QBR --> STD
    QA --> OUT
    QBR --> OUT
    OUT --> QW
    QW --> PREF

    DD -.-> STD
    DD -.-> PREF
    BT -.-> READ
    STD -.-> GL

    classDef src fill:#eef2ff,stroke:#6366f1,color:#1e1b4b
    classDef write fill:#ecfdf5,stroke:#10b981,color:#064e3b
    classDef mem fill:#fff7ed,stroke:#f97316,color:#7c2d12
    classDef read fill:#f0f9ff,stroke:#0ea5e9,color:#0c4a6e
    classDef ops fill:#f5f3ff,stroke:#8b5cf6,color:#3b0764
    class GH src
    class T,S1,BOT,S2,G,EV write
    class EXT,STD,PREF,META mem
    class DIFF,QA,QBR,QW,OUT read
    class DD,BT,GL ops
```

## Legend

- **Green (write side):** every quality decision happens here, before anything reaches memory.
- **Orange (memory):** AgentCore extraction and consolidation. Records never merge across different `review_tag` or `module` values.
- **Blue (read side):** metadata-filtered `retrieve_memory_records` only. No rerankers or extra model calls.
- **Purple (lifecycle and evaluation):** post-ingest dedup, the temporal backtest (planned), and the `REVIEW_GUIDELINES.md` draft built from general (module-less) rules.
