"""Domain-tuned Amazon Bedrock AgentCore Memory configuration for PR review knowledge."""

from __future__ import annotations

from typing import Any

from pr_review_extractor.config import AgentCoreMemoryConfig

# Six orthogonal review areas grounded in CodeRabbit, Qodo, Greptile, and Google Eng-Practices
REVIEW_AREA_VALUES: list[str] = [
    "correctness",
    "design-api",
    "security-reliability",
    "performance",
    "testing",
    "maintainability",
]

TRUST_TIER_VALUES: list[str] = [
    "senior_engineer",
    "core_maintainer",
    "maintainer",
    "trusted_contributor",
]

# Orthogonal enforcement/severity axis (Google Blocking vs Nit, Greptile P0-P2 / noise suppression)
ENFORCEMENT_VALUES: list[str] = [
    "blocking",
    "advisory",
    "do_not_nitpick",
]


def _semantic_extraction_prompt(domain_context: str) -> str:
    return (
        f"Domain context: {domain_context}\n"
        "You are extracting a compact, high-signal playbook of HARD technical engineering standards, "
        "architectural invariants, API contracts, error-handling rules, concurrency/bug-prevention rules, "
        "and cross-SDK correctness invariants from historical PR reviews.\n"
        "Weighting & authority rules:\n"
        "1. Every review is annotated with TRUST_TIER (senior_engineer > core_maintainer > maintainer > trusted_contributor), "
        "AUTHOR_WEIGHT (0.0-1.0), HANDWRITTEN_SCORE (0.0-1.0), and COMBINED_WEIGHT (0.0-1.0).\n"
        "2. Treat high-weight, hand-written feedback from senior_engineer, core_maintainer, or CODEOWNER reviewers "
        "(COMBINED_WEIGHT >= 0.70) as authoritative repository rules.\n"
        "3. In multi-turn debate threads, extract ONLY the final agreed decision or resolved invariant—"
        "never emit separate contradictory rules for intermediate questions or rejected proposals.\n"
        "4. Ignore ephemeral PR-specific trivia (one-off variable typos, merge conflicts, transient CI noise) "
        "and leave soft style/process tastes or anti-nitpick waivers to the preference strategy.\n"
        "Output format (strict & compact so the full playbook fits cleanly in a review prompt):\n"
        "- Emit 1 concise record per distinct rule using: "
        "'[RULE] <clear imperative rule>. When: <trigger/scope>. Why: <concise rationale>.'\n"
        "- Target <= 40 words per record; do not pad with PR narrative or generic software platitudes."
    )


def _semantic_consolidation_prompt() -> str:
    return (
        "Consolidate extracted PR review standards into a tight, non-redundant repository playbook "
        "(aiming for crisp, atomic rules rather than verbose paragraphs).\n"
        "Consolidation & conflict rules:\n"
        "1. Aggressively merge overlapping rules into one canonical '[RULE] ... When: ... Why: ...' entry, "
        "preserving important exceptions.\n"
        "2. Prune narrow, low-weight one-offs that do not generalize across PRs.\n"
        "3. On conflict, prefer guidance backed by higher TRUST_TIER / AUTHOR_WEIGHT "
        "(senior_engineer > core_maintainer > maintainer > trusted_contributor) and higher HANDWRITTEN_SCORE; "
        "break equal-authority ties in favor of the more recent review."
    )


def _preference_extraction_prompt(domain_context: str) -> str:
    return (
        f"Domain context: {domain_context}\n"
        "Extract TWO kinds of recurring maintainer review signals from USER (trusted reviewer) messages, "
        "WITHOUT duplicating hard bug/concurrency invariants already covered by technical standards:\n"
        "A) Style, process & ergonomics preferences ('[PREFER]'): idiomatic naming/typing tastes, "
        "PR scoping/title/description conventions, documentation habits, and testing style expectations.\n"
        "B) Anti-nitpick / intentional-exception rules ('[DO_NOT_NITPICK]'): things maintainers explicitly "
        "waive, accept as intentional tradeoffs, deem out-of-scope, or ask reviewers NOT to over-abstract "
        "or nitpick (critical for suppressing false-positive AI review comments).\n"
        "Weighting & format rules:\n"
        "1. Prioritize hand-written prose (high HANDWRITTEN_SCORE) from senior_engineer / core_maintainer / maintainer reviewers.\n"
        "2. In multi-turn debates, capture only the final resolved maintainer stance—not opening questions.\n"
        "3. Keep each record compact (<= 40 words): "
        "'[PREFER] <preference>. Context: <when>. Why: <reason>.' OR "
        "'[DO_NOT_NITPICK] <what to leave alone>. Context: <when>. Why: <intentional tradeoff>.'\n"
        "4. Never extract generic truisms ('write clean code')."
    )


def _preference_consolidation_prompt() -> str:
    return (
        "Consolidate maintainer preferences and anti-nitpick exceptions into a crisp, prompt-ready set.\n"
        "1. Merge duplicate '[PREFER]' and '[DO_NOT_NITPICK]' entries; keep each record <= 40 words.\n"
        "2. Elevate patterns reinforced across multiple PRs or stated by core_maintainers.\n"
        "3. Resolve conflicts in favor of higher AUTHOR_WEIGHT / TRUST_TIER and more recent reviews, "
        "explicitly preserving '[DO_NOT_NITPICK]' exceptions so downstream review judges suppress noise."
    )


def _episodic_extraction_prompt(domain_context: str) -> str:
    return (
        f"Domain context: {domain_context}\n"
        "Capture high-signal code review episodes where a trusted maintainer caught a meaningful bug, "
        "subtle edge case, API design flaw, regression risk, or architectural mismatch.\n"
        "Include: (a) what kind of change was proposed, (b) what the maintainer flagged and why "
        "(prioritizing high COMBINED_WEIGHT and hand-written rationale), and (c) the intended fix or design resolution."
    )


def _episodic_consolidation_prompt() -> str:
    return (
        "Group related review threads from the same PR session into cohesive code-review episodes. "
        "Preserve the weight/authority context of the reviewing maintainer and avoid losing technical specifics."
    )


def _episodic_reflection_prompt() -> str:
    return (
        "Reflect across historical PR review episodes to synthesize recurring failure modes, "
        "high-leverage review checklists, and subtle traps in this repository. "
        "Give highest prominence to patterns repeatedly flagged by core_maintainers with hand-written feedback."
    )


def build_indexed_keys() -> list[dict[str, str]]:
    """Return typed metadata keys indexed on the AgentCore Memory resource for filtered retrieval."""
    return [
        {"key": "repo", "type": "STRING"},
        {"key": "trust_tier", "type": "STRING"},
        {"key": "enforcement", "type": "STRING"},
        {"key": "author_weight", "type": "NUMBER"},
        {"key": "handwritten_weight", "type": "NUMBER"},
        {"key": "combined_weight", "type": "NUMBER"},
        {"key": "review_area", "type": "STRINGLIST"},
    ]


def build_memory_record_schema() -> dict[str, Any]:
    """Return metadataSchema so AgentCore propagates/infers trust and weight attributes onto records."""
    return {
        "metadataSchema": [
            {
                "key": "repo",
                "type": "STRING",
                "extractionType": "STRICTLY_CONSISTENT",
            },
            {
                "key": "trust_tier",
                "type": "STRING",
                "extractionType": "LLM_INFERRED",
                "extractionConfig": {
                    "llmExtractionConfig": {
                        "definition": "Highest trust tier of the maintainer(s) backing this memory record.",
                        "llmExtractionInstruction": (
                            "Select the highest TRUST_TIER explicitly cited in the source review feedback."
                        ),
                        "validation": {
                            "stringValidation": {"allowedValues": TRUST_TIER_VALUES}
                        },
                    }
                },
            },
            {
                "key": "enforcement",
                "type": "STRING",
                "extractionType": "LLM_INFERRED",
                "extractionConfig": {
                    "llmExtractionConfig": {
                        "definition": (
                            "Enforcement severity: 'blocking' for hard standards/invariants to enforce, "
                            "'advisory' for positive maintainer style/process preferences, or "
                            "'do_not_nitpick' for explicit maintainer waivers and intentional tradeoffs."
                        ),
                        "llmExtractionInstruction": (
                            "Classify as 'blocking' for '[RULE]' standards, 'advisory' for '[PREFER]' "
                            "maintainer preferences, or 'do_not_nitpick' for '[DO_NOT_NITPICK]' waivers."
                        ),
                        "validation": {
                            "stringValidation": {"allowedValues": ENFORCEMENT_VALUES}
                        },
                    }
                },
            },
            {
                "key": "author_weight",
                "type": "NUMBER",
                "extractionType": "LLM_INFERRED",
                "extractionConfig": {
                    "llmExtractionConfig": {
                        "definition": "Author trust authority score in [0.0, 1.0] from the backing review.",
                        "llmExtractionInstruction": (
                            "Extract the numeric AUTHOR_WEIGHT (0.0 to 1.0) of the highest-authority reviewer "
                            "supporting this extracted memory."
                        ),
                        "validation": {
                            "numberValidation": {"minValue": 0.0, "maxValue": 1.0}
                        },
                    }
                },
            },
            {
                "key": "handwritten_weight",
                "type": "NUMBER",
                "extractionType": "LLM_INFERRED",
                "extractionConfig": {
                    "llmExtractionConfig": {
                        "definition": "Hand-written feedback quality score in [0.0, 1.0] from the backing review.",
                        "llmExtractionInstruction": (
                            "Extract the numeric HANDWRITTEN_SCORE (0.0 to 1.0) from the backing review annotations."
                        ),
                        "validation": {
                            "numberValidation": {"minValue": 0.0, "maxValue": 1.0}
                        },
                    }
                },
            },
            {
                "key": "combined_weight",
                "type": "NUMBER",
                "extractionType": "LLM_INFERRED",
                "extractionConfig": {
                    "llmExtractionConfig": {
                        "definition": "Overall combined weight (author x handwritten x review context) in [0.0, 1.0].",
                        "llmExtractionInstruction": (
                            "Extract the numeric COMBINED_WEIGHT (0.0 to 1.0) from the backing review annotations; "
                            "when consolidating multiple reviews, take the maximum supporting COMBINED_WEIGHT."
                        ),
                        "validation": {
                            "numberValidation": {"minValue": 0.0, "maxValue": 1.0}
                        },
                    }
                },
            },
            {
                "key": "review_area",
                "type": "STRINGLIST",
                "extractionType": "LLM_INFERRED",
                "extractionConfig": {
                    "llmExtractionConfig": {
                        "definition": "Engineering review domains applicable to this memory record.",
                        "llmExtractionInstruction": (
                            "Assign 1 to 3 relevant review areas from the allowed values."
                        ),
                        "validation": {
                            "stringListValidation": {
                                "allowedValues": REVIEW_AREA_VALUES,
                                "maxItems": 3,
                            }
                        },
                    }
                },
            },
        ]
    }


def _record_expiry_block(cfg: AgentCoreMemoryConfig) -> dict[str, Any] | None:
    if cfg.record_expiry_days is None:
        return None
    # recordExpirySpecification is a tagged union: set only recordExpiryDurationDays
    return {"recordExpiryDurationDays": cfg.record_expiry_days}


def build_memory_strategies(cfg: AgentCoreMemoryConfig) -> list[dict[str, Any]]:
    """Construct domain-tuned memoryStrategies for CreateMemory."""
    prefix = cfg.namespace_prefix.rstrip("/")
    record_schema = build_memory_record_schema() if cfg.enable_metadata_schema else None
    expiry = _record_expiry_block(cfg)

    strategies: list[dict[str, Any]] = []

    if cfg.strategy_mode == "custom":
        if cfg.enable_semantic_strategy:
            strat: dict[str, Any] = {
                "name": "pr_review_standards",
                "description": (
                    "Extracts and consolidates authoritative codebase standards, architectural invariants, "
                    "and API rules weighted by maintainer trust and hand-written rationale."
                ),
                "namespaceTemplates": [f"{prefix}/{{actorId}}/standards/"],
                "configuration": {
                    "semanticOverride": {
                        "extraction": {
                            "appendToPrompt": _semantic_extraction_prompt(cfg.domain_context),
                            "modelId": cfg.extraction_model_id,
                        },
                        "consolidation": {
                            "appendToPrompt": _semantic_consolidation_prompt(),
                            "modelId": cfg.consolidation_model_id,
                        },
                    }
                },
            }
            if record_schema:
                strat["memoryRecordSchema"] = record_schema
            if expiry:
                strat["recordExpirySpecification"] = expiry
            strategies.append({"customMemoryStrategy": strat})

        if cfg.enable_preference_strategy:
            strat = {
                "name": "maintainer_preferences",
                "description": (
                    "Captures recurring top-maintainer code style, API design, testing, and PR scoping "
                    "preferences from hand-written review feedback."
                ),
                "namespaceTemplates": [f"{prefix}/{{actorId}}/preferences/"],
                "configuration": {
                    "userPreferenceOverride": {
                        "extraction": {
                            "appendToPrompt": _preference_extraction_prompt(cfg.domain_context),
                            "modelId": cfg.extraction_model_id,
                        },
                        "consolidation": {
                            "appendToPrompt": _preference_consolidation_prompt(),
                            "modelId": cfg.consolidation_model_id,
                        },
                    }
                },
            }
            if record_schema:
                strat["memoryRecordSchema"] = record_schema
            if expiry:
                strat["recordExpirySpecification"] = expiry
            strategies.append({"customMemoryStrategy": strat})

        if cfg.enable_episodic_strategy:
            reflection_cfg: dict[str, Any] = {
                "appendToPrompt": _episodic_reflection_prompt(),
                "modelId": cfg.reflection_model_id,
                "namespaceTemplates": [f"{prefix}/{{actorId}}/reflections/"],
            }
            if record_schema:
                reflection_cfg["memoryRecordSchema"] = record_schema
            strat = {
                "name": "pr_review_episodes",
                "description": (
                    "Records concrete historical PR review episodes and synthesizes cross-PR reflections "
                    "on recurring failure modes caught by trusted maintainers."
                ),
                "namespaceTemplates": [f"{prefix}/{{actorId}}/episodes/{{sessionId}}/"],
                "configuration": {
                    "episodicOverride": {
                        "extraction": {
                            "appendToPrompt": _episodic_extraction_prompt(cfg.domain_context),
                            "modelId": cfg.extraction_model_id,
                        },
                        "consolidation": {
                            "appendToPrompt": _episodic_consolidation_prompt(),
                            "modelId": cfg.consolidation_model_id,
                        },
                        "reflection": reflection_cfg,
                    }
                },
            }
            if record_schema:
                strat["memoryRecordSchema"] = record_schema
            if expiry:
                strat["recordExpirySpecification"] = expiry
            strategies.append({"customMemoryStrategy": strat})
    else:
        # Built-in strategy mode (requires no memoryExecutionRoleArn)
        if cfg.enable_semantic_strategy:
            strat = {
                "name": "pr_review_standards",
                "description": "Codebase standards and technical invariants from PR reviews.",
                "namespaceTemplates": [f"{prefix}/{{actorId}}/standards/"],
            }
            if record_schema:
                strat["memoryRecordSchema"] = record_schema
            if expiry:
                strat["recordExpirySpecification"] = expiry
            strategies.append({"semanticMemoryStrategy": strat})

        if cfg.enable_preference_strategy:
            strat = {
                "name": "maintainer_preferences",
                "description": "Maintainer coding and review preferences from PR reviews.",
                "namespaceTemplates": [f"{prefix}/{{actorId}}/preferences/"],
            }
            if record_schema:
                strat["memoryRecordSchema"] = record_schema
            if expiry:
                strat["recordExpirySpecification"] = expiry
            strategies.append({"userPreferenceMemoryStrategy": strat})

        if cfg.enable_episodic_strategy:
            reflection_builtin: dict[str, Any] = {
                "namespaceTemplates": [f"{prefix}/{{actorId}}/reflections/"],
            }
            if record_schema:
                reflection_builtin["memoryRecordSchema"] = record_schema
            strat = {
                "name": "pr_review_episodes",
                "description": "Historical PR review episodes and cross-PR reflections.",
                "namespaceTemplates": [f"{prefix}/{{actorId}}/episodes/{{sessionId}}/"],
                "reflectionConfiguration": reflection_builtin,
            }
            if record_schema:
                strat["memoryRecordSchema"] = record_schema
            if expiry:
                strat["recordExpirySpecification"] = expiry
            strategies.append({"episodicMemoryStrategy": strat})

    if not strategies:
        raise ValueError("At least one memory strategy must be enabled.")
    return strategies


def build_create_memory_payload(cfg: AgentCoreMemoryConfig) -> dict[str, Any]:
    """Build the complete boto3 `bedrock-agentcore-control.create_memory` request dict."""
    if cfg.strategy_mode == "custom" and not cfg.memory_execution_role_arn:
        raise ValueError(
            "memory.memory_execution_role_arn is required when memory.strategy_mode == 'custom'. "
            "Either configure an IAM role ARN (run `pr-review-extractor iam-policy` for the template) "
            "or set memory.strategy_mode='builtin'."
        )

    payload: dict[str, Any] = {
        "name": cfg.memory_name,
        "description": cfg.description,
        "eventExpiryDuration": cfg.event_expiry_duration_days,
        "memoryStrategies": build_memory_strategies(cfg),
    }
    if cfg.memory_execution_role_arn:
        payload["memoryExecutionRoleArn"] = cfg.memory_execution_role_arn
    if cfg.encryption_key_arn:
        payload["encryptionKeyArn"] = cfg.encryption_key_arn
    if cfg.enable_metadata_schema:
        payload["indexedKeys"] = build_indexed_keys()
    if cfg.tags:
        payload["tags"] = dict(cfg.tags)
    return payload


def build_execution_role_policies(
    cfg: AgentCoreMemoryConfig,
    account_id: str = "<AWS_ACCOUNT_ID>",
) -> dict[str, Any]:
    """Return minimal IAM Trust Policy and Permissions Policy for customMemoryStrategy."""
    model_ids = sorted(
        {cfg.extraction_model_id, cfg.consolidation_model_id, cfg.reflection_model_id}
    )
    model_resources: list[str] = []
    for mid in model_ids:
        # Support both cross-region inference profiles (us.*) and foundation model IDs
        if mid.startswith(("us.", "eu.", "ap.", "global.")):
            model_resources.append(
                f"arn:aws:bedrock:*:{account_id}:inference-profile/{mid}"
            )
            base_mid = mid.split(".", 1)[1]
            model_resources.append(f"arn:aws:bedrock:*::foundation-model/{base_mid}")
        else:
            model_resources.append(f"arn:aws:bedrock:{cfg.region}::foundation-model/{mid}")

    return {
        "trust_policy": {
            "Version": "2012-10-17",
            "Statement": [
                {
                    "Effect": "Allow",
                    "Principal": {"Service": "bedrock-agentcore.amazonaws.com"},
                    "Action": "sts:AssumeRole",
                    "Condition": {
                        "StringEquals": {"aws:SourceAccount": account_id},
                        "ArnLike": {
                            "aws:SourceArn": f"arn:aws:bedrock-agentcore:{cfg.region}:{account_id}:*"
                        },
                    },
                }
            ],
        },
        "permissions_policy": {
            "Version": "2012-10-17",
            "Statement": [
                {
                    "Sid": "AllowBedrockModelInvocationForMemoryStrategies",
                    "Effect": "Allow",
                    "Action": [
                        "bedrock:InvokeModel",
                        "bedrock:InvokeModelWithResponseStream",
                    ],
                    "Resource": sorted(set(model_resources)),
                }
            ],
        },
    }
