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
    "senior",
    "high_volume",
    "team",
]

# Orthogonal enforcement/severity axis (Google Blocking vs Nit, Greptile P0-P2 / noise suppression)
ENFORCEMENT_VALUES: list[str] = [
    "blocking",
    "advisory",
    "review_waiver",
]

DEFAULT_LANGUAGE_VALUES: list[str] = [
    "python",
    "typescript",
    "rust",
    "go",
    "java",
    "cross-sdk",
]


def _semantic_extraction_prompt(domain_context: str, repo_languages: list[str]) -> str:
    langs_str = ", ".join(repo_languages)
    return (
        f"Domain context: {domain_context}\n"
        "You are extracting a compact, high-signal playbook of HARD technical engineering standards, "
        "architectural invariants, API contracts, error-handling rules, concurrency/bug-prevention rules, "
        "and cross-SDK correctness invariants from historical PR reviews.\n"
        "Weighting, temporal & scoping rules:\n"
        "1. Every review is annotated with PR_DATE (YYYY-MM-DD), DETECTED_LANGUAGES, "
        "TRUST_TIER (senior > high_volume > team), AUTHOR_WEIGHT (0.0-1.0), "
        "HANDWRITTEN_SCORE (0.0-1.0), and COMBINED_WEIGHT (0.0-1.0).\n"
        "2. Treat high-weight, hand-written feedback from senior or high_volume reviewers "
        "(COMBINED_WEIGHT >= 0.70) as authoritative repository rules.\n"
        "3. In multi-turn debate threads, extract ONLY the final agreed decision or resolved invariant—"
        "never emit separate contradictory rules for intermediate questions or rejected proposals.\n"
        "4. Generalize one-off PR-local helper/variable names into the underlying architectural pattern "
        "unless the symbol is a stable public SDK API.\n"
        f"5. Language scoping ({langs_str}): tag sdk_language with ONLY the specific language(s) a rule "
        f"applies to; if a rule is language-agnostic or cross-SDK, tag ALL of [{langs_str}].\n"
        "6. Ignore ephemeral PR-specific trivia, git/branch housekeeping (rebasing or merging main, "
        "updating PR description test counts), and leave soft style/process tastes or review waivers "
        "to the preference strategy.\n"
        "Output format (strict & compact so the top rules fit cleanly in a review prompt):\n"
        "- Emit 1 concise record per distinct rule using: "
        "'[RULE] <clear imperative rule>. When: <trigger/scope>. Why: <concise rationale>.'\n"
        "- Target <= 40 words per record; do not pad with PR narrative or generic software platitudes."
    )


def _semantic_consolidation_prompt() -> str:
    return (
        "Consolidate extracted PR review standards into a tight, non-redundant repository playbook "
        "(aiming for crisp, atomic rules rather than verbose paragraphs).\n"
        "Consolidation & conflict rules:\n"
        "1. Merge ONLY overlapping rules on the SAME narrow topic into one canonical "
        "'[RULE] ... When: ... Why: ...' entry; NEVER lump multiple unrelated rules into a broad "
        "umbrella/grab-bag record. Preserve important exceptions and generalize one-off PR helper names.\n"
        "2. Prune narrow, low-weight one-offs that do not generalize across PRs.\n"
        "3. Conflict & superseding tie-breaker: on contradiction, REPLACE/SUPERSEDE the losing rule "
        "instead of keeping both. Newer PR_DATE supersedes older decisions when repo conventions evolve, "
        "EXCEPT an older senior-tier rule is only superseded by a newer senior/high_volume decision or "
        "an explicit post-dated PR fix that directly reverses it."
    )


def _preference_extraction_prompt(domain_context: str, repo_languages: list[str]) -> str:
    langs_str = ", ".join(repo_languages)
    return (
        f"Domain context: {domain_context}\n"
        "Extract ONLY TWO narrow kinds of maintainer signals from USER (trusted reviewer) messages, "
        "and DO NOT extract anything that is a technical standard, API/type contract, bug/concurrency/hook "
        "invariant, security rule, or cross-SDK behavioral parity rule (those belong exclusively in "
        "`pr_review_standards`—skip them completely here even if phrased as 'I prefer' or 'we should'):\n"
        "A) Reviewer waivers / anti-nitpick exceptions ('[WAIVER]', enforcement='review_waiver'): "
        "ONLY things maintainers explicitly tell REVIEWERS to leave alone, waive, or accept as an "
        "intentional tradeoff (e.g. 'don't over-abstract this', 'intentional duplication', 'don't block on X'). "
        "IMPORTANT: Do NOT tag coding prohibitions like 'Do not use X in tests' as a waiver—those are "
        "blocking/advisory rules, NOT review waivers.\n"
        "B) Soft style & PR-workflow preferences ('[PREFER]', enforcement='advisory'): purely ergonomic "
        "naming tastes, PR scoping/title/description habits, docstring/comment style, and test-organization "
        "preferences that are NOT hard technical or API invariants. If a review only discusses technical "
        "correctness, API design, or cross-SDK parity, extract ZERO preferences from it.\n"
        "Weighting, temporal & format rules:\n"
        "1. Prioritize hand-written prose (high HANDWRITTEN_SCORE) from senior and high_volume reviewers.\n"
        "2. In multi-turn debates, capture only the final resolved maintainer stance—not opening questions.\n"
        f"3. Language scoping ({langs_str}): tag sdk_language with ONLY the specific language(s) it applies "
        f"to, or ALL of [{langs_str}] if language-agnostic/cross-SDK.\n"
        "4. Keep each record compact (<= 40 words): "
        "'[PREFER] <preference>. Context: <when>. Why: <reason>.' OR "
        "'[WAIVER] <what reviewers should NOT flag>. Context: <when>. Why: <intentional tradeoff>.'\n"
        "5. Never extract generic truisms ('write clean code') or git/branch housekeeping "
        "(rebasing onto main, updating PR description test counts)."
    )


def _preference_consolidation_prompt() -> str:
    return (
        "Consolidate maintainer preferences and reviewer waivers into a crisp, atomic, prompt-ready set.\n"
        "1. Merge ONLY true duplicates of the SAME narrow topic into one '[PREFER]' or '[WAIVER]' entry "
        "(<= 40 words). NEVER combine multiple unrelated preferences or cross-SDK rules into a single "
        "broad umbrella/grab-bag record (e.g., do not bundle metering, hooks, streaming, and interrupts together).\n"
        "2. Elevate patterns reinforced across multiple PRs or stated by senior engineers.\n"
        "3. Conflict & superseding tie-breaker (identical to technical standards): on contradiction, "
        "REPLACE/SUPERSEDE the losing stance instead of keeping both. Newer PR_DATE supersedes older "
        "stances, EXCEPT an older senior-tier stance is only superseded by a newer senior/high_volume "
        "decision or an explicit post-dated PR fix that directly reverses it. Always preserve valid "
        "'[WAIVER]' entries so downstream review judges suppress false-positive nits."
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
        {"key": "review_tag", "type": "STRING"},
        {"key": "trust_tier", "type": "STRING"},
        {"key": "enforcement", "type": "STRING"},
        {"key": "author_weight", "type": "NUMBER"},
        {"key": "handwritten_weight", "type": "NUMBER"},
        {"key": "combined_weight", "type": "NUMBER"},
        {"key": "review_area", "type": "STRINGLIST"},
        {"key": "sdk_language", "type": "STRINGLIST"},
    ]


def build_memory_record_schema(repo_languages: list[str] | None = None) -> dict[str, Any]:
    """Return metadataSchema so AgentCore propagates/infers trust, weight, and language attributes."""
    allowed_langs = list(dict.fromkeys((repo_languages or DEFAULT_LANGUAGE_VALUES)[:10]))
    langs_str = ", ".join(allowed_langs)
    return {
        "metadataSchema": [
            {
                "key": "repo",
                "type": "STRING",
                "extractionType": "STRICTLY_CONSISTENT",
            },
            {
                "key": "review_tag",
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
                            "'review_waiver' ONLY for explicit waivers telling reviewers not to flag something."
                        ),
                        "llmExtractionInstruction": (
                            "Classify as 'blocking' for '[RULE]' standards, 'advisory' for '[PREFER]' "
                            "preferences, or 'review_waiver' ONLY for '[WAIVER]' exceptions telling "
                            "reviewers what NOT to nitpick. Coding rules that say 'Do not use X' are "
                            "'blocking' or 'advisory', NOT 'review_waiver'."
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
            {
                "key": "sdk_language",
                "type": "STRINGLIST",
                "extractionType": "LLM_INFERRED",
                "extractionConfig": {
                    "llmExtractionConfig": {
                        "definition": "Programming language(s)/SDK(s) this memory record applies to.",
                        "llmExtractionInstruction": (
                            "If this rule/preference is specific to one language (e.g., Python asyncio, "
                            "Rust tokio, TypeScript types), list ONLY that language. If it is general, "
                            f"language-agnostic, or cross-SDK, list ALL of [{langs_str}] so single-language "
                            "queries include it."
                        ),
                        "validation": {
                            "stringListValidation": {
                                "allowedValues": allowed_langs,
                                "maxItems": min(len(allowed_langs), 5),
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
    record_schema = (
        build_memory_record_schema(cfg.repo_languages) if cfg.enable_metadata_schema else None
    )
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
                            "appendToPrompt": _semantic_extraction_prompt(
                                cfg.domain_context,
                                cfg.repo_languages,
                            ),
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
                    "preferences plus explicit reviewer waivers from hand-written review feedback."
                ),
                "namespaceTemplates": [f"{prefix}/{{actorId}}/preferences/"],
                "configuration": {
                    "userPreferenceOverride": {
                        "extraction": {
                            "appendToPrompt": _preference_extraction_prompt(
                                cfg.domain_context,
                                cfg.repo_languages,
                            ),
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
