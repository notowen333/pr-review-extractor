"""Tests for AgentCore Memory configuration validated against real botocore service models."""

from pathlib import Path

import botocore.session
import pytest
from botocore.validate import ParamValidator

from pr_review_extractor.config import AgentCoreMemoryConfig, load_config, sanitize_memory_name
from pr_review_extractor.memory_config import (
    build_create_memory_payload,
    build_execution_role_policies,
)


def _validate_create_memory_params(payload: dict) -> None:
    session = botocore.session.get_session()
    model = session.get_service_model("bedrock-agentcore-control")
    input_shape = model.operation_model("CreateMemory").input_shape
    report = ParamValidator().validate(payload, input_shape)
    assert not report.has_errors(), f"Botocore CreateMemory validation failed:\n{report.generate_report()}"


def test_custom_memory_payload_matches_botocore_schema() -> None:
    # Default config enables standards + preferences (episodic is opt-in)
    default_cfg = AgentCoreMemoryConfig(
        memory_name="strands_harness_sdk_pr_reviews",
        strategy_mode="custom",
        memory_execution_role_arn="arn:aws:iam::123456789012:role/BedrockAgentCoreMemoryRole",
        record_expiry_days=730,
    )
    default_payload = build_create_memory_payload(default_cfg)
    _validate_create_memory_params(default_payload)
    assert [s["customMemoryStrategy"]["name"] for s in default_payload["memoryStrategies"]] == [
        "pr_review_standards",
        "maintainer_preferences",
    ]
    indexed = {k["key"]: k["type"] for k in default_payload["indexedKeys"]}
    # Weight floats and `repo` are intentionally not indexed (see DESIGN_LOG section 9)
    assert "combined_weight" not in indexed and "repo" not in indexed
    assert indexed["module"] == "STRING"
    assert len(indexed) <= 10
    std_schema = default_payload["memoryStrategies"][0]["customMemoryStrategy"]["memoryRecordSchema"]
    by_key = {e["key"]: e for e in std_schema["metadataSchema"]}
    strict = [k for k, e in by_key.items() if e.get("extractionType") == "STRICTLY_CONSISTENT"]
    assert strict == ["review_tag", "module"]
    assert not any("weight" in k for k in by_key)
    assert "source_prs" in by_key and "source_prs" not in indexed
    assert indexed["review_tag"] == "STRING"
    assert indexed["trust_tier"] == "STRING"
    assert indexed["enforcement"] == "STRING"
    assert indexed["review_area"] == "STRINGLIST"
    assert indexed["sdk_language"] == "STRINGLIST"

    # Both consolidation prompts must guard against grab-bag merges and share the PR_DATE/senior tie-breaker
    for strat in default_payload["memoryStrategies"]:
        conf = strat["customMemoryStrategy"]["configuration"]
        override = conf.get("semanticOverride") or conf.get("userPreferenceOverride")
        cons_prompt = override["consolidation"]["appendToPrompt"]
        assert "umbrella/grab-bag" in cons_prompt
        assert "PR_DATE" in cons_prompt
        assert "senior" in cons_prompt
        if "userPreferenceOverride" in conf:
            ext_prompt = conf["userPreferenceOverride"]["extraction"]["appendToPrompt"]
            assert "extract ZERO preferences" in ext_prompt

    # Opt-in episodic strategy also validates cleanly
    full_cfg = default_cfg.model_copy(update={"enable_episodic_strategy": True})
    full_payload = build_create_memory_payload(full_cfg)
    _validate_create_memory_params(full_payload)
    assert [s["customMemoryStrategy"]["name"] for s in full_payload["memoryStrategies"]] == [
        "pr_review_standards",
        "maintainer_preferences",
        "pr_review_episodes",
    ]


def test_builtin_memory_payload_matches_botocore_schema() -> None:
    cfg = AgentCoreMemoryConfig(
        memory_name="generic_pr_reviews",
        strategy_mode="builtin",
        enable_episodic_strategy=True,
        enable_metadata_schema=True,
    )
    payload = build_create_memory_payload(cfg)
    _validate_create_memory_params(payload)
    assert "memoryExecutionRoleArn" not in payload
    keys = [next(iter(s.keys())) for s in payload["memoryStrategies"]]
    assert keys == ["semanticMemoryStrategy", "userPreferenceMemoryStrategy", "episodicMemoryStrategy"]


def test_custom_mode_requires_execution_role_arn() -> None:
    cfg = AgentCoreMemoryConfig(strategy_mode="custom", memory_execution_role_arn=None)
    with pytest.raises(ValueError, match="memory_execution_role_arn"):
        build_create_memory_payload(cfg)


def test_preset_yaml_configs_load_cleanly() -> None:
    root = Path(__file__).resolve().parent.parent
    harness_cfg = load_config(root / "configs" / "harness-sdk.yaml")
    assert harness_cfg.repo == "strands-agents/harness-SDK"
    assert harness_cfg.memory.memory_name == "strands_harness_sdk_pr_reviews"
    assert harness_cfg.resolved_actor_id() == "repo:strands-agents/harness-SDK"

    generic_cfg = load_config(root / "configs" / "generic-example.yaml")
    assert generic_cfg.repo == "owner/repository"


def test_iam_policy_builder_includes_inference_profile_and_foundation_model() -> None:
    cfg = AgentCoreMemoryConfig(region="us-east-1")
    policies = build_execution_role_policies(cfg, account_id="123456789012")
    trust = policies["trust_policy"]["Statement"][0]
    assert trust["Principal"]["Service"] == "bedrock-agentcore.amazonaws.com"
    resources = policies["permissions_policy"]["Statement"][0]["Resource"]
    assert any(":inference-profile/global.anthropic." in r for r in resources)
    assert any(":foundation-model/anthropic." in r for r in resources)


def test_sanitize_memory_name_produces_valid_identifier() -> None:
    name = sanitize_memory_name("strands-agents/harness-SDK")
    assert name.startswith("strands_agents_harness_SDK")
    assert len(name) <= 48
    # Validate via pydantic field validator
    AgentCoreMemoryConfig(memory_name=name)
