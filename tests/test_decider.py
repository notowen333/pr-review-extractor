"""Tests for Strands Decider v2 SageMaker client, ephemeral lifecycle, and Stage-2 scoring."""

import io
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from pr_review_extractor.config import DeciderConfig, ExtractorConfig
from pr_review_extractor.decider import (
    BedrockDeciderClient,
    StrandsDeciderClient,
    managed_decider_endpoint,
    parse_decider_response,
)
from pr_review_extractor.ingestor import prepare_memory_events
from pr_review_extractor.models import (
    CodeownersRule,
    GitHubUser,
    RawPullRequest,
    RawReviewComment,
    RawReviewThread,
    ScrapedRepository,
)
from pr_review_extractor.weighting import score_repository_reviews


class FakeSageMakerRuntime:
    def __init__(self, handler: Any) -> None:
        self.handler = handler
        self.calls: list[dict[str, Any]] = []

    def invoke_endpoint(self, **kwargs: Any) -> dict[str, Any]:
        payload = json.loads(kwargs["Body"].decode("utf-8"))
        self.calls.append(payload)
        resp = self.handler(payload)
        return {"Body": io.BytesIO(json.dumps(resp).encode("utf-8"))}


class FakeSageMakerControl:
    def __init__(self) -> None:
        self.deleted_endpoints: list[str] = []
        self.deleted_configs: list[str] = []
        self.deleted_models: list[str] = []

    def describe_endpoint(self, EndpointName: str) -> dict[str, Any]:
        return {"EndpointConfigName": f"{EndpointName}-cfg"}

    def describe_endpoint_config(self, EndpointConfigName: str) -> dict[str, Any]:
        return {"ProductionVariants": [{"ModelName": f"{EndpointConfigName}-model"}]}

    def delete_endpoint(self, EndpointName: str) -> None:
        self.deleted_endpoints.append(EndpointName)

    def delete_endpoint_config(self, EndpointConfigName: str) -> None:
        self.deleted_configs.append(EndpointConfigName)

    def delete_model(self, ModelName: str) -> None:
        self.deleted_models.append(ModelName)


def test_parse_decider_response_keep_and_reject_cases() -> None:
    cfg = DeciderConfig(enabled=True)

    keep_raw = {
        "model": "huggingface-decider-strands-decider-e4b-gemma4-v2-2611",
        "answers": {
            "is_generalizable": {"noul": 0.91},
            "is_handwritten_judgment": {"noul": 0.94},
            "knowledge_category": {"choice": "architectural_standard", "confidence": 0.88},
            "substance_level": {"score": 0.92},
        },
        "latency_ms": 62,
    }
    keep = parse_decider_response(keep_raw, cfg)
    assert keep.keep is True
    assert keep.knowledge_category == "architectural_standard"
    assert keep.substance_score == pytest.approx(0.92, abs=0.01)
    assert keep.combined_decider_score >= 0.90

    noise_raw = {
        "answers": {
            "is_generalizable": {"noul": 0.18},
            "is_handwritten_judgment": {"noul": 0.80},
            "knowledge_category": {"choice": "ephemeral_noise", "confidence": 0.89},
            "substance_level": {"score": 0.05},
        }
    }
    noise = parse_decider_response(noise_raw, cfg)
    assert noise.keep is False
    assert noise.rejection_reason == "decider_ephemeral_noise"


def test_decider_client_caches_results_to_disk(tmp_path: Path) -> None:
    cfg = DeciderConfig(enabled=True, endpoint_name="test-ep")
    cache_file = tmp_path / "decider_cache.json"

    runtime = FakeSageMakerRuntime(
        lambda payload: {
            "answers": {
                "is_generalizable": {"noul": 0.88},
                "is_handwritten_judgment": {"noul": 0.92},
                "knowledge_category": {"choice": "bug_or_pitfall", "confidence": 0.84},
                "substance_level": {"score": 0.80},
            }
        }
    )

    client1 = StrandsDeciderClient(cfg, "test-ep", runtime_client=runtime, cache_path=cache_file)
    res1 = client1.evaluate_batch({"u1": "Don't block the event loop."})
    assert res1["u1"].keep is True
    assert len(runtime.calls) == 1
    assert cache_file.exists()

    # Reloaded client hits cache with 0 SageMaker calls
    client2 = StrandsDeciderClient(cfg, "test-ep", runtime_client=runtime, cache_path=cache_file)
    res2 = client2.evaluate_batch({"u1": "Don't block the event loop."})
    assert res2["u1"].keep is True
    assert len(runtime.calls) == 1


def test_managed_decider_endpoint_existing_vs_ephemeral_cleanup_on_error() -> None:
    sm = FakeSageMakerControl()

    # Existing endpoint is neither deployed nor deleted
    existing_cfg = DeciderConfig(enabled=True, endpoint_name="existing-ep", ephemeral=False)
    with managed_decider_endpoint(existing_cfg, sagemaker_client=sm) as ep:
        assert ep == "existing-ep"
    assert sm.deleted_endpoints == []

    # Ephemeral endpoint deploys and ALWAYS cleans up endpoint + config + model even on exception
    deployed_names: list[str] = []

    def fake_deploy(cfg: DeciderConfig, name: str) -> str:
        deployed_names.append(name)
        return name

    eph_cfg = DeciderConfig(enabled=True, ephemeral=True, endpoint_name=None)
    with (
        pytest.raises(RuntimeError, match="boom"),
        managed_decider_endpoint(eph_cfg, sagemaker_client=sm, deploy_fn=fake_deploy) as ep,
    ):
        assert ep.startswith("pr-review-decider-")
        raise RuntimeError("boom")

    assert len(deployed_names) == 1
    ep_name = deployed_names[0]
    assert sm.deleted_endpoints == [ep_name]
    assert sm.deleted_configs == [f"{ep_name}-cfg"]
    assert sm.deleted_models == [f"{ep_name}-cfg-model"]


def test_stage2_decider_keeps_terse_gold_and_drops_verbose_noise() -> None:
    now = datetime(2026, 12, 1, tzinfo=UTC)
    alice = GitHubUser(login="alice", author_association="OWNER")
    dev = GitHubUser(login="dev", author_association="CONTRIBUTOR")

    terse_gold = "Don't block the event loop."
    verbose_noise = (
        "Hey can you rebase this branch on top of main because we just merged another PR "
        "earlier today and GitHub is showing a small conflict in the changelog file?"
    )

    scraped = ScrapedRepository(
        repo="strands-agents/harness-SDK",
        scraped_at=now,
        codeowners_rules=[CodeownersRule(pattern="/src/", owners=["alice"])],
        contributor_commits={"alice": 180, "dev": 4},
        pull_requests=[
            RawPullRequest(
                number=99,
                title="Add tool streaming adapter",
                state="MERGED",
                author=dev,
                merged_by=alice,
                created_at=now,
                merged_at=now,
                review_threads=[
                    RawReviewThread(
                        id="T-terse",
                        path="src/harness/stream.py",
                        line=15,
                        review_state="CHANGES_REQUESTED",
                        comments=[
                            RawReviewComment(
                                id="C-terse",
                                author=alice,
                                body=terse_gold,
                                created_at=now,
                                path="src/harness/stream.py",
                            )
                        ],
                    ),
                    RawReviewThread(
                        id="T-noise",
                        path="CHANGELOG.md",
                        line=1,
                        review_state="COMMENTED",
                        comments=[
                            RawReviewComment(
                                id="C-noise",
                                author=alice,
                                body=verbose_noise,
                                created_at=now,
                                path="CHANGELOG.md",
                            )
                        ],
                    ),
                ],
            )
        ],
    )

    def fake_decider_handler(payload: dict[str, Any]) -> dict[str, Any]:
        if "event loop" in payload["state"]:
            return {
                "model": "huggingface-decider-strands-decider-e4b-gemma4-v2-2611",
                "answers": {
                    "is_generalizable": {"noul": 0.94},
                    "is_handwritten_judgment": {"noul": 0.96},
                    "knowledge_category": {"choice": "bug_or_pitfall", "confidence": 0.91},
                    "substance_level": {"score": 0.95},
                },
            }
        return {
            "model": "huggingface-decider-strands-decider-e4b-gemma4-v2-2611",
            "answers": {
                "is_generalizable": {"noul": 0.08},
                "is_handwritten_judgment": {"noul": 0.75},
                "knowledge_category": {"choice": "ephemeral_noise", "confidence": 0.95},
                "substance_level": {"score": 0.05},
            },
        }

    cfg = ExtractorConfig(
        repo="strands-agents/harness-SDK",
        decider=DeciderConfig(enabled=True, mode="decider", endpoint_name="fake-ep"),
    )
    runtime = FakeSageMakerRuntime(fake_decider_handler)
    decider = StrandsDeciderClient(cfg.decider, "fake-ep", runtime_client=runtime)

    report = score_repository_reviews(scraped, cfg, reference_time=now, decider_client=decider)
    assert [u.unit_id for u in report.scored_units] == ["pr99-thread-T-terse"]
    assert report.dropped_reasons.get("decider_ephemeral_noise") == 1
    assert report.scored_units[0].decider_assessment is not None
    assert report.scored_units[0].decider_assessment.knowledge_category == "bug_or_pitfall"

    events = prepare_memory_events(report, cfg)
    assert "DECIDER_CATEGORY=bug_or_pitfall" in events[0].payload[1]["conversational"]["content"]["text"]


def test_bedrock_decider_client_forced_tool_output_and_cache(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []

    class FakeBedrockRuntime:
        def converse(self, **kwargs: Any) -> dict[str, Any]:
            calls.append(kwargs)
            return {
                "output": {
                    "message": {
                        "role": "assistant",
                        "content": [
                            {
                                "toolUse": {
                                    "toolUseId": "tu-1",
                                    "name": "record_review_decision",
                                    "input": {
                                        "is_generalizable_prob": 0.91,
                                        "is_handwritten_prob": 0.95,
                                        "knowledge_category": "architectural_standard",
                                        "category_confidence": 0.90,
                                        "substance_score": 0.88,
                                    },
                                }
                            }
                        ],
                    }
                },
                "metrics": {"latencyMs": 310},
            }

    cfg = DeciderConfig(enabled=True, provider="bedrock", region="us-east-1")
    cache_file = tmp_path / "bedrock_cache.json"
    client = BedrockDeciderClient(cfg, bedrock_client=FakeBedrockRuntime(), cache_path=cache_file)

    res = client.evaluate_batch({"u1": "Keep Python and TS SDKs identical."})
    assert res["u1"].keep is True
    assert res["u1"].knowledge_category == "architectural_standard"
    assert res["u1"].combined_decider_score >= 0.90
    assert len(calls) == 1

    # Second client hits disk cache without calling Bedrock again
    client2 = BedrockDeciderClient(cfg, bedrock_client=FakeBedrockRuntime(), cache_path=cache_file)
    res2 = client2.evaluate_batch({"u1": "Keep Python and TS SDKs identical."})
    assert res2["u1"].keep is True
    assert len(calls) == 1
