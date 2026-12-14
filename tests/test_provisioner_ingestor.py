"""Tests for AgentCore Memory provisioner, event ingestor, and botocore data-plane validation."""

from datetime import UTC, datetime
from typing import Any

import botocore.session
import pytest
from botocore.validate import ParamValidator

from pr_review_extractor.config import AgentCoreMemoryConfig, ExtractorConfig
from pr_review_extractor.ingestor import AgentCoreReviewIngestor, prepare_memory_events
from pr_review_extractor.models import (
    HandwrittenAssessment,
    ScoredReviewUnit,
    ScoringReport,
    ThreadTurn,
)
from pr_review_extractor.provisioner import AgentCoreMemoryProvisioner


class FakeControlClient:
    def __init__(self, existing: list[dict[str, Any]] | None = None, fail_create: bool = False) -> None:
        self.existing = existing or []
        self.fail_create = fail_create
        self.created_payloads: list[dict[str, Any]] = []
        self._poll_count = 0

    def list_memories(self, **kwargs: Any) -> dict[str, Any]:
        return {"memories": self.existing}

    def get_memory(self, memoryId: str) -> dict[str, Any]:
        for m in self.existing:
            if m["id"] == memoryId:
                return {"memory": m}
        self._poll_count += 1
        if self.fail_create:
            return {"memory": {"id": memoryId, "status": "FAILED", "failureReason": "Bad IAM role"}}
        status = "CREATING" if self._poll_count == 1 else "ACTIVE"
        return {
            "memory": {
                "id": memoryId,
                "name": "strands_harness_sdk_pr_reviews",
                "arn": f"arn:aws:bedrock-agentcore:us-east-1:123456789012:memory/{memoryId}",
                "status": status,
            }
        }

    def create_memory(self, **kwargs: Any) -> dict[str, Any]:
        self.created_payloads.append(kwargs)
        mem_id = f"{kwargs['name']}-AbCdEf1234"
        return {
            "memory": {
                "id": mem_id,
                "name": kwargs["name"],
                "arn": f"arn:aws:bedrock-agentcore:us-east-1:123456789012:memory/{mem_id}",
                "status": "CREATING",
            }
        }


class FakeDataClient:
    def __init__(self) -> None:
        self.events_sent: list[dict[str, Any]] = []
        self.queries_sent: list[dict[str, Any]] = []
        self.list_calls: list[dict[str, Any]] = []

    def create_event(self, **kwargs: Any) -> dict[str, Any]:
        self.events_sent.append(kwargs)
        return {"event": {"eventId": f"ev-{len(self.events_sent)}"}}

    def list_memory_records(self, **kwargs: Any) -> dict[str, Any]:
        self.list_calls.append(kwargs)
        return {
            "memoryRecordSummaries": [
                {
                    "memoryRecordId": "rec-low",
                    "content": {"text": "[RULE] Lower weight rule."},
                    "metadata": {
                        "enforcement": {"stringValue": "blocking"},
                        "trust_tier": {"stringValue": "team"},
                    },
                },
                {
                    "memoryRecordId": "rec-high",
                    "content": {"text": "[RULE] Never swallow asyncio.CancelledError."},
                    "metadata": {
                        "enforcement": {"stringValue": "blocking"},
                        "trust_tier": {"stringValue": "senior"},
                    },
                },
            ]
        }

    def retrieve_memory_records(self, **kwargs: Any) -> dict[str, Any]:
        self.queries_sent.append(kwargs)
        return {
            "memoryRecordSummaries": [
                {
                    "memoryRecordId": "rec-1",
                    "content": {"text": "Always propagate asyncio.CancelledError."},
                    "score": 0.91,
                    "metadata": {"combined_weight": {"numberValue": 0.92}},
                }
            ]
        }


def test_provisioner_creates_and_polls_until_active() -> None:
    cfg = AgentCoreMemoryConfig(
        memory_name="strands_harness_sdk_pr_reviews",
        strategy_mode="custom",
        memory_execution_role_arn="arn:aws:iam::123456789012:role/TestRole",
    )
    fake = FakeControlClient()
    prov = AgentCoreMemoryProvisioner(cfg, control_client=fake)
    mem = prov.ensure_memory(wait=True, reuse_existing=True)
    assert mem["status"] == "ACTIVE"
    assert len(fake.created_payloads) == 1


def test_provisioner_reuses_existing_active_memory() -> None:
    cfg = AgentCoreMemoryConfig(
        memory_name="strands_harness_sdk_pr_reviews",
        strategy_mode="builtin",
    )
    existing_mem = {
        "id": "strands_harness_sdk_pr_reviews-Existing01",
        "name": "strands_harness_sdk_pr_reviews",
        "status": "ACTIVE",
        "arn": "arn:aws:bedrock-agentcore:us-east-1:123456789012:memory/strands_harness_sdk_pr_reviews-Existing01",
    }
    fake = FakeControlClient(existing=[existing_mem])
    prov = AgentCoreMemoryProvisioner(cfg, control_client=fake)
    mem = prov.ensure_memory(wait=True, reuse_existing=True)
    assert mem["id"] == existing_mem["id"]
    assert len(fake.created_payloads) == 0


def test_provisioner_raises_on_failed_status() -> None:
    cfg = AgentCoreMemoryConfig(memory_name="strands_harness_sdk_pr_reviews", strategy_mode="builtin")
    fake = FakeControlClient(fail_create=True)
    prov = AgentCoreMemoryProvisioner(cfg, control_client=fake)
    with pytest.raises(RuntimeError, match="FAILED"):
        prov.ensure_memory(wait=True)


def test_prepared_events_and_query_validate_against_botocore_schema() -> None:
    now = datetime(2026, 11, 20, 15, 0, tzinfo=UTC)
    unit = ScoredReviewUnit(
        unit_id="pr42-thread-T1",
        repo="strands-agents/harness-SDK",
        pr_number=42,
        pr_title="Add async hook dispatch",
        pr_url="https://github.com/strands-agents/harness-SDK/pull/42",
        pr_state="MERGED",
        pr_labels=["api/needs-review"],
        review_tag="api-bar-raiser",
        kind="review_thread",
        primary_author="alice",
        trust_tier="senior",
        author_weight=0.95,
        handwritten_score=0.90,
        combined_weight=0.94,
        review_state="CHANGES_REQUESTED",
        file_path="src/harness/hooks.py",
        line=28,
        diff_hunk="@@ -25,3 +25,5 @@\n+except Exception:\n+    pass",
        codeowner_match=True,
        is_resolved=True,
        created_at=now,
        primary_body="Never swallow asyncio.CancelledError because callers rely on structured cancellation.",
        turns=[
            ThreadTurn(
                author="alice",
                is_pr_author=False,
                is_trusted_reviewer=True,
                trust_tier="senior",
                author_weight=0.95,
                body="Never swallow asyncio.CancelledError because callers rely on structured cancellation.",
                created_at=now,
            )
        ],
        handwritten_assessment=HandwrittenAssessment(score=0.90, prose_word_count=12, sentence_count=1),
    )
    report = ScoringReport(
        repo="strands-agents/harness-SDK",
        generated_at=now,
        total_prs_scanned=1,
        total_candidate_units=1,
        kept_units_count=1,
        scored_units=[unit],
    )

    cfg = ExtractorConfig(repo="strands-agents/harness-SDK", memory={"module_path_roots": ["src/"]})
    events = prepare_memory_events(report, cfg)
    assert len(events) == 1
    assert events[0].actor_id == "repo:strands-agents/harness-SDK"
    # file src/harness/hooks.py with root "src/" stripped -> module "harness"
    assert events[0].session_id == "pr-42-harness"
    assert events[0].metadata["module"] == {"stringValue": "harness"}
    # First turn is ASSISTANT (PR diff context), second turn is USER (trusted maintainer feedback)
    assert events[0].payload[0]["conversational"]["role"] == "ASSISTANT"
    assert events[0].payload[1]["conversational"]["role"] == "USER"
    assert "TRUST_TIER=senior" in events[0].payload[1]["conversational"]["content"]["text"]
    assert "PR_DATE=2026-11-20" in events[0].payload[1]["conversational"]["content"]["text"]
    assert "REVIEW_TAG=api-bar-raiser" in events[0].payload[1]["conversational"]["content"]["text"]
    assert "DETECTED_LANGUAGES=python" in events[0].payload[1]["conversational"]["content"]["text"]
    assert events[0].metadata["review_tag"] == {"stringValue": "api-bar-raiser"}

    memory_id = "strands_harness_sdk_pr_reviews-AbCdEf1234"
    fake_data = FakeDataClient()
    ingestor = AgentCoreReviewIngestor(cfg, memory_id=memory_id, data_client=fake_data)

    # Validate CreateEvent request against real botocore service model
    session = botocore.session.get_session()
    data_model = session.get_service_model("bedrock-agentcore")
    create_event_shape = data_model.operation_model("CreateEvent").input_shape
    retrieve_shape = data_model.operation_model("RetrieveMemoryRecords").input_shape
    validator = ParamValidator()

    results = ingestor.ingest_events(events, dry_run=False)
    assert len(results) == 1
    assert len(fake_data.events_sent) == 1
    ev_report = validator.validate(fake_data.events_sent[0], create_event_shape)
    assert not ev_report.has_errors(), ev_report.generate_report()

    # Validate idempotent clientToken stability
    assert ingestor.build_create_event_kwargs(events[0])["clientToken"] == fake_data.events_sent[0]["clientToken"]

    # Validate RetrieveMemoryRecords request with weight/tier/enforcement/area/language metadata filters
    records = ingestor.query_review_knowledge(
        "async cancellation",
        strategy="standards",
        trust_tier="senior",
        module="hooks",
        enforcement="blocking",
        review_area="correctness",
        sdk_language="python",
        review_tag="api-bar-raiser",
        min_score=0.45,
    )
    assert len(records) == 1
    q_report = validator.validate(fake_data.queries_sent[0], retrieve_shape)
    assert not q_report.has_errors(), q_report.generate_report()

    # Validate ListMemoryRecords (Call 1: weight-ranked playbook) against real botocore schema
    list_shape = data_model.operation_model("ListMemoryRecords").input_shape
    playbook = ingestor.list_review_playbook(
        strategy="all",
        general_only=True,
        enforcement="review_waiver",
        sdk_language="python",
        review_tag="api-bar-raiser",
    )
    assert len(playbook) == 2
    # Higher trust tier sorts first client-side (weights are no longer stored on records)
    assert playbook[0]["memoryRecordId"] == "rec-high"
    assert playbook[1]["memoryRecordId"] == "rec-low"
    assert {"left": {"metadataKey": "module"}, "operator": "NOT_EXISTS"} in fake_data.list_calls[0]["metadataFilters"]
    l_report = validator.validate(fake_data.list_calls[0], list_shape)
    assert not l_report.has_errors(), l_report.generate_report()


class FakeAttachClient:
    def __init__(self, memory: dict[str, Any]) -> None:
        self.memory = memory
        self.updates: list[dict[str, Any]] = []

    def get_memory(self, memoryId: str) -> dict[str, Any]:
        return {"memory": self.memory}

    def update_memory(self, **kwargs: Any) -> dict[str, Any]:
        self.updates.append(kwargs)
        for wrapper in kwargs.get("memoryStrategies", {}).get("addMemoryStrategies", []):
            strat = next(iter(wrapper.values()))
            self.memory["strategies"].append(
                {"name": strat["name"], "namespaces": strat["namespaceTemplates"], "status": "ACTIVE"}
            )
        self.memory["indexedKeys"] += kwargs.get("addIndexedKeys", [])
        return {"memory": self.memory}


def _factory_like_memory() -> dict[str, Any]:
    return {
        "id": "factory_memory-AbCdEf1234",
        "status": "ACTIVE",
        "strategies": [
            {"name": "facts", "namespaces": ["/facts/{actorId}/"], "status": "ACTIVE"},
            {"name": "preferences", "namespaces": ["/preferences/{actorId}/"], "status": "ACTIVE"},
        ],
        "indexedKeys": [],
    }


def test_attach_adds_strategies_and_keys_to_existing_memory() -> None:
    cfg = AgentCoreMemoryConfig(memory_name="unused", strategy_mode="builtin")
    fake = FakeAttachClient(_factory_like_memory())
    prov = AgentCoreMemoryProvisioner(cfg, control_client=fake)

    payload = prov.build_attach_payload("factory_memory-AbCdEf1234")
    model = botocore.session.get_session().get_service_model("bedrock-agentcore-control")
    report = ParamValidator().validate(
        {**payload, "clientToken": "x" * 33}, model.operation_model("UpdateMemory").input_shape
    )
    assert not report.has_errors(), report.generate_report()

    mem = prov.attach_to_existing("factory_memory-AbCdEf1234")
    names = {s["name"] for s in mem["strategies"]}
    assert {"facts", "preferences", "pr_review_standards", "maintainer_preferences"} <= names
    assert {k["key"] for k in mem["indexedKeys"]} >= {"module", "review_tag"}

    # Re-running is a no-op: nothing left to add, no second UpdateMemory call.
    prov.attach_to_existing("factory_memory-AbCdEf1234")
    assert len(fake.updates) == 1


def test_attach_refuses_namespace_collision_and_role_mismatch() -> None:
    mem = _factory_like_memory()
    mem["strategies"].append(
        {"name": "other", "namespaces": ["/review-knowledge/{actorId}/standards/"], "status": "ACTIVE"}
    )
    prov = AgentCoreMemoryProvisioner(
        AgentCoreMemoryConfig(memory_name="unused", strategy_mode="builtin"),
        control_client=FakeAttachClient(mem),
    )
    with pytest.raises(ValueError, match="namespace"):
        prov.build_attach_payload(mem["id"])

    mem = _factory_like_memory()
    mem["memoryExecutionRoleArn"] = "arn:aws:iam::123456789012:role/Theirs"
    prov = AgentCoreMemoryProvisioner(
        AgentCoreMemoryConfig(
            memory_name="unused",
            strategy_mode="custom",
            memory_execution_role_arn="arn:aws:iam::123456789012:role/Ours",
        ),
        control_client=FakeAttachClient(mem),
    )
    with pytest.raises(ValueError, match="execution role"):
        prov.build_attach_payload(mem["id"])


class FakePurgeClient(FakeDataClient):
    def __init__(self) -> None:
        super().__init__()
        self.deleted_records: list[str] = []
        self.deleted_events: list[tuple[str, str, str]] = []

    def list_memory_records(self, **kwargs: Any) -> dict[str, Any]:
        ns = kwargs["namespace"]
        return {"memoryRecordSummaries": [{"memoryRecordId": f"{ns}rec"}]}

    def batch_delete_memory_records(self, **kwargs: Any) -> dict[str, Any]:
        self.deleted_records += [r["memoryRecordId"] for r in kwargs["records"]]
        return {"successfulRecords": kwargs["records"], "failedRecords": []}

    def list_sessions(self, **kwargs: Any) -> dict[str, Any]:
        return {"sessionSummaries": [{"sessionId": "pr-1"}, {"sessionId": "pr-2"}]}

    def list_events(self, **kwargs: Any) -> dict[str, Any]:
        return {"events": [{"eventId": f"{kwargs['sessionId']}-ev"}]}

    def delete_event(self, **kwargs: Any) -> dict[str, Any]:
        self.deleted_events.append((kwargs["actorId"], kwargs["sessionId"], kwargs["eventId"]))
        return {"eventId": kwargs["eventId"]}


def test_replace_purges_only_own_namespaces_and_salts_tokens() -> None:
    cfg = ExtractorConfig(repo="strands-agents/harness-SDK")
    fake = FakePurgeClient()
    ing = AgentCoreReviewIngestor(cfg, memory_id="mem-1", data_client=fake, token_salt="run2")
    counts = ing.purge_own_data()
    actor = cfg.resolved_actor_id()
    assert counts == {"records": 2, "events": 2}
    assert all(f"/{actor}/" in r for r in fake.deleted_records)
    assert {a for a, _, _ in fake.deleted_events} == {actor}

    plain = AgentCoreReviewIngestor(cfg, memory_id="mem-1", data_client=fake)
    model = botocore.session.get_session().get_service_model("bedrock-agentcore")
    mem, rec = "memory_name-AbCdEf1234", "mem-" + "a" * 40
    for op, params in [
        ("BatchDeleteMemoryRecords", {"memoryId": mem, "records": [{"memoryRecordId": rec}]}),
        ("DeleteEvent", {"memoryId": mem, "actorId": actor, "sessionId": "pr-1", "eventId": "0000001-abc"}),
    ]:
        report = ParamValidator().validate(params, model.operation_model(op).input_shape)
        assert not report.has_errors(), report.generate_report()
    ev = type("E", (), {"actor_id": actor, "session_id": "s", "unit_ids": ["u1"]})()
    assert ing._idempotency_token(ev) != plain._idempotency_token(ev)
