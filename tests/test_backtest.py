"""Tests for the temporal backtest harness (no AWS calls)."""

from datetime import UTC, datetime, timedelta
from typing import Any

import botocore.session
from botocore.validate import ParamValidator

from pr_review_extractor.backtest import Judge, run_backtest, split_report
from pr_review_extractor.config import ExtractorConfig
from pr_review_extractor.ingestor import AgentCoreReviewIngestor
from pr_review_extractor.models import (
    HandwrittenAssessment,
    ScoredReviewUnit,
    ScoringReport,
    ThreadTurn,
)

CUT = datetime(2026, 10, 1, tzinfo=UTC)


def _unit(pr: int, uid: str, when: datetime, body: str, path: str | None = "src/strands/models/b.py") -> ScoredReviewUnit:
    return ScoredReviewUnit(
        unit_id=uid, repo="o/r", pr_number=pr, pr_title=f"PR {pr}", pr_url="", pr_state="MERGED",
        kind="review_thread", primary_author="sen", trust_tier="senior", author_weight=1.0,
        handwritten_score=0.9, combined_weight=0.9, file_path=path, diff_hunk="+retry()", created_at=when,
        primary_body=body,
        turns=[ThreadTurn(author="sen", is_pr_author=False, is_trusted_reviewer=True, trust_tier="senior",
                          author_weight=1.0, body=body, created_at=when)],
        handwritten_assessment=HandwrittenAssessment(score=0.9),
    )


def _report(units: list[ScoredReviewUnit]) -> ScoringReport:
    return ScoringReport(repo="o/r", generated_at=CUT, total_prs_scanned=3, total_candidate_units=len(units),
                         kept_units_count=len(units), scored_units=units)


def test_split_has_no_leakage() -> None:
    units = [
        _unit(1, "old", CUT - timedelta(days=30), "old rule"),
        _unit(2, "straddle-pre", CUT - timedelta(days=1), "pre"),
        _unit(2, "straddle-post", CUT + timedelta(days=1), "post"),
        _unit(3, "new", CUT + timedelta(days=5), "new comment"),
    ]
    train, test = split_report(_report(units), CUT)
    assert [u.unit_id for u in train.scored_units] == ["old", "straddle-pre"]
    assert list(test) == [3]  # PR 2 started before the cutoff, so it is not a test PR


class FakeMemory:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def retrieve_memory_records(self, **kw: Any) -> dict[str, Any]:
        self.calls.append(kw)
        return {"memoryRecordSummaries": [
            {"memoryRecordId": "r1", "score": 0.6, "content": {"text": "[RULE] Bound retries."}},
            {"memoryRecordId": "r2", "score": 0.5, "content": {"text": "[RULE] Unrelated docs rule."}},
        ]}


class FakeBedrock:
    def converse(self, **kw: Any) -> dict[str, Any]:
        return {"output": {"message": {"content": [{"toolUse": {"name": "record_matches", "input": {
            "matches": [{"comment": "C1", "rule": "R1"}, {"comment": "C9", "rule": "R1"}]}}}]}}}


def test_backtest_metrics_and_valid_queries() -> None:
    cfg = ExtractorConfig(repo="o/r", memory={"module_path_roots": ["src/strands/"]})
    mem = FakeMemory()
    ingestor = AgentCoreReviewIngestor(cfg, memory_id="m-AbCdEf1234", data_client=mem)
    test = {3: [_unit(3, "new", CUT + timedelta(days=5), "Keep the retry loop bounded.")]}
    summary = run_backtest(ingestor, test, roots=cfg.memory.module_path_roots, judge=Judge(client=FakeBedrock()))
    m = summary["metrics"]
    assert m["hit_rate_pct"] == 100.0  # C1 matched; bogus C9 ignored
    assert m["precision_pct"] == 50.0  # 1 of 2 retrieved rules matched
    assert m["coverage_pct"] == 100.0
    shape = botocore.session.get_session().get_service_model("bedrock-agentcore").operation_model(
        "RetrieveMemoryRecords").input_shape
    for call in mem.calls:
        rep = ParamValidator().validate(call, shape)
        assert not rep.has_errors(), rep.generate_report()
    filters = [f for c in mem.calls for f in c["searchCriteria"].get("metadataFilters", [])]
    assert {"left": {"metadataKey": "module"}, "operator": "NOT_EXISTS"} in filters
    assert any(f.get("right", {}).get("metadataValue", {}).get("stringValue") == "models" for f in filters)
