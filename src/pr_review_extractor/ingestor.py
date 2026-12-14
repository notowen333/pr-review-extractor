"""Event-driven historical PR review ingestor & weighted retrieval helper for AgentCore Memory."""

from __future__ import annotations

import logging
import re
import time
import uuid
from collections import defaultdict
from datetime import UTC
from typing import Any

import boto3

from pr_review_extractor.config import ExtractorConfig
from pr_review_extractor.models import (
    PreparedMemoryEvent,
    ScoredReviewUnit,
    ScoringReport,
)

logger = logging.getLogger(__name__)

METADATA_SAFE_RE = re.compile(r"[^a-zA-Z0-9\s._:/=+@-]")
UUID_NAMESPACE = uuid.UUID("7f3b5c42-48df-4b64-9a4f-44b57e635a9c")

EXT_TO_LANGUAGE: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "typescript",
    ".jsx": "typescript",
    ".mjs": "typescript",
    ".rs": "rust",
    ".go": "go",
    ".java": "java",
    ".kt": "java",
}


def detect_unit_language(file_path: str | None) -> str:
    """Detect the primary SDK language from a reviewed file path (or 'cross-sdk')."""
    if not file_path:
        return "cross-sdk"
    low = file_path.lower()
    for ext, lang in EXT_TO_LANGUAGE.items():
        if low.endswith(ext):
            return lang
    if "/strands-py/" in f"/{low}" or "/harness-py/" in f"/{low}":
        return "python"
    if "/strands-ts/" in f"/{low}" or "/harness-ts/" in f"/{low}":
        return "typescript"
    if "/strands-rs/" in f"/{low}" or "/harness-rs/" in f"/{low}":
        return "rust"
    return "cross-sdk"


def _sanitize_metadata_value(value: str, max_len: int = 200) -> str:
    cleaned = METADATA_SAFE_RE.sub("_", value).strip()
    return (cleaned or "unknown")[:max_len]


def _format_assistant_context(unit: ScoredReviewUnit) -> str:
    """Format the PR/code context presented as ASSISTANT turn before maintainer feedback."""
    lines = [
        f"Pull Request #{unit.pr_number} ({unit.pr_state}): {unit.pr_title}",
        f"Repository: {unit.repo}",
    ]
    if unit.file_path:
        loc = f"{unit.file_path}:{unit.line}" if unit.line else unit.file_path
        lines.append(f"Reviewed File: {loc}")
    if unit.diff_hunk:
        lines.append("Code Diff Hunk:")
        lines.append("```diff")
        lines.append(unit.diff_hunk.strip())
        lines.append("```")
    lines.append(
        "Please provide your maintainer code review feedback, engineering standards, "
        "and design rationale for this change."
    )
    return "\n".join(lines)


def _format_maintainer_feedback(unit: ScoredReviewUnit) -> str:
    """Format trusted maintainer hand-written review feedback as USER turn with weight & date annotations."""
    category_tag = (
        f" DECIDER_CATEGORY={unit.decider_assessment.knowledge_category}"
        if unit.decider_assessment is not None
        else ""
    )
    pr_date = unit.created_at.strftime("%Y-%m-%d")
    detected_lang = detect_unit_language(unit.file_path)
    header = (
        f"[REVIEW_METADATA "
        f"REPO={unit.repo} "
        f"PR=#{unit.pr_number} "
        f"PR_DATE={pr_date} "
        f"REVIEW_TAG={unit.review_tag} "
        f"DETECTED_LANGUAGES={detected_lang} "
        f"AUTHOR=@{unit.primary_author} "
        f"TRUST_TIER={unit.trust_tier} "
        f"AUTHOR_WEIGHT={unit.author_weight:.2f} "
        f"HANDWRITTEN_SCORE={unit.handwritten_score:.2f} "
        f"COMBINED_WEIGHT={unit.combined_weight:.2f} "
        f"REVIEW_STATE={unit.review_state} "
        f"KIND={unit.kind} "
        f"CODEOWNER_MATCH={str(unit.codeowner_match).lower()} "
        f"RESOLVED={str(unit.is_resolved).lower()}{category_tag}]"
    )
    return f"{header}\n{unit.primary_body}"


def _build_turns_for_unit(unit: ScoredReviewUnit) -> list[dict[str, Any]]:
    """Convert one ScoredReviewUnit into conversational turns for AgentCore CreateEvent.

    Role mapping:
      - ASSISTANT: PR submission / code diff context + PR author replies
      - USER: Trusted maintainer hand-written review feedback (so UserPreferenceOverride
        and SemanticOverride extract maintainer preferences & authoritative standards natively)
    """
    turns: list[dict[str, Any]] = [
        {
            "conversational": {
                "role": "ASSISTANT",
                "content": {"text": _format_assistant_context(unit)},
            }
        }
    ]

    if len(unit.turns) <= 1:
        turns.append(
            {
                "conversational": {
                    "role": "USER",
                    "content": {"text": _format_maintainer_feedback(unit)},
                }
            }
        )
        return turns

    # Multi-turn thread: preserve chronological flow with clear authority & date headers on reviewer turns
    pr_date = unit.created_at.strftime("%Y-%m-%d")
    detected_lang = detect_unit_language(unit.file_path)
    for idx, turn in enumerate(unit.turns):
        if turn.is_trusted_reviewer:
            header = (
                f"[REVIEW_METADATA "
                f"REPO={unit.repo} "
                f"PR=#{unit.pr_number} "
                f"PR_DATE={pr_date} "
                f"REVIEW_TAG={unit.review_tag} "
                f"DETECTED_LANGUAGES={detected_lang} "
                f"AUTHOR=@{turn.author} "
                f"TRUST_TIER={turn.trust_tier} "
                f"AUTHOR_WEIGHT={turn.author_weight:.2f} "
                f"HANDWRITTEN_SCORE={unit.handwritten_score:.2f} "
                f"COMBINED_WEIGHT={unit.combined_weight:.2f} "
                f"REVIEW_STATE={unit.review_state} "
                f"CODEOWNER_MATCH={str(unit.codeowner_match).lower()}]"
            )
            turns.append(
                {
                    "conversational": {
                        "role": "USER",
                        "content": {"text": f"{header}\n{turn.body}"},
                    }
                }
            )
        else:
            # PR author context reply
            prefix = f"[PR_AUTHOR_REPLY AUTHOR=@{turn.author} PR=#{unit.pr_number}]"
            # Avoid starting with a second ASSISTANT immediately if the first comment was PR author
            role = "ASSISTANT" if idx > 0 else "OTHER"
            turns.append(
                {
                    "conversational": {
                        "role": role,
                        "content": {"text": f"{prefix}\n{turn.body}"},
                    }
                }
            )
    return turns


def _payload_char_len(payload: list[dict[str, Any]]) -> int:
    total = 0
    for item in payload:
        conv = item.get("conversational") or {}
        content = conv.get("content") or {}
        total += len(str(content.get("text") or ""))
    return total


def prepare_memory_events(
    report: ScoringReport,
    config: ExtractorConfig,
) -> list[PreparedMemoryEvent]:
    """Group scored review units by PR into weighted, size-bounded AgentCore Memory events."""
    actor_id = config.resolved_actor_id()
    icfg = config.ingestion

    by_pr: dict[int, list[ScoredReviewUnit]] = defaultdict(list)
    for unit in report.scored_units:
        by_pr[unit.pr_number].append(unit)

    # Rank PRs by highest combined_weight (then average weight) so highest-signal PRs ingest first
    pr_groups: list[tuple[float, float, int, list[ScoredReviewUnit]]] = []
    for pr_num, units in by_pr.items():
        ranked = sorted(units, key=lambda u: (u.combined_weight, u.author_weight), reverse=True)
        capped = ranked[: icfg.max_units_per_pr]
        max_w = capped[0].combined_weight
        avg_w = sum(u.combined_weight for u in capped) / len(capped)
        pr_groups.append((max_w, avg_w, pr_num, capped))

    pr_groups.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    if icfg.max_prs_to_ingest is not None:
        pr_groups = pr_groups[: icfg.max_prs_to_ingest]

    events: list[PreparedMemoryEvent] = []
    for _, _, pr_num, units in pr_groups:
        # Chunk turns into one or more events if a PR exceeds max_event_chars
        chunk_turns: list[dict[str, Any]] = []
        chunk_units: list[ScoredReviewUnit] = []
        part = 1

        def flush_chunk(
            c_units: list[ScoredReviewUnit],
            c_turns: list[dict[str, Any]],
            p_idx: int,
            current_pr_num: int = pr_num,
        ) -> None:
            if not c_units or not c_turns:
                return
            top_unit = max(c_units, key=lambda u: (u.combined_weight, u.author_weight))
            max_w = max(u.combined_weight for u in c_units)
            avg_w = round(sum(u.combined_weight for u in c_units) / len(c_units), 4)
            event_ts = max(u.created_at for u in c_units)
            if event_ts.tzinfo is None:
                event_ts = event_ts.replace(tzinfo=UTC)
            session_id = (
                f"pr-{current_pr_num}" if p_idx == 1 else f"pr-{current_pr_num}-part-{p_idx}"
            )
            review_tag = next(
                (u.review_tag for u in c_units if u.review_tag and u.review_tag != "standard"),
                "standard",
            )
            metadata: dict[str, dict[str, str]] = {
                "repo": {"stringValue": _sanitize_metadata_value(config.repo)},
                "review_tag": {"stringValue": _sanitize_metadata_value(review_tag)},
                "pr_number": {"stringValue": str(current_pr_num)},
                "top_author": {"stringValue": _sanitize_metadata_value(top_unit.primary_author)},
                "top_trust_tier": {"stringValue": top_unit.trust_tier},
                "max_combined_weight": {"stringValue": f"{max_w:.4f}"},
                "avg_combined_weight": {"stringValue": f"{avg_w:.4f}"},
            }
            events.append(
                PreparedMemoryEvent(
                    pr_number=current_pr_num,
                    pr_title=top_unit.pr_title,
                    actor_id=actor_id,
                    session_id=session_id,
                    event_timestamp=event_ts,
                    max_combined_weight=max_w,
                    avg_combined_weight=avg_w,
                    unit_ids=[u.unit_id for u in c_units],
                    payload=c_turns,
                    metadata=metadata,
                )
            )

        for unit in units:
            unit_turns = _build_turns_for_unit(unit)
            unit_chars = _payload_char_len(unit_turns)
            if chunk_turns and (_payload_char_len(chunk_turns) + unit_chars > icfg.max_event_chars):
                flush_chunk(chunk_units, chunk_turns, part)
                part += 1
                chunk_turns = []
                chunk_units = []
            chunk_turns.extend(unit_turns)
            chunk_units.append(unit)

        flush_chunk(chunk_units, chunk_turns, part)

    return events


class AgentCoreReviewIngestor:
    """Data-plane ingestor and query client for Bedrock AgentCore Memory."""

    def __init__(
        self,
        config: ExtractorConfig,
        memory_id: str,
        data_client: Any | None = None,
    ) -> None:
        self.config = config
        self.memory_id = memory_id
        self._client = data_client or boto3.client(
            "bedrock-agentcore",
            region_name=config.memory.region,
        )

    def _idempotency_token(self, event: PreparedMemoryEvent) -> str:
        key = f"{self.memory_id}|{event.actor_id}|{event.session_id}|{','.join(event.unit_ids)}"
        return str(uuid.uuid5(UUID_NAMESPACE, key))

    def build_create_event_kwargs(self, event: PreparedMemoryEvent) -> dict[str, Any]:
        return {
            "memoryId": self.memory_id,
            "actorId": event.actor_id,
            "sessionId": event.session_id,
            "eventTimestamp": event.event_timestamp,
            "payload": event.payload,
            "metadata": event.metadata,
            "clientToken": self._idempotency_token(event),
        }

    def ingest_events(
        self,
        events: list[PreparedMemoryEvent],
        *,
        dry_run: bool = False,
    ) -> list[dict[str, Any]]:
        """Send prepared historical PR review events to AgentCore Memory."""
        results: list[dict[str, Any]] = []
        delay = self.config.ingestion.rate_limit_delay_seconds

        for idx, event in enumerate(events):
            kwargs = self.build_create_event_kwargs(event)
            if dry_run:
                results.append(
                    {
                        "dry_run": True,
                        "pr_number": event.pr_number,
                        "session_id": event.session_id,
                        "actor_id": event.actor_id,
                        "units": len(event.unit_ids),
                        "max_combined_weight": event.max_combined_weight,
                    }
                )
                continue

            resp = self._client.create_event(**kwargs)
            ev = resp.get("event") or {}
            results.append(
                {
                    "dry_run": False,
                    "pr_number": event.pr_number,
                    "session_id": event.session_id,
                    "event_id": ev.get("eventId"),
                    "units": len(event.unit_ids),
                    "max_combined_weight": event.max_combined_weight,
                }
            )
            if delay > 0 and idx + 1 < len(events):
                time.sleep(delay)

        return results

    def _build_metadata_filters(
        self,
        *,
        min_combined_weight: float | None = None,
        trust_tier: str | None = None,
        enforcement: str | None = None,
        review_area: str | None = None,
        sdk_language: str | None = None,
        review_tag: str | None = None,
    ) -> list[dict[str, Any]]:
        filters: list[dict[str, Any]] = []
        if min_combined_weight is not None:
            filters.append(
                {
                    "left": {"metadataKey": "combined_weight"},
                    "operator": "GREATER_THAN_OR_EQUALS",
                    "right": {"metadataValue": {"numberValue": float(min_combined_weight)}},
                }
            )
        if trust_tier is not None:
            filters.append(
                {
                    "left": {"metadataKey": "trust_tier"},
                    "operator": "EQUALS_TO",
                    "right": {"metadataValue": {"stringValue": trust_tier}},
                }
            )
        if enforcement is not None:
            filters.append(
                {
                    "left": {"metadataKey": "enforcement"},
                    "operator": "EQUALS_TO",
                    "right": {"metadataValue": {"stringValue": enforcement}},
                }
            )
        if review_area is not None:
            filters.append(
                {
                    "left": {"metadataKey": "review_area"},
                    "operator": "CONTAINS",
                    "right": {"metadataValue": {"stringValue": review_area}},
                }
            )
        if sdk_language is not None:
            filters.append(
                {
                    "left": {"metadataKey": "sdk_language"},
                    "operator": "CONTAINS",
                    "right": {"metadataValue": {"stringValue": sdk_language}},
                }
            )
        if review_tag is not None:
            filters.append(
                {
                    "left": {"metadataKey": "review_tag"},
                    "operator": "EQUALS_TO",
                    "right": {"metadataValue": {"stringValue": review_tag}},
                }
            )
        return filters

    def _resolve_namespace(self, strategy: str) -> str:
        actor_id = self.config.resolved_actor_id()
        prefix = self.config.memory.namespace_prefix.rstrip("/")
        namespace_map = {
            "standards": f"{prefix}/{actor_id}/standards/",
            "preferences": f"{prefix}/{actor_id}/preferences/",
            "reflections": f"{prefix}/{actor_id}/reflections/",
            "all": f"{prefix}/{actor_id}/",
        }
        return namespace_map.get(strategy, f"{prefix}/{actor_id}/")

    @staticmethod
    def _record_sort_key(rec: dict[str, Any]) -> tuple[float, float]:
        meta = rec.get("metadata") or {}
        cw = float((meta.get("combined_weight") or {}).get("numberValue") or 0.0)
        aw = float((meta.get("author_weight") or {}).get("numberValue") or 0.0)
        return (cw, aw)

    def list_review_playbook(
        self,
        *,
        strategy: str = "all",
        min_combined_weight: float | None = None,
        trust_tier: str | None = None,
        enforcement: str | None = None,
        review_area: str | None = None,
        sdk_language: str | None = None,
        review_tag: str | None = None,
        max_records: int = 100,
        scan_limit: int = 500,
    ) -> list[dict[str, Any]]:
        """List consolidated playbook records ranked by combined_weight DESC (Call 1: Top Rules Dump)."""
        namespace = self._resolve_namespace(strategy)
        filters = self._build_metadata_filters(
            min_combined_weight=min_combined_weight,
            trust_tier=trust_tier,
            enforcement=enforcement,
            review_area=review_area,
            sdk_language=sdk_language,
            review_tag=review_tag,
        )
        records: list[dict[str, Any]] = []
        next_token: str | None = None
        cap = max(max_records, scan_limit)

        while len(records) < cap:
            ns_key = "namespacePath" if strategy == "all" else "namespace"
            kwargs: dict[str, Any] = {
                "memoryId": self.memory_id,
                ns_key: namespace,
                "maxResults": min(50, cap - len(records)),
            }
            if filters:
                kwargs["metadataFilters"] = filters
            if next_token:
                kwargs["nextToken"] = next_token

            resp = self._client.list_memory_records(**kwargs)
            batch = list(resp.get("memoryRecordSummaries") or [])
            records.extend(batch)
            next_token = resp.get("nextToken")
            if not next_token or not batch:
                break

        # Sort highest-conviction records first before slicing to max_records
        records.sort(key=self._record_sort_key, reverse=True)
        return records[:max_records]

    def query_review_knowledge(
        self,
        query: str,
        *,
        strategy: str = "standards",
        min_combined_weight: float | None = None,
        trust_tier: str | None = None,
        enforcement: str | None = None,
        review_area: str | None = None,
        sdk_language: str | None = None,
        review_tag: str | None = None,
        top_k: int = 10,
        min_score: float | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve relevant PR review memories with weight/tier/enforcement/language filters (Call 2)."""
        namespace = self._resolve_namespace(strategy)
        filters = self._build_metadata_filters(
            min_combined_weight=min_combined_weight,
            trust_tier=trust_tier,
            enforcement=enforcement,
            review_area=review_area,
            sdk_language=sdk_language,
            review_tag=review_tag,
        )

        search_criteria: dict[str, Any] = {
            "searchQuery": query,
            "topK": top_k,
        }
        if filters:
            search_criteria["metadataFilters"] = filters

        ns_key = "namespacePath" if strategy == "all" else "namespace"
        resp = self._client.retrieve_memory_records(
            memoryId=self.memory_id,
            searchCriteria=search_criteria,
            **{ns_key: namespace},
        )
        summaries = list(resp.get("memoryRecordSummaries") or [])
        if min_score is not None:
            summaries = [s for s in summaries if float(s.get("score") or 0.0) >= min_score]
        return summaries
