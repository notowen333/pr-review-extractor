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


def module_for_path(file_path: str | None, roots: list[str] | None = None) -> str | None:
    """Derive the deterministic `module` key from a reviewed file path (None = general rule).

    Strips the longest matching configured root (language/layout prefix), then takes the first
    remaining directory, normalized to lowercase kebab-case so Python `event_loop` and TS
    `event-loop` share one module. Files with no directory left after stripping yield None.
    Consumers must call this same function on diff paths so read and write agree.
    """
    if not file_path:
        return None
    path = file_path.strip().lstrip("./")
    for root in sorted(roots or [], key=len, reverse=True):
        norm_root = root.strip().lstrip("./")
        if norm_root and not norm_root.endswith("/"):
            norm_root += "/"
        if norm_root and path.startswith(norm_root):
            path = path[len(norm_root):]
            break
    parts = [p for p in path.split("/") if p]
    if len(parts) < 2:
        return None
    module = re.sub(r"[^a-z0-9]+", "-", parts[0].lower()).strip("-")
    return module[:64] or None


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
        f"ACTED_ON={str(unit.acted_on).lower()}{category_tag}]"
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
        if turn.is_automated_reviewer:
            # Referent context only: extraction must never derive a rule from this turn alone
            turns.append(
                {
                    "conversational": {
                        "role": "OTHER",
                        "content": {
                            "text": (
                                f"[AUTOMATED_REVIEWER_COMMENT AUTHOR=@{turn.author} PR=#{unit.pr_number} "
                                "CONTEXT_ONLY=true]\n" + turn.body
                            )
                        },
                    }
                }
            )
            continue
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
                f"KIND={unit.kind} "
                f"CODEOWNER_MATCH={str(unit.codeowner_match).lower()} "
                f"ACTED_ON={str(unit.acted_on).lower()} "
                f"REPLYING_TO_AUTOMATED_REVIEWER={str(unit.replies_to_bot).lower()}]"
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

    roots = config.memory.module_path_roots

    by_pr: dict[int, list[ScoredReviewUnit]] = defaultdict(list)
    for unit in report.scored_units:
        by_pr[unit.pr_number].append(unit)

    # Select PRs (and cap units per PR) by weight, but EMIT events oldest-first so AgentCore's
    # consolidation sees history in order and "newer PR_DATE supersedes" matches arrival order.
    pr_groups: list[tuple[float, float, int, list[ScoredReviewUnit]]] = []
    for pr_num, units in by_pr.items():
        ranked = sorted(units, key=lambda u: (u.combined_weight, u.author_weight), reverse=True)
        capped = ranked[: icfg.max_units_per_pr]
        max_w = capped[0].combined_weight
        avg_w = sum(u.combined_weight for u in capped) / len(capped)
        pr_groups.append((max_w, avg_w, pr_num, sorted(capped, key=lambda u: u.created_at)))

    pr_groups.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    if icfg.max_prs_to_ingest is not None:
        pr_groups = pr_groups[: icfg.max_prs_to_ingest]

    # Split each PR by deterministic module: STRICTLY_CONSISTENT keys are per-event, and
    # AgentCore partitions extraction + consolidation by their values.
    module_groups: list[tuple[int, str | None, list[ScoredReviewUnit]]] = []
    for _, _, pr_num, units in pr_groups:
        by_module: dict[str | None, list[ScoredReviewUnit]] = defaultdict(list)
        for unit in units:
            by_module[module_for_path(unit.file_path, roots)].append(unit)
        for module, m_units in by_module.items():
            module_groups.append((pr_num, module, m_units))

    events: list[PreparedMemoryEvent] = []
    for pr_num, module, units in module_groups:
        # Chunk turns into one or more events if a PR exceeds max_event_chars
        chunk_turns: list[dict[str, Any]] = []
        chunk_units: list[ScoredReviewUnit] = []
        part = 1

        def flush_chunk(
            c_units: list[ScoredReviewUnit],
            c_turns: list[dict[str, Any]],
            p_idx: int,
            current_pr_num: int = pr_num,
            current_module: str | None = module,
        ) -> None:
            if not c_units or not c_turns:
                return
            top_unit = max(c_units, key=lambda u: (u.combined_weight, u.author_weight))
            max_w = max(u.combined_weight for u in c_units)
            avg_w = round(sum(u.combined_weight for u in c_units) / len(c_units), 4)
            event_ts = max(u.created_at for u in c_units)
            if event_ts.tzinfo is None:
                event_ts = event_ts.replace(tzinfo=UTC)
            session_id = f"pr-{current_pr_num}"
            if current_module:
                session_id += f"-{current_module}"
            if p_idx > 1:
                session_id += f"-part-{p_idx}"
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
            if current_module:
                metadata["module"] = {"stringValue": _sanitize_metadata_value(current_module)}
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

    events.sort(key=lambda e: (e.event_timestamp, e.pr_number, e.session_id))
    return events


class AgentCoreReviewIngestor:
    """Data-plane ingestor and query client for Bedrock AgentCore Memory."""

    def __init__(
        self,
        config: ExtractorConfig,
        memory_id: str,
        data_client: Any | None = None,
        token_salt: str = "",
    ) -> None:
        self.config = config
        self.memory_id = memory_id
        # A fresh salt gives every event a new clientToken, so a re-ingest into the same memory is not
        # deduplicated against the previous run's events.
        self.token_salt = token_salt
        self._client = data_client or boto3.client(
            "bedrock-agentcore",
            region_name=config.memory.region,
        )

    def _idempotency_token(self, event: PreparedMemoryEvent) -> str:
        key = f"{self.memory_id}|{event.actor_id}|{event.session_id}|{','.join(event.unit_ids)}"
        if self.token_salt:
            key = f"{key}|{self.token_salt}"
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
            wave = self.config.ingestion.wave_size
            if wave and (idx + 1) % wave == 0 and idx + 1 < len(events):
                logger.info("wave %d sent (%d/%d events); waiting for extraction", (idx + 1) // wave, idx + 1, len(events))
                self.wait_for_extraction()

        return results

    def purge_own_data(self) -> dict[str, int]:
        """Delete this repo's records and events from the memory, leaving the memory itself in place.

        Scoped to our actorId: only our standards/preferences namespaces and our sessions are
        touched, so other tenants of a shared (attached) memory are unaffected.
        """
        counts = {"records": 0, "events": 0}
        for strategy in ("standards", "preferences"):
            namespace = self._resolve_namespace(strategy)
            ids = [r["memoryRecordId"] for r in _list_all_records(self._client, self.memory_id, namespace)]
            for start in range(0, len(ids), 100):
                self._client.batch_delete_memory_records(
                    memoryId=self.memory_id,
                    records=[{"memoryRecordId": i} for i in ids[start : start + 100]],
                )
            counts["records"] += len(ids)
        actor_id = self.config.resolved_actor_id()
        for session_id in _paginate(
            self._client.list_sessions, "sessionSummaries", memoryId=self.memory_id, actorId=actor_id
        ):
            sid = session_id["sessionId"]
            for ev in _paginate(
                self._client.list_events,
                "events",
                memoryId=self.memory_id,
                actorId=actor_id,
                sessionId=sid,
                includePayloads=False,
            ):
                self._client.delete_event(
                    memoryId=self.memory_id, actorId=actor_id, sessionId=sid, eventId=ev["eventId"]
                )
                counts["events"] += 1
        return counts

    def _record_snapshot(self) -> frozenset[str]:
        """IDs of all records in both namespaces. A merge replaces a record with a new ID, so IDs (not counts)."""
        ids: set[str] = set()
        for strategy in ("standards", "preferences"):
            for rec in _list_all_records(self._client, self.memory_id, self._resolve_namespace(strategy)):
                ids.add(str(rec.get("memoryRecordId")))
        return frozenset(ids)

    def wait_for_extraction(self, *, sleep: Any = time.sleep, clock: Any = time.monotonic) -> bool:
        """Block until extraction/consolidation settles: min wait, then N unchanged snapshots. False on timeout."""
        ing = self.config.ingestion
        start = clock()
        sleep(ing.wave_min_wait_seconds)
        prev = self._record_snapshot()
        stable = 0
        while clock() - start < ing.wave_max_wait_seconds:
            sleep(ing.wave_poll_seconds)
            cur = self._record_snapshot()
            stable = stable + 1 if cur == prev else 0
            if stable >= ing.wave_stable_polls:
                return True
            prev = cur
        logger.warning("extraction did not settle within %.0fs; continuing", ing.wave_max_wait_seconds)
        return False

    def _build_metadata_filters(
        self,
        *,
        trust_tier: str | None = None,
        enforcement: str | None = None,
        review_area: str | None = None,
        sdk_language: str | None = None,
        review_tag: str | None = None,
        module: str | None = None,
        general_only: bool = False,
    ) -> list[dict[str, Any]]:
        if module is not None and general_only:
            raise ValueError("Pass either `module` (module-scoped rules) or `general_only`, not both.")
        filters: list[dict[str, Any]] = []
        if module is not None:
            filters.append(
                {
                    "left": {"metadataKey": "module"},
                    "operator": "EQUALS_TO",
                    "right": {"metadataValue": {"stringValue": module}},
                }
            )
        if general_only:
            # Records from units with no file (review bodies / PR comments) carry no module
            filters.append({"left": {"metadataKey": "module"}, "operator": "NOT_EXISTS"})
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
    def _record_sort_key(rec: dict[str, Any]) -> tuple[int, str]:
        """Rank by trust tier, then newest source timestamp (weights are not stored on records)."""
        meta = rec.get("metadata") or {}
        tier = str((meta.get("trust_tier") or {}).get("stringValue") or "")
        tier_rank = {"senior": 3, "high_volume": 2, "team": 1}.get(tier, 0)
        return (tier_rank, str(rec.get("timestamp") or ""))

    def list_review_playbook(
        self,
        *,
        strategy: str = "all",
        trust_tier: str | None = None,
        enforcement: str | None = None,
        review_area: str | None = None,
        sdk_language: str | None = None,
        review_tag: str | None = None,
        module: str | None = None,
        general_only: bool = False,
        max_records: int = 100,
        scan_limit: int = 500,
    ) -> list[dict[str, Any]]:
        """List records ranked by trust tier then recency (e.g. `general_only` to draft REVIEW_GUIDELINES.md)."""
        namespace = self._resolve_namespace(strategy)
        filters = self._build_metadata_filters(
            trust_tier=trust_tier,
            enforcement=enforcement,
            review_area=review_area,
            sdk_language=sdk_language,
            review_tag=review_tag,
            module=module,
            general_only=general_only,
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
        trust_tier: str | None = None,
        enforcement: str | None = None,
        review_area: str | None = None,
        sdk_language: str | None = None,
        review_tag: str | None = None,
        module: str | None = None,
        general_only: bool = False,
        top_k: int = 10,
        min_score: float | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve relevant PR review memories with tier/enforcement/language/module filters."""
        namespace = self._resolve_namespace(strategy)
        filters = self._build_metadata_filters(
            trust_tier=trust_tier,
            enforcement=enforcement,
            review_area=review_area,
            sdk_language=sdk_language,
            review_tag=review_tag,
            module=module,
            general_only=general_only,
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


TIER_RANK = {"senior": 3, "high_volume": 2, "team": 1}
_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _record_tokens(rec: dict[str, Any]) -> frozenset[str]:
    text = str((rec.get("content") or {}).get("text") or "").lower()
    return frozenset(_TOKEN_RE.findall(text))


def _meta_str(rec: dict[str, Any], key: str) -> str:
    return str(((rec.get("metadata") or {}).get(key) or {}).get("stringValue") or "")


def find_duplicate_clusters(
    records: list[dict[str, Any]],
    *,
    threshold: float = 0.90,
) -> list[dict[str, Any]]:
    """Cluster exact/near-duplicate records (token Jaccard >= threshold) and pick one keeper each.

    Only compares records within the same STRICTLY_CONSISTENT partition (module, review_tag),
    since AgentCore never merges across those. Keeper = highest trust tier, then newest
    timestamp, then longest text. Contradictions are NOT handled here (v1: left for a future
    human conflict-resolution file).
    """
    partitions: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        partitions[(_meta_str(rec, "module"), _meta_str(rec, "review_tag"))].append(idx)

    tokens = [_record_tokens(r) for r in records]
    parent = list(range(len(records)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for idxs in partitions.values():
        for a_pos, a in enumerate(idxs):
            ta = tokens[a]
            if not ta:
                continue
            for b in idxs[a_pos + 1 :]:
                tb = tokens[b]
                if tb and len(ta & tb) / len(ta | tb) >= threshold:
                    parent[find(b)] = find(a)

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(len(records)):
        groups[find(i)].append(i)

    def keeper_key(i: int) -> tuple[int, str, int]:
        rec = records[i]
        text = str((rec.get("content") or {}).get("text") or "")
        return (TIER_RANK.get(_meta_str(rec, "trust_tier"), 0), str(rec.get("timestamp") or ""), len(text))

    clusters: list[dict[str, Any]] = []
    for members in groups.values():
        if len(members) < 2:
            continue
        keep = max(members, key=keeper_key)
        clusters.append(
            {
                "keep": records[keep],
                "delete": [records[i] for i in members if i != keep],
            }
        )
    return clusters


def _paginate(fn: Any, key: str, **kwargs: Any) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    token: str | None = None
    while True:
        resp = fn(**kwargs, maxResults=100, **({"nextToken": token} if token else {}))
        items.extend(resp.get(key) or [])
        token = resp.get("nextToken")
        if not token:
            return items


def _list_all_records(client: Any, memory_id: str, namespace: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    token: str | None = None
    while True:
        kwargs: dict[str, Any] = {"memoryId": memory_id, "namespace": namespace, "maxResults": 100}
        if token:
            kwargs["nextToken"] = token
        resp = client.list_memory_records(**kwargs)
        records.extend(resp.get("memoryRecordSummaries") or [])
        token = resp.get("nextToken")
        if not token:
            return records


def dedup_memory_records(
    ingestor: AgentCoreReviewIngestor,
    *,
    strategies: tuple[str, ...] = ("standards", "preferences"),
    threshold: float = 0.90,
    apply: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Post-ingest dedup sweep: find near-duplicate clusters per namespace; delete extras if `apply`."""
    report: dict[str, list[dict[str, Any]]] = {}
    for strategy in strategies:
        namespace = ingestor._resolve_namespace(strategy)
        records = _list_all_records(ingestor._client, ingestor.memory_id, namespace)
        clusters = find_duplicate_clusters(records, threshold=threshold)
        report[strategy] = clusters
        if apply:
            doomed = [
                {"memoryRecordId": r["memoryRecordId"], "namespace": namespace}
                for c in clusters
                for r in c["delete"]
            ]
            for start in range(0, len(doomed), 100):
                ingestor._client.batch_delete_memory_records(
                    memoryId=ingestor.memory_id,
                    records=doomed[start : start + 100],
                )
    return report
