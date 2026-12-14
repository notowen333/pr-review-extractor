"""Temporal backtest: would memory built from past reviews have surfaced what maintainers said later?

Split: units created before `cutoff` build a backtest memory; PRs created on/after `cutoff` are
the test set, and their kept maintainer units are ground truth. For each test PR we run the plain
consumer queries (module-scoped + general, sdk_language filter) and an offline LLM judge matches
retrieved rules to the actual maintainer comments. The judge is evaluation tooling only; the
consumer contract itself stays plain retrieval.

Metrics (see DESIGN_LOG section 9):
  hit rate  = % of maintainer comments with a matching rule among the PR's retrieved rules
  precision = % of retrieved rules matching something a maintainer said on that PR
  coverage  = % of maintainer comments with a matching rule anywhere in memory
              (queried with the comment's own text)
"""

from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import boto3

from pr_review_extractor.ingestor import (
    AgentCoreReviewIngestor,
    detect_unit_language,
    module_for_path,
)
from pr_review_extractor.models import ScoredReviewUnit, ScoringReport

logger = logging.getLogger(__name__)

DEFAULT_JUDGE_MODEL = "global.anthropic.claude-sonnet-4-6"
HUNK_QUERY_CHARS = 600
MAX_COMMENT_CHARS = 1200

JUDGE_SYSTEM_PROMPT = (
    "You evaluate a code-review memory system. You get the maintainer review comments actually "
    "written on one pull request, and a list of rules retrieved from memory. A rule MATCHES a "
    "comment when applying the rule would lead a reviewer to raise the same concern or make the "
    "same point (same underlying issue), even if worded differently. Topical overlap alone (same "
    "subsystem, different concern) is NOT a match. Be strict. Always call `record_matches`."
)

JUDGE_TOOL: dict[str, Any] = {
    "toolSpec": {
        "name": "record_matches",
        "description": "Record which retrieved rules match which maintainer comments.",
        "inputSchema": {
            "json": {
                "type": "object",
                "required": ["matches"],
                "properties": {
                    "matches": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["comment", "rule"],
                            "properties": {
                                "comment": {"type": "string", "description": "Comment id, e.g. C2"},
                                "rule": {"type": "string", "description": "Rule id, e.g. R5"},
                            },
                        },
                    }
                },
            }
        },
    }
}


VERIFY_SYSTEM_PROMPT = (
    "You verify one claimed match between a maintainer's code-review comment and a rule stored in a "
    "review memory. Answer same_concern=true ONLY if a reviewer who knew this rule and applied it to "
    "this PR would raise essentially this comment: the rule names the same specific problem or the "
    "same specific fix. Answer false when the overlap is only the same subsystem, file, or topic, or "
    "when the rule is generic advice (docs, naming, parity, tests, style) that does not specifically "
    "anticipate this comment's point. When unsure, answer false. Always call `verdict`."
)

VERIFY_TOOL: dict[str, Any] = {
    "toolSpec": {
        "name": "verdict",
        "description": "Record whether the rule anticipates the comment's specific concern.",
        "inputSchema": {
            "json": {
                "type": "object",
                "required": ["same_concern", "reason"],
                "properties": {
                    "same_concern": {"type": "boolean"},
                    "reason": {"type": "string", "description": "One sentence."},
                },
            }
        },
    }
}


APPLICABILITY_SYSTEM_PROMPT = (
    "You evaluate context given to an AI code reviewer before it reviews a pull request. You get the "
    "PR (title, description, changed files, code excerpts) and rules retrieved from the team's review "
    "memory. Label each rule:\n"
    "- applies: the rule is actionable for THIS change. It concerns code or behavior this PR adds or "
    "modifies, and a reviewer checking the PR against it would learn something useful (a convention to "
    "verify, a past decision, a known pitfall), whether or not the PR violates it.\n"
    "- topical: same subsystem or theme, but nothing in this PR makes it actionable.\n"
    "- irrelevant: unrelated to this change.\n"
    "Be strict: 'applies' needs a concrete link to something in this PR. Always call `label_rules`."
)

APPLICABILITY_TOOL: dict[str, Any] = {
    "toolSpec": {
        "name": "label_rules",
        "description": "Label every retrieved rule.",
        "inputSchema": {
            "json": {
                "type": "object",
                "required": ["labels"],
                "properties": {
                    "labels": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["rule", "label", "reason"],
                            "properties": {
                                "rule": {"type": "string", "description": "Rule id, e.g. R3"},
                                "label": {"type": "string", "enum": ["applies", "topical", "irrelevant"]},
                                "reason": {"type": "string", "description": "One short sentence."},
                            },
                        },
                    }
                },
            }
        },
    }
}
SWEEP_MIN_SCORES: tuple[float, ...] = (0.0, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60)
PR_BODY_CHARS = 1500
EXCERPT_CHARS = 800
MAX_EXCERPTS = 8


def split_report(report: ScoringReport, cutoff: datetime) -> tuple[ScoringReport, dict[int, list[ScoredReviewUnit]]]:
    """Return (train report: units before cutoff, test set: {pr_number: units} for PRs created on/after cutoff).

    A PR is a test PR when its earliest kept unit is on/after the cutoff, so no part of its review
    leaks into training. Units on/after the cutoff from older PRs are excluded from both sides.
    """
    first_seen: dict[int, datetime] = {}
    for u in report.scored_units:
        if u.pr_number not in first_seen or u.created_at < first_seen[u.pr_number]:
            first_seen[u.pr_number] = u.created_at
    train = [u for u in report.scored_units if u.created_at < cutoff]
    test: dict[int, list[ScoredReviewUnit]] = {}
    for u in report.scored_units:
        if first_seen[u.pr_number] >= cutoff:
            test.setdefault(u.pr_number, []).append(u)
    train_report = report.model_copy(update={"scored_units": train, "kept_units_count": len(train)})
    return train_report, test


@dataclass
class PRResult:
    pr_number: int
    pr_title: str
    comments: list[dict[str, Any]]
    retrieved: list[dict[str, Any]]
    matches: list[tuple[str, str]] = field(default_factory=list)
    coverage_matches: list[tuple[str, str]] = field(default_factory=list)
    coverage_rules: list[dict[str, Any]] = field(default_factory=list)


def _unit_query(u: ScoredReviewUnit) -> str:
    parts = [u.pr_title]
    if u.file_path:
        parts.append(u.file_path)
    if u.diff_hunk:
        parts.append(u.diff_hunk.strip()[-HUNK_QUERY_CHARS:])
    return "\n".join(parts)


def _maintainer_comment(u: ScoredReviewUnit) -> str:
    """The trusted human text of a unit (excludes automated-reviewer context turns)."""
    human = [t.body for t in u.turns if t.is_trusted_reviewer and not t.is_automated_reviewer]
    return ("\n---\n".join(human) or u.primary_body)[:MAX_COMMENT_CHARS]


def _dedup(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: dict[str, dict[str, Any]] = {}
    for r in records:
        rid = str(r.get("memoryRecordId"))
        if rid not in seen or float(r.get("score") or 0) > float(seen[rid].get("score") or 0):
            seen[rid] = r
    return sorted(seen.values(), key=lambda r: float(r.get("score") or 0), reverse=True)


def retrieve_for_pr(
    ingestor: AgentCoreReviewIngestor,
    units: list[ScoredReviewUnit],
    *,
    roots: list[str],
    top_k: int,
    min_score: float | None,
) -> list[dict[str, Any]]:
    """Run the plain consumer contract for one PR: per-location module query + general query."""
    out: list[dict[str, Any]] = []
    for u in units:
        query = _unit_query(u)
        lang = detect_unit_language(u.file_path)
        lang = None if lang == "cross-sdk" else lang
        module = module_for_path(u.file_path, roots)
        if module:
            out += ingestor.query_review_knowledge(
                query, module=module, sdk_language=lang, top_k=top_k, min_score=min_score
            )
        out += ingestor.query_review_knowledge(
            query, general_only=True, sdk_language=lang, top_k=top_k, min_score=min_score
        )
    return _dedup(out)


def coverage_for_pr(
    ingestor: AgentCoreReviewIngestor, comments: list[dict[str, Any]], *, top_k: int
) -> list[dict[str, Any]]:
    """Query memory with each comment's own text (no filters): is the rule in memory at all?"""
    out: list[dict[str, Any]] = []
    for c in comments:
        out += ingestor.query_review_knowledge(c["text"], strategy="all", top_k=top_k)
    return _dedup(out)


class Judge:
    def __init__(
        self,
        model_id: str = DEFAULT_JUDGE_MODEL,
        region: str = "us-east-1",
        client: Any | None = None,
        *,
        verify: bool = True,
    ):
        self.model_id = model_id
        self.verify = verify
        self._client = client or boto3.client("bedrock-runtime", region_name=region)

    def match(self, comments: list[dict[str, Any]], rules: list[dict[str, Any]]) -> list[tuple[str, str]]:
        if not comments or not rules:
            return []
        lines = ["MAINTAINER COMMENTS:"]
        lines += [f"[{c['id']}] {c['text']}" for c in comments]
        lines.append("\nRETRIEVED RULES:")
        lines += [f"[R{i + 1}] {(r.get('content') or {}).get('text', '')}" for i, r in enumerate(rules)]
        resp = self._client.converse(
            modelId=self.model_id,
            system=[{"text": JUDGE_SYSTEM_PROMPT}],
            messages=[{"role": "user", "content": [{"text": "\n".join(lines)}]}],
            inferenceConfig={"temperature": 0.0, "maxTokens": 2048},
            toolConfig={"tools": [JUDGE_TOOL], "toolChoice": {"tool": {"name": "record_matches"}}},
        )
        blocks = ((resp.get("output") or {}).get("message") or {}).get("content") or []
        tool_input = next((b["toolUse"]["input"] for b in blocks if b.get("toolUse")), {}) or {}
        valid_c = {c["id"] for c in comments}
        valid_r = {f"R{i + 1}" for i in range(len(rules))}
        candidates = sorted(
            {
                (str(m.get("comment")), str(m.get("rule")))
                for m in tool_input.get("matches") or []
                if str(m.get("comment")) in valid_c and str(m.get("rule")) in valid_r
            }
        )
        if not self.verify:
            return candidates
        by_c = {c["id"]: c["text"] for c in comments}
        return [
            (cid, rid)
            for cid, rid in candidates
            if self._verify(by_c[cid], (rules[int(rid[1:]) - 1].get("content") or {}).get("text", ""))
        ]

    def _verify(self, comment: str, rule: str) -> bool:
        """Second, per-pair pass: the list pass over-matches on topical overlap (seen in a manual sample)."""
        resp = self._client.converse(
            modelId=self.model_id,
            system=[{"text": VERIFY_SYSTEM_PROMPT}],
            messages=[{"role": "user", "content": [{"text": f"COMMENT:\n{comment}\n\nRULE:\n{rule}"}]}],
            inferenceConfig={"temperature": 0.0, "maxTokens": 512},
            toolConfig={"tools": [VERIFY_TOOL], "toolChoice": {"tool": {"name": "verdict"}}},
        )
        blocks = ((resp.get("output") or {}).get("message") or {}).get("content") or []
        tool_input = next((b["toolUse"]["input"] for b in blocks if b.get("toolUse")), {}) or {}
        return tool_input.get("same_concern") is True


def pr_context_text(
    title: str, body: str, files: list[str], units: list[ScoredReviewUnit]
) -> str:
    """What the reviewer knows about the PR: description, file list, and code excerpts (no comments)."""
    body = re.sub(r"<!--.*?-->", "", body or "", flags=re.S).strip()[:PR_BODY_CHARS]
    lines = [f"TITLE: {title}", f"DESCRIPTION:\n{body or '(none)'}", "CHANGED FILES:"]
    lines += [f"- {f}" for f in files[:60]]
    seen: set[str] = set()
    for u in units:
        hunk = (u.diff_hunk or "").strip()
        if not hunk or hunk in seen or len(seen) >= MAX_EXCERPTS:
            continue
        seen.add(hunk)
        lines.append(f"\nEXCERPT ({u.file_path}):\n{hunk[-EXCERPT_CHARS:]}")
    return "\n".join(lines)


def label_applicability(judge: Judge, context: str, rules: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    """Label each retrieved rule applies/topical/irrelevant for this PR (offline evaluation only)."""
    if not rules:
        return {}
    text = context + "\n\nRETRIEVED RULES:\n" + "\n".join(f"[{r['id']}] {r['text']}" for r in rules)
    resp = judge._client.converse(
        modelId=judge.model_id,
        system=[{"text": APPLICABILITY_SYSTEM_PROMPT}],
        messages=[{"role": "user", "content": [{"text": text}]}],
        inferenceConfig={"temperature": 0.0, "maxTokens": 4096},
        toolConfig={"tools": [APPLICABILITY_TOOL], "toolChoice": {"tool": {"name": "label_rules"}}},
    )
    blocks = ((resp.get("output") or {}).get("message") or {}).get("content") or []
    tool_input = next((b["toolUse"]["input"] for b in blocks if b.get("toolUse")), {}) or {}
    valid = {r["id"] for r in rules}
    out: dict[str, dict[str, str]] = {}
    for item in tool_input.get("labels") or []:
        rid, label = str(item.get("rule")), str(item.get("label"))
        if rid in valid and label in {"applies", "topical", "irrelevant"}:
            out[rid] = {"label": label, "reason": str(item.get("reason") or "")}
    for rid in valid - out.keys():
        out[rid] = {"label": "irrelevant", "reason": "unlabeled by judge"}
    return out


def run_applicability(
    summary: dict[str, Any],
    test_set: dict[int, list[ScoredReviewUnit]],
    prs: dict[int, dict[str, Any]],
    *,
    judge: Judge,
    workers: int = 4,
) -> dict[str, Any]:
    """Add per-rule applicability labels to a backtest summary and compute the useful-context metrics."""

    def one(pr_row: dict[str, Any]) -> dict[str, Any]:
        pr = pr_row["pr"]
        meta = prs.get(pr, {})
        ctx = pr_context_text(pr_row["pr_title"], meta.get("body") or "", meta.get("changed_files") or [], test_set[pr])
        labels = label_applicability(judge, ctx, pr_row["retrieved"])
        return {**pr_row, "applicability": labels}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(one, summary["per_pr"]))
    return {**summary, "per_pr": rows, "context": context_metrics(rows)}


def context_metrics(rows: list[dict[str, Any]], floors: tuple[float, ...] = SWEEP_MIN_SCORES) -> list[dict[str, Any]]:
    out = []
    for floor in floors:
        n_rules = n_apply = n_topical = prs_with = 0
        for r in rows:
            kept = [x["id"] for x in r["retrieved"] if x["score"] >= floor]
            labels = [r["applicability"][rid]["label"] for rid in kept]
            n_rules += len(kept)
            n_apply += labels.count("applies")
            n_topical += labels.count("topical")
            prs_with += "applies" in labels
        out.append(
            {
                "min_score": floor,
                "rules_per_pr": round(n_rules / len(rows), 1) if rows else 0.0,
                "applicable_per_pr": round(n_apply / len(rows), 2) if rows else 0.0,
                "applicable_pct": _pct(n_apply, n_rules),
                "topical_pct": _pct(n_topical, n_rules),
                "prs_with_applicable_pct": _pct(prs_with, len(rows)),
            }
        )
    return out


def run_backtest(
    ingestor: AgentCoreReviewIngestor,
    test_set: dict[int, list[ScoredReviewUnit]],
    *,
    roots: list[str],
    judge: Judge,
    top_k: int = 5,
    min_score: float | None = 0.45,
    workers: int = 4,
) -> dict[str, Any]:
    """Retrieve with no score floor and judge once; metrics at `min_score` (and a sweep) are post-filters.

    The judge sees each PR's rules jointly, so filtering its matches by rule score afterwards is
    equivalent to re-running it on fewer rules up to small context effects, at 1/len(sweep) the cost.
    """

    def one(pr: int) -> PRResult:
        units = sorted(test_set[pr], key=lambda u: u.created_at)
        comments = [
            {
                "id": f"C{i + 1}",
                "text": _maintainer_comment(u),
                "url": u.url,
                "author": u.primary_author,
                "tier": str(u.trust_tier),
                "module": module_for_path(u.file_path, roots),
                "acted_on": u.acted_on,
            }
            for i, u in enumerate(units)
        ]
        retrieved = retrieve_for_pr(ingestor, units, roots=roots, top_k=top_k, min_score=None)
        res = PRResult(pr_number=pr, pr_title=units[0].pr_title, comments=comments, retrieved=retrieved)
        res.matches = judge.match(comments, retrieved)
        res.coverage_rules = coverage_for_pr(ingestor, comments, top_k=top_k)
        res.coverage_matches = judge.match(comments, res.coverage_rules)
        return res

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, sorted(test_set)))
    return summarize(results, min_score=min_score)


def _score(rule: dict[str, Any]) -> float:
    return float(rule.get("score") or 0.0)


def _metrics_at(results: list[PRResult], floor: float) -> dict[str, Any]:
    n_comments = sum(len(r.comments) for r in results)
    n_hit = n_retrieved = n_relevant = 0
    for r in results:
        kept = {f"R{i + 1}" for i, rule in enumerate(r.retrieved) if _score(rule) >= floor}
        matches = [(c, rid) for c, rid in r.matches if rid in kept]
        n_retrieved += len(kept)
        n_hit += len({c for c, _ in matches})
        n_relevant += len({rid for _, rid in matches})
    return {
        "min_score": floor,
        "hit_rate_pct": _pct(n_hit, n_comments),
        "precision_pct": _pct(n_relevant, n_retrieved),
        "avg_rules_per_pr": round(n_retrieved / len(results), 1) if results else 0.0,
        "retrieved_rules": n_retrieved,
    }


def _pct(a: int, b: int) -> float:
    return round(100.0 * a / b, 1) if b else 0.0


def summarize(results: list[PRResult], *, min_score: float | None = 0.45) -> dict[str, Any]:
    floor = min_score or 0.0
    n_comments = sum(len(r.comments) for r in results)
    n_covered = sum(len({c for c, _ in r.coverage_matches}) for r in results)
    at = _metrics_at(results, floor)

    examples = []
    for r in results:
        for cid, rid in r.matches:
            rule = r.retrieved[int(rid[1:]) - 1]
            if _score(rule) < floor:
                continue
            comment = next(c for c in r.comments if c["id"] == cid)
            examples.append(
                {
                    "pr": r.pr_number,
                    "pr_title": r.pr_title,
                    "maintainer": comment["author"],
                    "comment": comment["text"][:400],
                    "comment_url": comment["url"],
                    "rule": (rule.get("content") or {}).get("text", ""),
                    "score": rule.get("score"),
                }
            )
    return {
        "metrics": {
            "test_prs": len(results),
            "maintainer_comments": n_comments,
            "min_score": floor,
            "hit_rate_pct": at["hit_rate_pct"],
            "precision_pct": at["precision_pct"],
            "coverage_pct": _pct(n_covered, n_comments),
            "retrieved_rules": at["retrieved_rules"],
            "avg_rules_per_pr": at["avg_rules_per_pr"],
        },
        "sweep": [_metrics_at(results, f) for f in sorted({*SWEEP_MIN_SCORES, floor})],
        "examples": examples,
        "per_pr": [
            {
                "pr": r.pr_number,
                "pr_title": r.pr_title,
                "comments": r.comments,
                "retrieved": [
                    {
                        "id": f"R{i + 1}",
                        "score": _score(rule),
                        "text": (rule.get("content") or {}).get("text", ""),
                        "metadata": rule.get("metadata") or {},
                    }
                    for i, rule in enumerate(r.retrieved)
                ],
                "matches": r.matches,
                "coverage_rules": [
                    {"id": f"R{i + 1}", "score": _score(rule), "text": (rule.get("content") or {}).get("text", "")}
                    for i, rule in enumerate(r.coverage_rules)
                ],
                "coverage_matches": r.coverage_matches,
            }
            for r in results
        ],
    }


def render_markdown(summary: dict[str, Any], *, cutoff: str, memory_id: str, max_examples: int = 8) -> str:
    m = summary["metrics"]
    lines = [
        "# Backtest results",
        "",
        f"Memory built from reviews before **{cutoff}** (`{memory_id}`), tested on {m['test_prs']} PRs "
        f"created after it ({m['maintainer_comments']} kept maintainer comments).",
        "",
        "| Metric | Value | Meaning |",
        "| :--- | ---: | :--- |",
        f"| Hit rate | {m['hit_rate_pct']}% | maintainer comments whose concern memory surfaced for that PR |",
        f"| Precision | {m['precision_pct']}% | retrieved rules that matched something a maintainer said |",
        f"| Coverage | {m['coverage_pct']}% | maintainer comments already captured somewhere in memory |",
        f"| Rules per PR | {m['avg_rules_per_pr']} | what a reviewer would read per PR |",
        "",
        "## Example catches",
        "",
    ]
    for ex in sorted(summary["examples"], key=lambda e: float(e.get("score") or 0), reverse=True)[:max_examples]:
        lines += [
            f"**#{ex['pr']} {ex['pr_title']}** ([comment]({ex['comment_url']}), @{ex['maintainer']})",
            f"- Maintainer said: {ex['comment'].replace(chr(10), ' ')[:300]}",
            f"- Memory already had: {ex['rule']}",
            "",
        ]
    return "\n".join(lines)


def dump(summary: dict[str, Any]) -> str:
    return json.dumps(summary, indent=2, default=str)
