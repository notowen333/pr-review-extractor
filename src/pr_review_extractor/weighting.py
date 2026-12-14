"""Hand-written feedback detection and dual-axis (author × feedback) weighting engine."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from pr_review_extractor.codeowners import owners_for_path
from pr_review_extractor.config import ExtractorConfig, WeightingConfig
from pr_review_extractor.decider import StrandsDeciderClient, format_decider_state
from pr_review_extractor.models import (
    DeciderAssessment,
    HandwrittenAssessment,
    RawPullRequest,
    ReviewUnitKind,
    ScoredReviewUnit,
    ScoringReport,
    ScrapedRepository,
    ThreadTurn,
    TrustTier,
)
from pr_review_extractor.trust import score_contributors

MIN_PROSE_WORDS = 8
MIN_HEURISTIC_HANDWRITTEN = 0.35
CODEOWNER_PATH_BOOST = 1.15
CHANGES_REQUESTED_BOOST = 1.20
INLINE_COMMENT_BOOST = 1.10
THREAD_DISCUSSION_BOOST = 1.08
ISSUE_COMMENT_MULTIPLIER = 1.00
RECENCY_FLOOR = 0.70

SUGGESTION_BLOCK_RE = re.compile(r"```suggestion\b.*?```", re.DOTALL | re.IGNORECASE)
FENCED_CODE_RE = re.compile(r"```.*?```", re.DOTALL)
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
CHECKLIST_LINE_RE = re.compile(r"^\s*[-*]\s*\[[ xX]\]\s+.*$", re.MULTILINE)
QUOTE_LINE_RE = re.compile(r"^\s*>.*$", re.MULTILINE)
INLINE_CODE_RE = re.compile(r"`[^`\n]{2,80}`")
URL_RE = re.compile(r"https?://\S+")
WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_'-]{1,}")

# Rubber-stamp / zero-knowledge approvals and acknowledgements
BOILERPLATE_EXACT_RE = re.compile(
    r"^(?:"
    r"lgtm!?|looks good(?: to me)?!?|lg2m!?|ship it!?|:shipit:|sgtm!?|"
    r"approved!?|approve!?|\+1|:\+1:|👍+|🚀+|✅+|🎉+|"
    r"nice(?: work| job| catch| fix)?!?|great(?: work| job)?!?|awesome!?|"
    r"thanks?(?: you)?!?|thx!?|ty!?|done!?|fixed!?|updated!?|addressed!?|"
    r"resolved!?|sounds good!?|makes sense!?|sgtm|ack|nit:?\s*done|"
    r"good catch!?|good point!?|will do!?|on it!?"
    r")[\s.!?,:]*$",
    re.IGNORECASE,
)

# Slash commands and bot triggers
COMMAND_LINE_RE = re.compile(
    r"^\s*(?:/(?:lgtm|approve|retest|test|hold|unhold|cc|assign|merge|rebase|cherry-pick|"
    r"ok-to-test|kind|area|priority|close|reopen)\b|"
    r"bors\s+(?:r\+(?:\s|$)|(?:merge|try|cancel)\b)|"
    r"@(?:coderabbitai|dependabot|renovate|mergifyio|copilot|greptile|qodo)\b)",
    re.IGNORECASE,
)

# Implementation / commit-status replies (e.g. "Done in 0caf5e871", "Inlined in c882347d2",
# "Renamed it to foo in 624846d9c", "I replaced the GC test ... in 980169956")
COMMIT_STATUS_REPLY_RE = re.compile(
    r"^(?:(?:@[A-Za-z0-9_-]+\s+)?(?:thanks[,!.]?\s+)?)"
    r"(?:(?:done|updated|fixed|ported|addressed|resolved|reverted|applied|moved|renamed|inlined|cleaned up)\b[^.!?\n]{0,60}\bin\s+[0-9a-f]{7,40}\b|"
    r"(?:i\s+)?(?:added|removed|changed|replaced|renamed|moved|inlined)\b[^.!?\n]{0,90}\bin\s+[0-9a-f]{7,40}\b)",
    re.IGNORECASE,
)

# AI / automated / ghostwritten review template markers
AI_TEMPLATE_MARKERS: tuple[re.Pattern[str], ...] = (
    re.compile(r"generated (?:by|with)\b", re.IGNORECASE),
    re.compile(r"(?:prepared|written|authored) by an? ai agent\b", re.IGNORECASE),
    re.compile(r"\bon behalf of @[a-z0-9_-]+\b", re.IGNORECASE),
    re.compile(r"^\s*\[[a-z0-9_-]+[-_]ai\]", re.IGNORECASE),
    re.compile(r"<!--\s*ops-week-review\b", re.IGNORECASE),
    re.compile(r"agent review recommendation\b", re.IGNORECASE),
    re.compile(r"###\s*(?:✅|❌|⚠️)\s*\*\*recommendation:", re.IGNORECASE),
    re.compile(r"^\s*(?:>\s*)?\*\*assessment\*\*:\s*(?:request changes|approve|comment)\b", re.IGNORECASE | re.MULTILINE),
    re.compile(r"🤖\s*generated\b", re.IGNORECASE),
    re.compile(r"summary by (?:coderabbit|copilot|ai|sourcery|ellipsis|greptile)", re.IGNORECASE),
    re.compile(r"<!--\s*(?:walkthrough|auto-generated|coderabbit|copilot|summary)", re.IGNORECASE),
    re.compile(r"^##\s+(?:walkthrough|summary of changes|pr summary|ai review)\b", re.IGNORECASE | re.MULTILINE),
    re.compile(r"powered by (?:coderabbit|sourcery|greptile|qodo|ellipsis)", re.IGNORECASE),
)

# Engineering rationale / explanatory indicators (suggests genuine maintainer judgment)
RATIONALE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("causal", re.compile(r"\b(?:because|since|so that|otherwise|which (?:means|causes|leads|breaks))\b", re.I)),
    ("alternative", re.compile(r"\b(?:instead of|rather than|prefer|avoid|better to|recommend|suggest)\b", re.I)),
    ("normative", re.compile(r"\b(?:should(?:n't| not)?|must(?:n't| not)?|never|always|convention|idiomatic|standard)\b", re.I)),
    ("architecture", re.compile(r"\b(?:architectur|abstraction|coupling|decoupl|boundary|lifecycle|invariant|contract|interface|public api|layer)\b", re.I)),
    ("correctness", re.compile(r"\b(?:edge case|race condition|deadlock|thread[- ]?safe|async|concurrency|idempoten|reentrant|deterministic|memory leak|null|none|overflow|regression)\b", re.I)),
    ("compatibility", re.compile(r"\b(?:breaking change|backwards? compat|deprecat|migration|semver|signature)\b", re.I)),
    ("error_handling", re.compile(r"\b(?:exception|error handling|fail fast|swallow|retry|timeout|fallback|propagat|validate)\b", re.I)),
    ("testing", re.compile(r"\b(?:unit test|integration test|test coverage|flaky|mock|fixture|assert|edge-case test)\b", re.I)),
    ("security_perf", re.compile(r"\b(?:security|injection|sanitize|secret|credential|latency|allocation|complexity|o\(n|bottleneck|cache)\b", re.I)),
)

HUMAN_VOICE_RE = re.compile(
    r"\b(?:i think|i'd|i would|we should|we want|we need|let's|in this repo|in our|my concern|fwiw|nit:|blocking:)\b",
    re.IGNORECASE,
)


def _normalize_for_repeat_check(text: str) -> str:
    cleaned = HTML_COMMENT_RE.sub("", text)
    cleaned = URL_RE.sub("<url>", cleaned)
    cleaned = re.sub(r"#\d+", "#N", cleaned)
    cleaned = re.sub(r"@[A-Za-z0-9_-]+", "@user", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned


def _extract_prose(body: str) -> tuple[str, bool, int, float]:
    """Strip code blocks, quotes, checklists, and HTML comments to isolate human prose.

    Returns (prose_text, has_suggestion_block, checklist_count, code_char_ratio).
    """
    raw_len = max(len(body.strip()), 1)
    has_suggestion = bool(SUGGESTION_BLOCK_RE.search(body))
    checklist_count = len(CHECKLIST_LINE_RE.findall(body))

    code_chars = sum(len(m.group(0)) for m in FENCED_CODE_RE.finditer(body))
    code_ratio = min(1.0, code_chars / raw_len)

    prose = HTML_COMMENT_RE.sub(" ", body)
    prose = FENCED_CODE_RE.sub(" ", prose)
    prose = QUOTE_LINE_RE.sub(" ", prose)
    prose = CHECKLIST_LINE_RE.sub(" ", prose)
    prose = URL_RE.sub(" ", prose)
    prose = re.sub(r"\s+", " ", prose).strip()
    return prose, has_suggestion, checklist_count, code_ratio


def assess_handwritten_feedback(
    body: str,
    config: WeightingConfig,
    *,
    is_repeated_template: bool = False,
) -> HandwrittenAssessment:
    """Score how strongly a review comment represents substantive hand-written human feedback."""
    stripped = body.strip()
    if not stripped:
        return HandwrittenAssessment(score=0.0, is_boilerplate=True, reasons=["empty"])

    # Drop slash commands / bot triggers when all non-empty lines are commands
    non_empty_lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if non_empty_lines and all(COMMAND_LINE_RE.match(ln) for ln in non_empty_lines):
        return HandwrittenAssessment(score=0.0, is_command=True, reasons=["bot_or_slash_command"])

    # Drop pure rubber-stamp approvals / acknowledgements
    if BOILERPLATE_EXACT_RE.match(stripped):
        return HandwrittenAssessment(score=0.0, is_boilerplate=True, reasons=["rubber_stamp_boilerplate"])

    # Drop commit-status replies ("Done in 0caf5e871. ...") that report edits rather than review rules
    if COMMIT_STATUS_REPLY_RE.match(stripped):
        return HandwrittenAssessment(score=0.0, is_boilerplate=True, reasons=["commit_status_reply"])

    prose, has_suggestion, checklist_count, code_ratio = _extract_prose(stripped)
    words = WORD_RE.findall(prose)
    word_count = len(words)
    sentences = [s.strip() for s in re.split(r"[.!?]+(?:\s+|$)", prose) if len(WORD_RE.findall(s)) >= 3]
    sentence_count = len(sentences)

    reasons: list[str] = []

    # Check AI / automated template signatures
    is_ai_or_templated = any(pat.search(stripped) for pat in AI_TEMPLATE_MARKERS)
    if checklist_count >= 3 and word_count < 30:
        is_ai_or_templated = True
        reasons.append("checklist_template")
    elif is_ai_or_templated:
        reasons.append("ai_or_template_marker")

    # Pure GitHub suggestion block without human rationale
    is_pure_suggestion = has_suggestion and word_count < MIN_PROSE_WORDS
    if is_pure_suggestion:
        reasons.append("pure_suggestion_without_rationale")

    # Raw code/stacktrace dump without explanation
    is_code_dump = (not has_suggestion) and code_ratio > 0.78 and word_count < 20
    if is_code_dump:
        reasons.append("code_or_log_dump")

    if is_repeated_template:
        reasons.append("repeated_across_prs")

    if word_count == 0 and not has_suggestion:
        return HandwrittenAssessment(
            score=0.0,
            is_boilerplate=True,
            is_code_dump=is_code_dump,
            is_ai_or_templated=is_ai_or_templated,
            reasons=reasons or ["no_prose"],
        )

    # Compute base hand-written quality score in [0, 1]
    # 1. Prose depth (up to 0.45): smooth ramp from MIN_PROSE_WORDS to ~85 words
    if word_count < MIN_PROSE_WORDS:
        prose_component = 0.16 * (word_count / MIN_PROSE_WORDS)
    else:
        prose_component = 0.18 + 0.27 * min(1.0, math.log1p(word_count - MIN_PROSE_WORDS + 1) / math.log1p(85))

    # 2. Discourse / multi-sentence structure (up to 0.15)
    if sentence_count >= 3:
        sentence_component = 0.15
    elif sentence_count == 2:
        sentence_component = 0.11
    elif sentence_count == 1 and word_count >= 12:
        sentence_component = 0.07
    else:
        sentence_component = 0.02

    # 3. Engineering rationale signals (up to 0.30)
    rationale_hits = [name for name, pat in RATIONALE_PATTERNS if pat.search(prose)]
    rationale_component = min(0.30, 0.095 * len(rationale_hits))

    # 4. Human voice & specific inline code references (up to 0.10)
    specificity_component = 0.0
    if INLINE_CODE_RE.search(stripped):
        specificity_component += 0.05
        reasons.append("references_code_symbols")
    if HUMAN_VOICE_RE.search(prose):
        specificity_component += 0.05
        reasons.append("direct_maintainer_voice")

    score = prose_component + sentence_component + rationale_component + specificity_component

    # Apply penalties for non-hand-written / mechanical / templated patterns
    if is_pure_suggestion:
        score = min(score, 0.22)
    if is_code_dump:
        score *= 0.35
    if is_ai_or_templated:
        score *= 0.20
    if is_repeated_template:
        score *= 0.12

    if rationale_hits:
        reasons.append(f"rationale:{','.join(rationale_hits[:4])}")

    return HandwrittenAssessment(
        score=round(min(1.0, max(0.0, score)), 4),
        is_boilerplate=False,
        is_command=False,
        is_pure_suggestion=is_pure_suggestion,
        is_ai_or_templated=is_ai_or_templated,
        is_code_dump=is_code_dump,
        is_repeated_template=is_repeated_template,
        prose_word_count=word_count,
        sentence_count=sentence_count,
        rationale_hits=rationale_hits,
        reasons=reasons,
    )


def _recency_multiplier(
    event_dt: datetime,
    now: datetime,
    config: WeightingConfig,
) -> float:
    if config.recency_half_life_days is None:
        return 1.0
    age_days = max(0.0, (now - event_dt).total_seconds() / 86400.0)
    decay = 0.5 ** (age_days / float(config.recency_half_life_days))
    return round(RECENCY_FLOOR + (1.0 - RECENCY_FLOOR) * decay, 4)


def _compute_combined_weight(
    *,
    author_weight: float,
    handwritten_score: float,
    review_state: str,
    is_inline: bool,
    is_issue_comment: bool,
    codeowner_match: bool,
    multi_turn_discussion: bool,
    created_at: datetime,
    now: datetime,
    config: WeightingConfig,
) -> tuple[float, dict[str, float]]:
    review_state_mult = 1.0
    if review_state == "CHANGES_REQUESTED":
        review_state_mult = CHANGES_REQUESTED_BOOST
    elif review_state == "APPROVED":
        review_state_mult = 0.92

    location_mult = INLINE_COMMENT_BOOST if is_inline else (
        ISSUE_COMMENT_MULTIPLIER if is_issue_comment else 1.0
    )
    codeowner_mult = CODEOWNER_PATH_BOOST if codeowner_match else 1.0
    thread_mult = THREAD_DISCUSSION_BOOST if multi_turn_discussion else 1.0
    recency_mult = _recency_multiplier(created_at, now, config)

    raw = (
        author_weight
        * handwritten_score
        * review_state_mult
        * location_mult
        * codeowner_mult
        * thread_mult
        * recency_mult
    )
    combined = round(min(1.0, max(0.0, raw)), 4)

    factors = {
        "author_term": round(author_weight, 4),
        "handwritten_term": round(handwritten_score, 4),
        "review_state_mult": round(review_state_mult, 4),
        "location_mult": round(location_mult, 4),
        "codeowner_mult": round(codeowner_mult, 4),
        "thread_mult": round(thread_mult, 4),
        "recency_mult": round(recency_mult, 4),
    }
    return combined, factors


def _collect_repeated_fingerprints(
    pull_requests: list[RawPullRequest],
    threshold: int,
) -> set[str]:
    """Identify normalized comment texts repeated verbatim across >= threshold distinct PRs."""
    pr_counts: Counter[str] = Counter()
    for pr in pull_requests:
        seen_in_pr: set[str] = set()
        for rev in pr.reviews:
            if rev.body.strip():
                seen_in_pr.add(_normalize_for_repeat_check(rev.body))
        for thread in pr.review_threads:
            for c in thread.comments:
                if c.body.strip():
                    seen_in_pr.add(_normalize_for_repeat_check(c.body))
        for ic in pr.issue_comments:
            if ic.body.strip():
                seen_in_pr.add(_normalize_for_repeat_check(ic.body))
        for fp in seen_in_pr:
            if len(fp) >= 25:
                pr_counts[fp] += 1
    return {fp for fp, cnt in pr_counts.items() if cnt >= threshold}


@dataclass
class _CandidateUnit:
    unit_id: str
    pr_number: int
    pr_title: str
    pr_url: str
    pr_state: str
    pr_labels: list[str]
    review_tag: str
    kind: ReviewUnitKind
    primary_author: str
    trust_tier: TrustTier
    author_weight: float
    review_state: str
    file_path: str | None
    line: int | None
    diff_hunk: str
    codeowner_match: bool
    is_resolved: bool
    is_inline: bool
    is_issue_comment: bool
    multi_turn: bool
    created_at: datetime
    primary_body: str
    turns: list[ThreadTurn]
    heuristic: HandwrittenAssessment
    url: str


def _is_hard_stage1_drop(assessment: HandwrittenAssessment) -> bool:
    """Zero-cost hard drops that should never be sent to the Stage-2 Decider."""
    return (
        assessment.is_boilerplate
        or assessment.is_command
        or assessment.is_repeated_template
        or assessment.is_ai_or_templated
    )


def score_repository_reviews(
    scraped: ScrapedRepository,
    config: ExtractorConfig,
    *,
    reference_time: datetime | None = None,
    decider_client: StrandsDeciderClient | Any | None = None,
) -> ScoringReport:
    """Filter to trusted contributors and dual-weight all historical PR review units.

    When `decider_client` is provided, Stage-1 heuristics act as a $0 pre-filter (dropping
    bots, untrusted authors, LGTM/commands, and repeated macros) while Stage-2 Strands
    Decider v2 evaluates all surviving comments (including terse high-authority ones).
    """
    now = reference_time or datetime.now(UTC)
    profiles = score_contributors(scraped, config.trust)
    wcfg = config.weighting
    dcfg = config.decider
    repeated_fps = _collect_repeated_fingerprints(
        scraped.pull_requests,
        wcfg.boilerplate_repeat_threshold,
    )

    dropped_reasons: Counter[str] = Counter()
    candidates: list[_CandidateUnit] = []
    total_candidates = 0

    for pr in scraped.pull_requests:
        pr_author_login = pr.author.normalized_login
        pr_labels_lower = {lbl.strip().lower() for lbl in pr.labels}
        pr_review_tag = "standard"
        for tag_name, label_list in config.memory.priority_labels.items():
            if pr_labels_lower & {lbl.strip().lower() for lbl in label_list}:
                pr_review_tag = tag_name
                break

        # 1. Inline review threads (highest fidelity: anchored to file & diff hunk)
        for thread in pr.review_threads:
            total_candidates += 1
            trusted_comments = []
            for c in thread.comments:
                prof = profiles.get(c.author.normalized_login)
                if prof and prof.trusted and c.author.normalized_login != pr_author_login:
                    trusted_comments.append((c, prof))

            if not trusted_comments:
                dropped_reasons["no_trusted_reviewer_in_thread"] += 1
                continue

            # Select highest-authority trusted reviewer's substantive comment as primary
            best_tuple: tuple[float, int, HandwrittenAssessment] | None = None
            for idx, (c, prof) in enumerate(trusted_comments):
                fp = _normalize_for_repeat_check(c.body)
                assessment = assess_handwritten_feedback(
                    c.body,
                    wcfg,
                    is_repeated_template=fp in repeated_fps,
                )
                rank_val = prof.author_weight * max(assessment.score, 0.01 if not _is_hard_stage1_drop(assessment) else 0.0)
                if best_tuple is None or rank_val > best_tuple[0]:
                    best_tuple = (rank_val, idx, assessment)

            assert best_tuple is not None
            _, best_idx, assessment = best_tuple
            primary_comment, primary_prof = trusted_comments[best_idx]

            if _is_hard_stage1_drop(assessment):
                dropped_reasons["below_handwritten_threshold"] += 1
                continue
            if decider_client is None and assessment.score < MIN_HEURISTIC_HANDWRITTEN:
                dropped_reasons["below_handwritten_threshold"] += 1
                continue

            file_path = primary_comment.path or thread.path
            path_owners = owners_for_path(scraped.codeowners_rules, file_path)
            codeowner_match = primary_prof.login in path_owners

            turns: list[ThreadTurn] = []
            for c in thread.comments:
                clogin = c.author.normalized_login
                cprof = profiles.get(clogin)
                is_pr_author = clogin == pr_author_login
                is_trusted_rev = bool(cprof and cprof.trusted and not is_pr_author)
                if not is_trusted_rev and not (is_pr_author and wcfg.include_pr_author_context_replies):
                    continue
                if not c.body.strip():
                    continue
                turns.append(
                    ThreadTurn(
                        author=c.author.login,
                        is_pr_author=is_pr_author,
                        is_trusted_reviewer=is_trusted_rev,
                        trust_tier=cprof.tier if cprof else "untrusted",
                        author_weight=cprof.author_weight if cprof else 0.0,
                        body=c.body.strip(),
                        created_at=c.created_at,
                    )
                )

            candidates.append(
                _CandidateUnit(
                    unit_id=f"pr{pr.number}-thread-{thread.id}",
                    pr_number=pr.number,
                    pr_title=pr.title,
                    pr_url=pr.url,
                    pr_state=pr.state,
                    pr_labels=list(pr.labels),
                    review_tag=pr_review_tag,
                    kind="review_thread",
                    primary_author=primary_comment.author.login,
                    trust_tier=primary_prof.tier,
                    author_weight=primary_prof.author_weight,
                    review_state=thread.review_state,
                    file_path=file_path,
                    line=primary_comment.line or thread.line,
                    diff_hunk=primary_comment.diff_hunk,
                    codeowner_match=codeowner_match,
                    is_resolved=thread.is_resolved,
                    is_inline=True,
                    is_issue_comment=False,
                    multi_turn=len(turns) >= 2 and any(t.is_pr_author for t in turns),
                    created_at=primary_comment.created_at,
                    primary_body=primary_comment.body.strip(),
                    turns=turns,
                    heuristic=assessment,
                    url=primary_comment.url or pr.url,
                )
            )

        # 2. Top-level PR review bodies (e.g. architectural CHANGES_REQUESTED summary)
        for rev in pr.reviews:
            if not rev.body.strip():
                continue
            total_candidates += 1
            rlogin = rev.author.normalized_login
            if rlogin == pr_author_login:
                dropped_reasons["pr_self_comment"] += 1
                continue
            prof = profiles.get(rlogin)
            if not prof or not prof.trusted:
                dropped_reasons["untrusted_author"] += 1
                continue

            fp = _normalize_for_repeat_check(rev.body)
            assessment = assess_handwritten_feedback(
                rev.body,
                wcfg,
                is_repeated_template=fp in repeated_fps,
            )
            if _is_hard_stage1_drop(assessment):
                dropped_reasons["below_handwritten_threshold"] += 1
                continue
            if decider_client is None and assessment.score < MIN_HEURISTIC_HANDWRITTEN:
                dropped_reasons["below_handwritten_threshold"] += 1
                continue

            codeowner_match = any(
                prof.login in owners_for_path(scraped.codeowners_rules, fpath)
                for fpath in pr.changed_files
            )
            candidates.append(
                _CandidateUnit(
                    unit_id=f"pr{pr.number}-review-{rev.id}",
                    pr_number=pr.number,
                    pr_title=pr.title,
                    pr_url=pr.url,
                    pr_state=pr.state,
                    pr_labels=list(pr.labels),
                    review_tag=pr_review_tag,
                    kind="review_body",
                    primary_author=rev.author.login,
                    trust_tier=prof.tier,
                    author_weight=prof.author_weight,
                    review_state=rev.state,
                    file_path=None,
                    line=None,
                    diff_hunk="",
                    codeowner_match=codeowner_match,
                    is_resolved=False,
                    is_inline=False,
                    is_issue_comment=False,
                    multi_turn=False,
                    created_at=rev.submitted_at,
                    primary_body=rev.body.strip(),
                    turns=[
                        ThreadTurn(
                            author=rev.author.login,
                            is_pr_author=False,
                            is_trusted_reviewer=True,
                            trust_tier=prof.tier,
                            author_weight=prof.author_weight,
                            body=rev.body.strip(),
                            created_at=rev.submitted_at,
                        )
                    ],
                    heuristic=assessment,
                    url=rev.url or pr.url,
                )
            )

        # 3. PR conversation / issue comments (often design discussions)
        for ic in pr.issue_comments:
            if not ic.body.strip():
                continue
            total_candidates += 1
            clogin = ic.author.normalized_login
            if clogin == pr_author_login:
                dropped_reasons["pr_self_comment"] += 1
                continue
            prof = profiles.get(clogin)
            if not prof or not prof.trusted:
                dropped_reasons["untrusted_author"] += 1
                continue

            fp = _normalize_for_repeat_check(ic.body)
            assessment = assess_handwritten_feedback(
                ic.body,
                wcfg,
                is_repeated_template=fp in repeated_fps,
            )
            if _is_hard_stage1_drop(assessment):
                dropped_reasons["below_handwritten_threshold"] += 1
                continue
            if decider_client is None and assessment.score < MIN_HEURISTIC_HANDWRITTEN:
                dropped_reasons["below_handwritten_threshold"] += 1
                continue

            codeowner_match = any(
                prof.login in owners_for_path(scraped.codeowners_rules, fpath)
                for fpath in pr.changed_files
            )
            candidates.append(
                _CandidateUnit(
                    unit_id=f"pr{pr.number}-comment-{ic.id}",
                    pr_number=pr.number,
                    pr_title=pr.title,
                    pr_url=pr.url,
                    pr_state=pr.state,
                    pr_labels=list(pr.labels),
                    review_tag=pr_review_tag,
                    kind="issue_comment",
                    primary_author=ic.author.login,
                    trust_tier=prof.tier,
                    author_weight=prof.author_weight,
                    review_state="COMMENTED",
                    file_path=None,
                    line=None,
                    diff_hunk="",
                    codeowner_match=codeowner_match,
                    is_resolved=False,
                    is_inline=False,
                    is_issue_comment=True,
                    multi_turn=False,
                    created_at=ic.created_at,
                    primary_body=ic.body.strip(),
                    turns=[
                        ThreadTurn(
                            author=ic.author.login,
                            is_pr_author=False,
                            is_trusted_reviewer=True,
                            trust_tier=prof.tier,
                            author_weight=prof.author_weight,
                            body=ic.body.strip(),
                            created_at=ic.created_at,
                        )
                    ],
                    heuristic=assessment,
                    url=ic.url or pr.url,
                )
            )

    # Optional Stage-2 batch classification with Strands Decider v2
    decider_results: dict[str, DeciderAssessment] = {}
    if decider_client is not None and candidates:
        states: dict[str, str] = {}
        for cand in candidates:
            # Feed the full curated thread so Decider sees multi-maintainer resolutions, not just turn 1
            if len(cand.turns) > 1:
                thread_body = "\n\n".join(
                    f"@{t.author} ({'PR author' if t.is_pr_author else t.trust_tier}): {t.body}"
                    for t in cand.turns
                )
            else:
                thread_body = cand.primary_body
            states[cand.unit_id] = format_decider_state(
                repo=scraped.repo,
                pr_number=cand.pr_number,
                pr_title=cand.pr_title,
                author=cand.primary_author,
                trust_tier=cand.trust_tier,
                review_state=cand.review_state,
                kind=cand.kind,
                file_path=cand.file_path,
                diff_hunk=cand.diff_hunk,
                body=thread_body,
            )
        decider_results = decider_client.evaluate_batch(states)

    scored_units: list[ScoredReviewUnit] = []
    for cand in candidates:
        decider_res = decider_results.get(cand.unit_id)
        if decider_res is not None:
            if not decider_res.keep:
                dropped_reasons[decider_res.rejection_reason or "decider_rejected"] += 1
                continue
            if dcfg.mode == "decider":
                effective_hw = decider_res.combined_decider_score
            else:
                effective_hw = round(
                    min(1.0, 0.75 * decider_res.combined_decider_score + 0.25 * cand.heuristic.score),
                    4,
                )
        else:
            effective_hw = cand.heuristic.score

        tier_bar = wcfg.tier_min_quality.get(cand.trust_tier, 0.0)
        if effective_hw < tier_bar:
            dropped_reasons[f"below_tier_quality_gate:{cand.trust_tier}"] += 1
            continue

        combined, factors = _compute_combined_weight(
            author_weight=cand.author_weight,
            handwritten_score=effective_hw,
            review_state=cand.review_state,
            is_inline=cand.is_inline,
            is_issue_comment=cand.is_issue_comment,
            codeowner_match=cand.codeowner_match,
            multi_turn_discussion=cand.multi_turn,
            created_at=cand.created_at,
            now=now,
            config=wcfg,
        )
        if decider_res is not None:
            factors["decider_score"] = decider_res.combined_decider_score
            factors["heuristic_score"] = cand.heuristic.score

        if combined < wcfg.min_weight:
            dropped_reasons["below_combined_weight"] += 1
            continue

        scored_units.append(
            ScoredReviewUnit(
                unit_id=cand.unit_id,
                repo=scraped.repo,
                pr_number=cand.pr_number,
                pr_title=cand.pr_title,
                pr_url=cand.pr_url,
                pr_state=cand.pr_state,
                pr_labels=cand.pr_labels,
                review_tag=cand.review_tag,
                kind=cand.kind,
                primary_author=cand.primary_author,
                trust_tier=cand.trust_tier,
                author_weight=cand.author_weight,
                handwritten_score=effective_hw,
                combined_weight=combined,
                review_state=cand.review_state,
                file_path=cand.file_path,
                line=cand.line,
                diff_hunk=cand.diff_hunk,
                codeowner_match=cand.codeowner_match,
                is_resolved=cand.is_resolved,
                created_at=cand.created_at,
                primary_body=cand.primary_body,
                turns=cand.turns,
                handwritten_assessment=cand.heuristic,
                decider_assessment=decider_res,
                weight_factors=factors,
                url=cand.url,
            )
        )

    scored_units.sort(key=lambda u: (u.combined_weight, u.author_weight, u.created_at), reverse=True)

    trusted_profiles = sorted(
        [p for p in profiles.values() if p.trusted],
        key=lambda p: p.author_weight,
        reverse=True,
    )
    excluded_profiles = sorted(
        [p for p in profiles.values() if not p.trusted],
        key=lambda p: p.stats.reviews_given + p.stats.commit_count,
        reverse=True,
    )

    return ScoringReport(
        repo=scraped.repo,
        generated_at=now,
        total_prs_scanned=len(scraped.pull_requests),
        total_candidate_units=total_candidates,
        kept_units_count=len(scored_units),
        dropped_reasons=dict(dropped_reasons),
        trusted_contributors=trusted_profiles,
        excluded_contributors=excluded_profiles,
        scored_units=scored_units,
    )
