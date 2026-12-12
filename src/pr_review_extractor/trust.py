"""Hybrid contributor trust scoring combining GitHub signals, CODEOWNERS, and config overrides."""

from __future__ import annotations

import math
import re

from pr_review_extractor.codeowners import all_individual_codeowners
from pr_review_extractor.config import TrustConfig
from pr_review_extractor.models import (
    AuthorAssociation,
    ContributorTrustProfile,
    GitHubUser,
    RepoContributorStats,
    ScrapedRepository,
    TrustTier,
)

ASSOCIATION_RANK: dict[AuthorAssociation, int] = {
    "NONE": 0,
    "MANNEQUIN": 0,
    "FIRST_TIMER": 1,
    "FIRST_TIME_CONTRIBUTOR": 1,
    "CONTRIBUTOR": 2,
    "COLLABORATOR": 3,
    "MEMBER": 4,
    "OWNER": 5,
}

ASSOCIATION_SCORE: dict[AuthorAssociation, float] = {
    "OWNER": 1.00,
    "MEMBER": 0.85,
    "COLLABORATOR": 0.75,
    "CONTRIBUTOR": 0.35,
    "FIRST_TIME_CONTRIBUTOR": 0.05,
    "FIRST_TIMER": 0.05,
    "MANNEQUIN": 0.0,
    "NONE": 0.0,
}

DEFAULT_BOT_PATTERNS: tuple[str, ...] = (
    r".*\[bot\]$",
    r".*[-_]bot$",
    r".*[-_]agent$",
    r"^agent[-_]",
    r"^dependabot",
    r"^renovate",
    r"^github-actions$",
    r"^coderabbit",
    r"^copilot",
    r"^codecov",
    r"^coveralls",
    r"^sonarcloud",
    r"^mergify",
    r"^pre-commit-ci",
    r"^cla-assistant",
    r"^snyk",
    r"^graphite-app",
    r"^sourcery-ai",
    r"^ellipsis-dev",
    r"^greptile",
    r"^qodo",
    r"^sweep-ai",
    r"^kodiak-robot",
    r"^bors$",
    r"^ghost$",
    r"^stale$",
    r"^aws-cdk-automation$",
)


def is_bot_account(
    login: str,
    user_type: str = "User",
    extra_patterns: list[str] | None = None,
) -> bool:
    """Return True if a GitHub account is a bot, mannequin, or known automation account."""
    if user_type.lower() in {"bot", "mannequin", "organization"}:
        return True
    normalized = login.lower().lstrip("@")
    if not normalized:
        return True
    patterns = list(DEFAULT_BOT_PATTERNS) + list(extra_patterns or [])
    return any(re.search(pat, normalized, re.IGNORECASE) for pat in patterns)


def _higher_association(a: AuthorAssociation, b: AuthorAssociation) -> AuthorAssociation:
    return a if ASSOCIATION_RANK.get(a, 0) >= ASSOCIATION_RANK.get(b, 0) else b


def _log_normalize(value: int, max_value: int) -> float:
    if value <= 0 or max_value <= 0:
        return 0.0
    return min(1.0, math.log1p(value) / math.log1p(max_value))


# Auto-discovered non-senior contributors scale into [0.0, 0.72] so explicit
# senior_engineer overrides (1.00) carry ~1.4x-2.5x stronger weight than other tiers.
MAX_AUTO_AUTHOR_WEIGHT = 0.72
CORE_MAINTAINER_THRESHOLD = 0.58
MAINTAINER_THRESHOLD = 0.45

SIGNAL_WEIGHTS = {
    "association": 0.35,
    "merge_authority": 0.25,
    "codeowners": 0.15,
    "commit_activity": 0.15,
    "review_activity": 0.10,
}


def _tier_from_weight(weight: float, trusted: bool) -> TrustTier:
    if not trusted:
        return "untrusted"
    if weight >= CORE_MAINTAINER_THRESHOLD:
        return "core_maintainer"
    if weight >= MAINTAINER_THRESHOLD:
        return "maintainer"
    return "trusted_contributor"


def collect_contributor_stats(scraped: ScrapedRepository) -> dict[str, RepoContributorStats]:
    """Aggregate repository-wide signals for every contributor observed in the repo."""
    stats: dict[str, RepoContributorStats] = {}
    codeowner_map = all_individual_codeowners(scraped.codeowners_rules)
    collaborator_set = {login.lower() for login in scraped.collaborator_logins}

    def ensure(login: str, user_type: str = "User", association: AuthorAssociation = "NONE") -> RepoContributorStats:
        key = login.lower().lstrip("@")
        if key not in stats:
            stats[key] = RepoContributorStats(
                login=key,
                user_type=user_type,
                commit_count=scraped.contributor_commits.get(key, 0),
                best_association=association,
                in_codeowners=key in codeowner_map,
                codeowner_patterns=list(codeowner_map.get(key, [])),
            )
        entry = stats[key]
        if user_type.lower() in {"bot", "mannequin"}:
            entry.user_type = user_type
        entry.best_association = _higher_association(entry.best_association, association)
        if key in collaborator_set:
            entry.best_association = _higher_association(entry.best_association, "COLLABORATOR")
        return entry

    def observe_user(user: GitHubUser) -> RepoContributorStats:
        return ensure(user.normalized_login, user.user_type, user.author_association)

    # Seed from REST metadata (commits, collaborators, CODEOWNERS)
    for login, count in scraped.contributor_commits.items():
        entry = ensure(login)
        entry.commit_count = max(entry.commit_count, count)
    for login in collaborator_set:
        ensure(login, association="COLLABORATOR")
    for login in codeowner_map:
        ensure(login)

    # Aggregate PR review & merge history
    for pr in scraped.pull_requests:
        pr_author = observe_user(pr.author)
        if pr.state == "MERGED":
            pr_author.authored_merged_prs += 1

        if pr.merged_by is not None:
            merger = observe_user(pr.merged_by)
            merger.merged_prs_count += 1

        reviewers_counted_on_pr: set[str] = set()
        for rev in pr.reviews:
            reviewer = observe_user(rev.author)
            if reviewer.login != pr_author.login:
                if rev.state == "CHANGES_REQUESTED":
                    reviewer.changes_requested_given += 1
                if rev.body.strip() or rev.state in {"CHANGES_REQUESTED", "APPROVED"}:
                    reviewers_counted_on_pr.add(reviewer.login)

        for thread in pr.review_threads:
            for c in thread.comments:
                commenter = observe_user(c.author)
                if commenter.login != pr_author.login and c.body.strip():
                    reviewers_counted_on_pr.add(commenter.login)

        for ic in pr.issue_comments:
            observe_user(ic.author)

        for rlogin in reviewers_counted_on_pr:
            stats[rlogin].reviews_given += 1

    return stats


def score_contributors(
    scraped: ScrapedRepository,
    config: TrustConfig,
) -> dict[str, ContributorTrustProfile]:
    """Compute trust profiles and author weights for all contributors in a repository."""
    all_stats = collect_contributor_stats(scraped)

    # Also ensure manually configured users appear even if absent from scraped window
    for login in config.users:
        if login not in all_stats:
            all_stats[login] = RepoContributorStats(login=login)

    # Compute normalization maxima over non-bot accounts so bots don't skew commit/merge scales
    human_stats = [
        st
        for st in all_stats.values()
        if not is_bot_account(st.login, st.user_type, config.extra_bot_patterns)
    ]
    max_merges = max((st.merged_prs_count for st in human_stats), default=0)
    max_commits = max((st.commit_count for st in human_stats), default=0)
    max_reviews = max(
        (st.reviews_given + st.changes_requested_given for st in human_stats),
        default=0,
    )
    # If CODEOWNERS only contains @org/team entries (no individual logins), redistribute its weight
    has_individual_codeowners = any(st.in_codeowners for st in human_stats)
    active_weights = dict(SIGNAL_WEIGHTS)
    if not has_individual_codeowners:
        active_weights["codeowners"] = 0.0
    total_w = sum(active_weights.values()) or 1.0
    active_weights = {k: v / total_w for k, v in active_weights.items()}

    excluded_set = set(config.exclude_users)
    profiles: dict[str, ContributorTrustProfile] = {}

    for login, st in sorted(all_stats.items()):
        override = config.users.get(login)
        bot = is_bot_account(st.login, st.user_type, config.extra_bot_patterns)

        if login in excluded_set or (override and override.trusted is False):
            profiles[login] = ContributorTrustProfile(
                login=login,
                trusted=False,
                is_bot=bot,
                excluded=True,
                exclusion_reason="explicitly_excluded",
                author_weight=0.0,
                tier="untrusted",
                override_applied=override is not None,
                best_association=st.best_association,
                in_codeowners=st.in_codeowners,
                codeowner_patterns=st.codeowner_patterns,
                signal_breakdown={},
                stats=st,
            )
            continue

        if bot and not (override and override.trusted is True):
            profiles[login] = ContributorTrustProfile(
                login=login,
                trusted=False,
                is_bot=True,
                excluded=True,
                exclusion_reason="bot_account",
                author_weight=0.0,
                tier="untrusted",
                override_applied=False,
                best_association=st.best_association,
                in_codeowners=st.in_codeowners,
                codeowner_patterns=st.codeowner_patterns,
                signal_breakdown={},
                stats=st,
            )
            continue

        assoc_sig = ASSOCIATION_SCORE.get(st.best_association, 0.0)
        merge_sig = _log_normalize(st.merged_prs_count, max_merges)
        codeowners_sig = 1.0 if st.in_codeowners else 0.0
        commit_sig = _log_normalize(st.commit_count, max_commits)
        review_sig = _log_normalize(st.reviews_given + st.changes_requested_given, max_reviews)

        raw_auto = (
            active_weights["association"] * assoc_sig
            + active_weights["merge_authority"] * merge_sig
            + active_weights["codeowners"] * codeowners_sig
            + active_weights["commit_activity"] * commit_sig
            + active_weights["review_activity"] * review_sig
        )
        auto_score = round(min(MAX_AUTO_AUTHOR_WEIGHT, max(0.0, raw_auto * MAX_AUTO_AUTHOR_WEIGHT)), 4)

        breakdown = {
            "association": round(assoc_sig, 4),
            "merge_authority": round(merge_sig, 4),
            "codeowners": round(codeowners_sig, 4),
            "commit_activity": round(commit_sig, 4),
            "review_activity": round(review_sig, 4),
            "auto_score": auto_score,
        }

        author_weight = auto_score
        override_applied = False
        explicit_allow = override is not None and (
            override.trusted is True or override.weight is not None or override.tier is not None
        )

        if override is not None:
            override_applied = True
            if override.weight is not None:
                author_weight = override.weight

        if config.require_allowlist:
            trusted = explicit_allow and author_weight > 0.0
        else:
            trusted = explicit_allow or (author_weight >= config.min_author_trust)

        if explicit_allow and override is not None and override.weight is None:
            if override.tier == "senior_engineer":
                author_weight = 1.0
            elif override.tier == "core_maintainer":
                author_weight = max(author_weight, 0.65)
            elif override.tier == "maintainer":
                author_weight = max(author_weight, 0.50)
            else:
                author_weight = max(author_weight, config.min_author_trust)

        author_weight = round(min(1.0, max(0.0, author_weight)), 4)

        if override is not None and override.tier is not None and trusted:
            tier: TrustTier = override.tier
        else:
            tier = _tier_from_weight(author_weight, trusted)

        profiles[login] = ContributorTrustProfile(
            login=login,
            trusted=trusted,
            is_bot=bot,
            excluded=not trusted,
            exclusion_reason=None if trusted else (
                "not_in_allowlist" if config.require_allowlist else "below_trust_threshold"
            ),
            author_weight=author_weight,
            tier=tier,
            override_applied=override_applied,
            best_association=st.best_association,
            in_codeowners=st.in_codeowners,
            codeowner_patterns=st.codeowner_patterns,
            signal_breakdown=breakdown,
            stats=st,
        )

    return profiles
