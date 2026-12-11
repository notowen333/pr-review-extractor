"""Historical GitHub PR scraper using GraphQL + REST APIs with local JSON caching."""

from __future__ import annotations

import base64
import logging
import os
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from pr_review_extractor.codeowners import parse_codeowners
from pr_review_extractor.config import ExtractorConfig
from pr_review_extractor.models import (
    AuthorAssociation,
    CodeownersRule,
    GitHubUser,
    RawIssueComment,
    RawPullRequest,
    RawReview,
    RawReviewComment,
    RawReviewThread,
    ScrapedRepository,
)

logger = logging.getLogger(__name__)

VALID_ASSOCIATIONS: set[str] = {
    "OWNER",
    "MEMBER",
    "COLLABORATOR",
    "CONTRIBUTOR",
    "FIRST_TIME_CONTRIBUTOR",
    "FIRST_TIMER",
    "MANNEQUIN",
    "NONE",
}

PR_LIST_QUERY = """
query HistoricalPullRequests(
  $owner: String!,
  $name: String!,
  $states: [PullRequestState!],
  $cursor: String,
  $pageSize: Int!
) {
  repository(owner: $owner, name: $name) {
    defaultBranchRef {
      name
    }
    pullRequests(
      states: $states,
      first: $pageSize,
      after: $cursor,
      orderBy: { field: UPDATED_AT, direction: DESC }
    ) {
      pageInfo {
        hasNextPage
        endCursor
      }
      nodes {
        number
        title
        body
        state
        isDraft
        url
        createdAt
        mergedAt
        closedAt
        baseRefName
        additions
        deletions
        authorAssociation
        author {
          login
          __typename
        }
        mergedBy {
          login
          __typename
        }
        labels(first: 20) {
          nodes {
            name
          }
        }
        files(first: 100) {
          nodes {
            path
          }
        }
        reviews(first: 100) {
          nodes {
            id
            state
            body
            submittedAt
            url
            authorAssociation
            author {
              login
              __typename
            }
          }
        }
        reviewThreads(first: 100) {
          nodes {
            id
            path
            line
            isResolved
            isOutdated
            comments(first: 50) {
              nodes {
                id
                body
                createdAt
                path
                line
                originalLine
                diffHunk
                url
                authorAssociation
                replyTo {
                  id
                }
                pullRequestReview {
                  state
                }
                author {
                  login
                  __typename
                }
              }
            }
          }
        }
        comments(first: 100) {
          nodes {
            id
            body
            createdAt
            url
            authorAssociation
            author {
              login
              __typename
            }
          }
        }
      }
    }
  }
}
"""


def resolve_github_token(explicit_token: str | None = None) -> str:
    """Resolve a GitHub API token from argument, environment, or `gh auth token`."""
    if explicit_token:
        return explicit_token.strip()
    for env_var in ("GITHUB_TOKEN", "GH_TOKEN"):
        val = os.environ.get(env_var)
        if val and val.strip():
            return val.strip()
    try:
        proc = subprocess.run(
            ["gh", "auth", "token"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        token = proc.stdout.strip()
        if token:
            return token
    except (FileNotFoundError, subprocess.SubprocessError):
        pass
    raise RuntimeError(
        "No GitHub token found. Set GITHUB_TOKEN / GH_TOKEN, pass --github-token, "
        "or authenticate with `gh auth login`."
    )


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    normalized = ts.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt


def _coerce_association(raw: str | None) -> AuthorAssociation:
    if raw and raw in VALID_ASSOCIATIONS:
        return raw  # type: ignore[return-value]
    return "NONE"


def _parse_user(
    node: dict[str, Any] | None,
    association: str | None = None,
) -> GitHubUser:
    if not node or not node.get("login"):
        return GitHubUser(
            login="ghost",
            user_type="Mannequin",
            author_association=_coerce_association(association),
        )
    typename = str(node.get("__typename") or "User")
    return GitHubUser(
        login=str(node["login"]),
        user_type=typename,
        author_association=_coerce_association(association),
    )


class GitHubHistoricalScraper:
    """Scrapes historical PRs, reviews, threads, CODEOWNERS, and contributor stats."""

    def __init__(
        self,
        config: ExtractorConfig,
        token: str | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.config = config
        self.api_base = config.scrape.github_api_base.rstrip("/")
        self._owns_client = client is None
        if client is not None:
            self._client = client
        else:
            resolved = resolve_github_token(token)
            self._client = httpx.Client(
                base_url=self.api_base,
                headers={
                    "Authorization": f"Bearer {resolved}",
                    "Accept": "application/vnd.github+json",
                    "X-GitHub-Api-Version": "2022-11-28",
                    "User-Agent": "pr-review-extractor/0.1.0",
                },
                timeout=30.0,
            )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> GitHubHistoricalScraper:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _request_with_retry(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        max_retries: int = 4,
    ) -> httpx.Response:
        delay = 1.5
        for attempt in range(max_retries):
            response = self._client.request(method, path, json=json_body, params=params)
            if response.status_code in (429, 502, 503, 504):
                retry_after = response.headers.get("Retry-After")
                sleep_s = float(retry_after) if retry_after and retry_after.isdigit() else delay
                logger.warning("GitHub %s on %s; retrying in %.1fs", response.status_code, path, sleep_s)
                time.sleep(min(sleep_s, 30.0))
                delay *= 2
                continue
            if response.status_code == 403 and response.headers.get("X-RateLimit-Remaining") == "0":
                reset_epoch = response.headers.get("X-RateLimit-Reset")
                wait_s = max(1.0, float(reset_epoch) - time.time()) if reset_epoch else delay
                if attempt + 1 < max_retries and wait_s <= 60:
                    logger.warning("GitHub rate limit reached; sleeping %.1fs", wait_s)
                    time.sleep(wait_s)
                    continue
            return response
        return response

    def fetch_codeowners(self) -> list[CodeownersRule]:
        """Fetch and parse CODEOWNERS from standard GitHub locations."""
        for candidate in (".github/CODEOWNERS", "CODEOWNERS", "docs/CODEOWNERS"):
            resp = self._request_with_retry(
                "GET",
                f"/repos/{self.config.owner}/{self.config.repo_name}/contents/{candidate}",
            )
            if resp.status_code == 200:
                payload = resp.json()
                encoded = payload.get("content", "")
                if encoded:
                    decoded = base64.b64decode(encoded).decode("utf-8", errors="replace")
                    return parse_codeowners(decoded)
        return []

    def fetch_contributor_commits(self, max_pages: int = 5) -> dict[str, int]:
        """Fetch repository commit counts per contributor via REST API."""
        commits: dict[str, int] = {}
        for page in range(1, max_pages + 1):
            resp = self._request_with_retry(
                "GET",
                f"/repos/{self.config.owner}/{self.config.repo_name}/contributors",
                params={"per_page": 100, "page": page},
            )
            if resp.status_code != 200:
                logger.debug("Contributors endpoint returned %s", resp.status_code)
                break
            rows = resp.json()
            if not isinstance(rows, list) or not rows:
                break
            for row in rows:
                login = row.get("login")
                if login:
                    commits[str(login).lower()] = int(row.get("contributions", 0))
            if len(rows) < 100:
                break
        return commits

    def fetch_collaborators(self) -> list[str]:
        """Fetch repository collaborators (gracefully skips if token lacks push/admin scope)."""
        resp = self._request_with_retry(
            "GET",
            f"/repos/{self.config.owner}/{self.config.repo_name}/collaborators",
            params={"per_page": 100, "affiliation": "all"},
        )
        if resp.status_code != 200:
            return []
        rows = resp.json()
        if not isinstance(rows, list):
            return []
        return [str(r["login"]).lower() for r in rows if r.get("login")]

    def _parse_pr_node(self, node: dict[str, Any]) -> RawPullRequest:
        max_hunk = self.config.scrape.max_diff_hunk_chars
        reviews: list[RawReview] = []
        for r in (node.get("reviews") or {}).get("nodes") or []:
            if not r:
                continue
            submitted = _parse_iso(r.get("submittedAt")) or _parse_iso(node["createdAt"])
            assert submitted is not None
            reviews.append(
                RawReview(
                    id=str(r["id"]),
                    author=_parse_user(r.get("author"), r.get("authorAssociation")),
                    state=str(r.get("state") or "COMMENTED"),
                    body=str(r.get("body") or ""),
                    submitted_at=submitted,
                    url=str(r.get("url") or ""),
                )
            )

        threads: list[RawReviewThread] = []
        for t in (node.get("reviewThreads") or {}).get("nodes") or []:
            if not t:
                continue
            raw_comments: list[RawReviewComment] = []
            thread_review_state = "COMMENTED"
            for c in (t.get("comments") or {}).get("nodes") or []:
                if not c:
                    continue
                created = _parse_iso(c.get("createdAt")) or _parse_iso(node["createdAt"])
                assert created is not None
                pr_review = c.get("pullRequestReview") or {}
                if pr_review.get("state") and thread_review_state == "COMMENTED":
                    thread_review_state = str(pr_review["state"])
                diff_hunk = str(c.get("diffHunk") or "")
                if len(diff_hunk) > max_hunk:
                    # Keep the tail of the diff hunk (closest to the commented line)
                    diff_hunk = "...[truncated]\n" + diff_hunk[-max_hunk:]
                raw_comments.append(
                    RawReviewComment(
                        id=str(c["id"]),
                        author=_parse_user(c.get("author"), c.get("authorAssociation")),
                        body=str(c.get("body") or ""),
                        created_at=created,
                        path=c.get("path") or t.get("path"),
                        line=c.get("line") or t.get("line"),
                        original_line=c.get("originalLine"),
                        diff_hunk=diff_hunk,
                        url=str(c.get("url") or ""),
                        reply_to_id=(c.get("replyTo") or {}).get("id"),
                    )
                )
            if raw_comments:
                threads.append(
                    RawReviewThread(
                        id=str(t["id"]),
                        path=t.get("path"),
                        line=t.get("line"),
                        is_resolved=bool(t.get("isResolved", False)),
                        is_outdated=bool(t.get("isOutdated", False)),
                        review_state=thread_review_state,
                        comments=raw_comments,
                    )
                )

        issue_comments: list[RawIssueComment] = []
        if self.config.scrape.include_issue_comments:
            for ic in (node.get("comments") or {}).get("nodes") or []:
                if not ic:
                    continue
                created = _parse_iso(ic.get("createdAt")) or _parse_iso(node["createdAt"])
                assert created is not None
                issue_comments.append(
                    RawIssueComment(
                        id=str(ic["id"]),
                        author=_parse_user(ic.get("author"), ic.get("authorAssociation")),
                        body=str(ic.get("body") or ""),
                        created_at=created,
                        url=str(ic.get("url") or ""),
                    )
                )

        created_at = _parse_iso(node["createdAt"])
        assert created_at is not None

        merged_by_node = node.get("mergedBy")
        merged_by = _parse_user(merged_by_node, "COLLABORATOR") if merged_by_node else None

        return RawPullRequest(
            number=int(node["number"]),
            title=str(node.get("title") or ""),
            body=str(node.get("body") or ""),
            state=str(node.get("state") or "CLOSED"),
            is_draft=bool(node.get("isDraft", False)),
            url=str(node.get("url") or ""),
            author=_parse_user(node.get("author"), node.get("authorAssociation")),
            merged_by=merged_by,
            created_at=created_at,
            merged_at=_parse_iso(node.get("mergedAt")),
            closed_at=_parse_iso(node.get("closedAt")),
            base_ref=str(node.get("baseRefName") or "main"),
            labels=[
                str(lbl["name"])
                for lbl in ((node.get("labels") or {}).get("nodes") or [])
                if lbl and lbl.get("name")
            ],
            changed_files=[
                str(f["path"])
                for f in ((node.get("files") or {}).get("nodes") or [])
                if f and f.get("path")
            ],
            additions=int(node.get("additions") or 0),
            deletions=int(node.get("deletions") or 0),
            reviews=reviews,
            review_threads=threads,
            issue_comments=issue_comments,
        )

    def scrape(self) -> ScrapedRepository:
        """Scrape historical PRs + repository trust metadata."""
        since_dt = _parse_iso(self.config.scrape.since)
        until_dt = _parse_iso(self.config.scrape.until)
        max_prs = self.config.scrape.max_prs

        codeowners = self.fetch_codeowners()
        contributor_commits = self.fetch_contributor_commits()
        collaborators = self.fetch_collaborators()

        pull_requests: list[RawPullRequest] = []
        default_branch = "main"
        cursor: str | None = None

        while max_prs is None or len(pull_requests) < max_prs:
            page_size = 25 if max_prs is None else min(25, max_prs - len(pull_requests))
            resp = self._request_with_retry(
                "POST",
                "/graphql",
                json_body={
                    "query": PR_LIST_QUERY,
                    "variables": {
                        "owner": self.config.owner,
                        "name": self.config.repo_name,
                        "states": self.config.scrape.states,
                        "cursor": cursor,
                        "pageSize": page_size,
                    },
                },
            )
            resp.raise_for_status()
            body = resp.json()
            if body.get("errors"):
                raise RuntimeError(f"GitHub GraphQL errors: {body['errors']}")

            repo_data = (body.get("data") or {}).get("repository")
            if not repo_data:
                raise RuntimeError(f"Repository {self.config.repo!r} not found or inaccessible.")

            branch_ref = repo_data.get("defaultBranchRef") or {}
            if branch_ref.get("name"):
                default_branch = str(branch_ref["name"])

            pr_conn = repo_data.get("pullRequests") or {}
            nodes = pr_conn.get("nodes") or []
            if not nodes:
                break

            reached_before_since = False
            for node in nodes:
                if not node:
                    continue
                pr = self._parse_pr_node(node)
                if self.config.scrape.skip_drafts and pr.is_draft:
                    continue
                ref_ts = pr.merged_at or pr.closed_at or pr.created_at
                if until_dt and ref_ts > until_dt:
                    continue
                if since_dt and ref_ts < since_dt:
                    reached_before_since = True
                    continue
                pull_requests.append(pr)
                if max_prs is not None and len(pull_requests) >= max_prs:
                    break

            page_info = pr_conn.get("pageInfo") or {}
            if reached_before_since or not page_info.get("hasNextPage"):
                break
            cursor = page_info.get("endCursor")
            if not cursor:
                break

        return ScrapedRepository(
            repo=self.config.repo,
            scraped_at=datetime.now(UTC),
            default_branch=default_branch,
            codeowners_rules=codeowners,
            contributor_commits=contributor_commits,
            collaborator_logins=collaborators,
            pull_requests=pull_requests,
        )


def default_cache_path(config: ExtractorConfig) -> Path:
    safe_repo = config.repo.replace("/", "__")
    return Path(config.scrape.cache_dir) / f"{safe_repo}.scraped.json"


def save_scraped_repo(scraped: ScrapedRepository, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(scraped.model_dump_json(indent=2), encoding="utf-8")
    return out


def load_scraped_repo(path: str | Path) -> ScrapedRepository:
    return ScrapedRepository.model_validate_json(Path(path).read_text(encoding="utf-8"))
