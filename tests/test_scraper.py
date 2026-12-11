"""Tests for the GitHub historical PR scraper using mocked HTTP responses."""

import base64
from pathlib import Path

from pytest_httpx import HTTPXMock

from pr_review_extractor.config import ExtractorConfig
from pr_review_extractor.scraper import (
    GitHubHistoricalScraper,
    load_scraped_repo,
    save_scraped_repo,
)


def test_scraper_fetches_graphql_prs_codeowners_and_stats(
    httpx_mock: HTTPXMock,
    tmp_path: Path,
) -> None:
    codeowners_b64 = base64.b64encode(b"* @alice\n/src/ @bob\n").decode("ascii")
    httpx_mock.add_response(
        method="GET",
        url="https://api.github.com/repos/strands-agents/harness-SDK/contents/.github/CODEOWNERS",
        json={"content": codeowners_b64},
    )
    httpx_mock.add_response(
        method="GET",
        url="https://api.github.com/repos/strands-agents/harness-SDK/contributors?per_page=100&page=1",
        json=[{"login": "alice", "contributions": 140}, {"login": "bob", "contributions": 65}],
    )
    # Collaborators endpoint returns 403 for read-only tokens -> gracefully returns []
    httpx_mock.add_response(
        method="GET",
        url="https://api.github.com/repos/strands-agents/harness-SDK/collaborators?per_page=100&affiliation=all",
        status_code=403,
        json={"message": "Must have push access"},
    )
    httpx_mock.add_response(
        method="POST",
        url="https://api.github.com/graphql",
        json={
            "data": {
                "repository": {
                    "defaultBranchRef": {"name": "main"},
                    "pullRequests": {
                        "pageInfo": {"hasNextPage": False, "endCursor": None},
                        "nodes": [
                            {
                                "number": 42,
                                "title": "Add async streaming hook",
                                "body": "Adds lifecycle hook",
                                "state": "MERGED",
                                "isDraft": False,
                                "url": "https://github.com/strands-agents/harness-SDK/pull/42",
                                "createdAt": "2026-10-01T12:00:00Z",
                                "mergedAt": "2026-10-02T15:00:00Z",
                                "closedAt": "2026-10-02T15:00:00Z",
                                "baseRefName": "main",
                                "additions": 120,
                                "deletions": 15,
                                "authorAssociation": "CONTRIBUTOR",
                                "author": {"login": "dev1", "__typename": "User"},
                                "mergedBy": {"login": "alice", "__typename": "User"},
                                "labels": {"nodes": [{"name": "enhancement"}]},
                                "files": {"nodes": [{"path": "src/harness/hooks.py"}]},
                                "reviews": {
                                    "nodes": [
                                        {
                                            "id": "R1",
                                            "state": "CHANGES_REQUESTED",
                                            "body": "Please ensure exceptions from hooks propagate cleanly.",
                                            "submittedAt": "2026-10-01T18:00:00Z",
                                            "url": "https://github.com/strands-agents/harness-SDK/pull/42#pullrequestreview-1",
                                            "authorAssociation": "OWNER",
                                            "author": {"login": "alice", "__typename": "User"},
                                        }
                                    ]
                                },
                                "reviewThreads": {
                                    "nodes": [
                                        {
                                            "id": "T1",
                                            "path": "src/harness/hooks.py",
                                            "line": 28,
                                            "isResolved": True,
                                            "isOutdated": False,
                                            "comments": {
                                                "nodes": [
                                                    {
                                                        "id": "C1",
                                                        "body": "Avoid swallowing `CancelledError` inside hook dispatch because callers rely on task cancellation.",
                                                        "createdAt": "2026-10-01T17:55:00Z",
                                                        "path": "src/harness/hooks.py",
                                                        "line": 28,
                                                        "originalLine": 28,
                                                        "diffHunk": "@@ -25,3 +25,5 @@\n+except Exception:\n+    pass",
                                                        "url": "https://github.com/strands-agents/harness-SDK/pull/42#discussion_r1",
                                                        "authorAssociation": "OWNER",
                                                        "replyTo": None,
                                                        "pullRequestReview": {"state": "CHANGES_REQUESTED"},
                                                        "author": {"login": "alice", "__typename": "User"},
                                                    }
                                                ]
                                            },
                                        }
                                    ]
                                },
                                "comments": {"nodes": []},
                            },
                            {
                                "number": 41,
                                "title": "WIP draft PR",
                                "body": "",
                                "state": "CLOSED",
                                "isDraft": True,
                                "url": "https://github.com/strands-agents/harness-SDK/pull/41",
                                "createdAt": "2026-09-25T10:00:00Z",
                                "mergedAt": None,
                                "closedAt": "2026-09-26T10:00:00Z",
                                "baseRefName": "main",
                                "additions": 5,
                                "deletions": 0,
                                "authorAssociation": "NONE",
                                "author": {"login": "dev2", "__typename": "User"},
                                "mergedBy": None,
                                "labels": {"nodes": []},
                                "files": {"nodes": []},
                                "reviews": {"nodes": []},
                                "reviewThreads": {"nodes": []},
                                "comments": {"nodes": []},
                            },
                        ],
                    },
                }
            }
        },
    )

    cfg = ExtractorConfig(repo="strands-agents/harness-SDK")
    with GitHubHistoricalScraper(cfg, token="fake-token") as scraper:
        scraped = scraper.scrape()

    assert scraped.repo == "strands-agents/harness-SDK"
    assert len(scraped.codeowners_rules) == 2
    assert scraped.contributor_commits == {"alice": 140, "bob": 65}
    # Draft PR #41 skipped
    assert [pr.number for pr in scraped.pull_requests] == [42]
    assert scraped.pull_requests[0].review_threads[0].review_state == "CHANGES_REQUESTED"

    # Roundtrip cache persistence
    cache_file = tmp_path / "scraped.json"
    save_scraped_repo(scraped, cache_file)
    reloaded = load_scraped_repo(cache_file)
    assert reloaded.pull_requests[0].number == 42
    assert reloaded.codeowners_rules[1].owners == ["bob"]
