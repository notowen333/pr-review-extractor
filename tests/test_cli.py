"""End-to-end CLI smoke tests using Typer CliRunner (no external network calls)."""

from datetime import UTC, datetime
from pathlib import Path

from typer.testing import CliRunner

from pr_review_extractor.cli import app
from pr_review_extractor.models import (
    CodeownersRule,
    GitHubUser,
    RawPullRequest,
    RawReviewComment,
    RawReviewThread,
    ScrapedRepository,
)
from pr_review_extractor.scraper import save_scraped_repo

runner = CliRunner()
ROOT = Path(__file__).resolve().parent.parent
HARNESS_CONFIG = ROOT / "configs" / "harness-sdk.yaml"


def test_cli_setup_memory_dry_run_and_iam_policy() -> None:
    res = runner.invoke(app, ["setup-memory", "-c", str(HARNESS_CONFIG), "--dry-run"])
    assert res.exit_code == 0, res.output
    assert "pr_review_standards" in res.output
    assert "maintainer_preferences" in res.output
    assert "review_waiver" in res.output
    assert "sdk_language" in res.output

    iam_res = runner.invoke(app, ["iam-policy", "-c", str(HARNESS_CONFIG), "--account-id", "123456789012"])
    assert iam_res.exit_code == 0, iam_res.output
    assert "bedrock-agentcore.amazonaws.com" in iam_res.output


def test_cli_score_and_ingest_dry_run_from_cache(tmp_path: Path) -> None:
    now = datetime(2026, 11, 25, tzinfo=UTC)
    alice = GitHubUser(login="alice", author_association="OWNER")
    dev = GitHubUser(login="dev1", author_association="CONTRIBUTOR")
    scraped = ScrapedRepository(
        repo="strands-agents/harness-SDK",
        scraped_at=now,
        codeowners_rules=[CodeownersRule(pattern="/src/", owners=["alice"])],
        contributor_commits={"alice": 150, "dev1": 5},
        pull_requests=[
            RawPullRequest(
                number=7,
                title="Improve tool error wrapping",
                state="MERGED",
                author=dev,
                merged_by=alice,
                created_at=now,
                merged_at=now,
                review_threads=[
                    RawReviewThread(
                        id="T7",
                        path="src/harness/tools.py",
                        line=19,
                        review_state="CHANGES_REQUESTED",
                        comments=[
                            RawReviewComment(
                                id="C7",
                                author=alice,
                                body=(
                                    "Please wrap tool invocation errors in `HarnessToolError` and preserve "
                                    "the original exception chain with `raise ... from exc` because callers "
                                    "inspect `__cause__` during retry handling."
                                ),
                                created_at=now,
                                path="src/harness/tools.py",
                                line=19,
                            )
                        ],
                    )
                ],
            )
        ],
    )
    scraped_file = tmp_path / "scraped.json"
    report_file = tmp_path / "report.json"
    events_file = tmp_path / "events.json"
    save_scraped_repo(scraped, scraped_file)

    score_res = runner.invoke(
        app,
        ["score", "-c", str(HARNESS_CONFIG), "--no-decider", "-i", str(scraped_file), "-o", str(report_file)],
    )
    assert score_res.exit_code == 0, score_res.output
    assert report_file.exists()
    assert "alice" in score_res.output

    ingest_res = runner.invoke(
        app,
        [
            "ingest",
            "-c",
            str(HARNESS_CONFIG),
            "-i",
            str(report_file),
            "--dry-run",
            "--export-events",
            str(events_file),
        ],
    )
    assert ingest_res.exit_code == 0, ingest_res.output
    assert events_file.exists()
    assert "DRY RUN" in ingest_res.output
