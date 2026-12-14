"""Typer + Rich CLI for pr-review-extractor."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.table import Table

from pr_review_extractor.backtest import (
    DEFAULT_JUDGE_MODEL,
    Judge,
    dump,
    render_markdown,
    run_applicability,
    run_backtest,
    split_report,
)
from pr_review_extractor.config import ExtractorConfig, load_config
from pr_review_extractor.decider import (
    BedrockDeciderClient,
    StrandsDeciderClient,
    delete_sagemaker_endpoint_resources,
    managed_decider_endpoint,
)
from pr_review_extractor.ingestor import (
    AgentCoreReviewIngestor,
    dedup_memory_records,
    module_for_path,
    prepare_memory_events,
)
from pr_review_extractor.memory_config import (
    build_create_memory_payload,
    build_execution_role_policies,
)
from pr_review_extractor.models import ScoringReport
from pr_review_extractor.provisioner import AgentCoreMemoryProvisioner
from pr_review_extractor.scraper import (
    GitHubHistoricalScraper,
    default_cache_path,
    load_scraped_repo,
    save_scraped_repo,
)
from pr_review_extractor.weighting import score_repository_reviews

app = typer.Typer(
    name="pr-review-extractor",
    help="Extract weighted historical PR review knowledge from trusted maintainers into Bedrock AgentCore Memory.",
    no_args_is_help=True,
)
console = Console()


def _load_cfg(
    config_path: Path,
    repo: str | None = None,
    region: str | None = None,
    role_arn: str | None = None,
) -> ExtractorConfig:
    cfg = load_config(config_path)
    if repo:
        cfg = cfg.model_copy(update={"repo": repo})
    if region:
        cfg = cfg.model_copy(update={"memory": cfg.memory.model_copy(update={"region": region})})
    if role_arn:
        cfg = cfg.model_copy(
            update={"memory": cfg.memory.model_copy(update={"memory_execution_role_arn": role_arn})}
        )
    return cfg


def _default_report_path(cfg: ExtractorConfig) -> Path:
    safe_repo = cfg.repo.replace("/", "__")
    return Path(cfg.scrape.cache_dir) / f"{safe_repo}.scored.json"


def _default_events_path(cfg: ExtractorConfig) -> Path:
    safe_repo = cfg.repo.replace("/", "__")
    return Path(cfg.scrape.cache_dir) / f"{safe_repo}.events.json"


def _default_decider_cache_path(cfg: ExtractorConfig) -> Path:
    safe_repo = cfg.repo.replace("/", "__")
    return Path(cfg.scrape.cache_dir) / f"{safe_repo}.decider_cache.{cfg.decider.provider}.json"


def _apply_decider_overrides(
    cfg: ExtractorConfig,
    *,
    use_decider: bool | None = None,
    decider_provider: str | None = None,
    decider_region: str | None = None,
    decider_endpoint: str | None = None,
    ephemeral_decider: bool | None = None,
    sagemaker_role_arn: str | None = None,
) -> ExtractorConfig:
    updates: dict[str, object] = {}
    if use_decider is not None:
        updates["enabled"] = use_decider
    if decider_provider is not None:
        updates["enabled"] = True
        updates["provider"] = decider_provider
    if decider_region is not None:
        updates["region"] = decider_region
    if decider_endpoint is not None:
        updates["enabled"] = True
        updates["provider"] = "sagemaker"
        updates["endpoint_name"] = decider_endpoint
    if ephemeral_decider is not None:
        updates["ephemeral"] = ephemeral_decider
        if ephemeral_decider:
            updates["enabled"] = True
            updates["provider"] = "sagemaker"
    if sagemaker_role_arn is not None:
        updates["sagemaker_execution_role_arn"] = sagemaker_role_arn
    if not updates:
        return cfg
    return cfg.model_copy(update={"decider": cfg.decider.model_copy(update=updates)})


def _score_with_optional_decider(scraped: Any, cfg: ExtractorConfig) -> ScoringReport:
    if not cfg.decider.enabled:
        return score_repository_reviews(scraped, cfg)

    cache_path = cfg.decider.cache_path or str(_default_decider_cache_path(cfg))

    if cfg.decider.provider == "bedrock":
        console.print(
            f"Scoring candidates with Bedrock decider [bold]{cfg.decider.bedrock_model_id}[/bold] "
            f"(region={cfg.decider.region})..."
        )
        client = BedrockDeciderClient(cfg.decider, cache_path=cache_path)
        return score_repository_reviews(scraped, cfg, decider_client=client)

    if cfg.decider.ephemeral and not cfg.decider.endpoint_name:
        console.print(
            f"[bold cyan]Deploying ephemeral Strands Decider v2 endpoint[/bold cyan] "
            f"(model={cfg.decider.jumpstart_model_id}, instance={cfg.decider.instance_type}) — "
            "will auto-delete on exit..."
        )
    with managed_decider_endpoint(cfg.decider) as endpoint_name:
        console.print(f"Scoring candidates with Strands Decider endpoint [bold]{endpoint_name}[/bold]...")
        client = StrandsDeciderClient(cfg.decider, endpoint_name, cache_path=cache_path)
        return score_repository_reviews(scraped, cfg, decider_client=client)


def _print_scoring_summary(report: ScoringReport, top_n: int = 12) -> None:
    console.print(
        f"\n[bold]Repository:[/bold] {report.repo} | "
        f"[bold]PRs scanned:[/bold] {report.total_prs_scanned} | "
        f"[bold]Candidates:[/bold] {report.total_candidate_units} | "
        f"[bold green]Kept weighted units:[/bold green] {report.kept_units_count}"
    )

    if report.dropped_reasons:
        drop_parts = ", ".join(f"{k}={v}" for k, v in sorted(report.dropped_reasons.items()))
        console.print(f"[dim]Dropped breakdown: {drop_parts}[/dim]")

    trust_table = Table(title="Trusted Contributors (Author Weights)")
    trust_table.add_column("Login", style="cyan")
    trust_table.add_column("Tier", style="magenta")
    trust_table.add_column("Weight", justify="right", style="green")
    trust_table.add_column("Assoc")
    trust_table.add_column("CODEOWNER", justify="center")
    trust_table.add_column("Merges", justify="right")
    trust_table.add_column("Commits", justify="right")
    trust_table.add_column("Reviews", justify="right")

    for prof in report.trusted_contributors[:20]:
        trust_table.add_row(
            prof.login,
            prof.tier,
            f"{prof.author_weight:.2f}",
            prof.best_association,
            "yes" if prof.in_codeowners else "-",
            str(prof.stats.merged_prs_count),
            str(prof.stats.commit_count),
            str(prof.stats.reviews_given),
        )
    console.print(trust_table)

    units_table = Table(title=f"Top {min(top_n, len(report.scored_units))} Weighted Review Units")
    units_table.add_column("PR", justify="right", style="cyan")
    units_table.add_column("Author")
    units_table.add_column("Tier", style="magenta")
    units_table.add_column("AuthW", justify="right")
    units_table.add_column("HW", justify="right")
    units_table.add_column("Final", justify="right", style="bold green")
    units_table.add_column("Kind")
    units_table.add_column("Excerpt")

    for u in report.scored_units[:top_n]:
        excerpt = " ".join(u.primary_body.split())[:72]
        if len(u.primary_body) > 72:
            excerpt += "..."
        units_table.add_row(
            f"#{u.pr_number}",
            u.primary_author,
            u.trust_tier,
            f"{u.author_weight:.2f}",
            f"{u.handwritten_score:.2f}",
            f"{u.combined_weight:.2f}",
            u.kind,
            excerpt,
        )
    console.print(units_table)


@app.command("iam-policy")
def iam_policy_cmd(
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to YAML config file.")],
    account_id: Annotated[str, typer.Option("--account-id", help="AWS account ID.")] = "<AWS_ACCOUNT_ID>",
) -> None:
    """Print minimal IAM trust & permissions policies for custom AgentCore Memory strategies."""
    cfg = _load_cfg(config)
    policies = build_execution_role_policies(cfg.memory, account_id=account_id)
    console.print_json(json.dumps(policies, indent=2))


@app.command("setup-memory")
def setup_memory_cmd(
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to YAML config file.")],
    region: Annotated[str | None, typer.Option("--region", help="Override AWS region.")] = None,
    role_arn: Annotated[str | None, typer.Option("--role-arn", help="Override memoryExecutionRoleArn.")] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Print CreateMemory payload without calling AWS.")] = False,
    wait: Annotated[bool, typer.Option("--wait/--no-wait", help="Wait for memory resource to become ACTIVE.")] = True,
    reuse_existing: Annotated[bool, typer.Option("--reuse-existing/--force-create", help="Reuse memory with matching name if present.")] = True,
    name: Annotated[str | None, typer.Option("--name", help="Override memory.memory_name (e.g. a fresh rebuild or backtest memory).")] = None,
    attach_to: Annotated[str | None, typer.Option("--attach-to", help="Add our strategies to this existing memory ID instead of creating a memory.")] = None,
) -> None:
    """Provision (or preview) the domain-configured Bedrock AgentCore Memory resource."""
    cfg = _load_cfg(config, region=region, role_arn=role_arn)
    if name:
        cfg = cfg.model_copy(update={"memory": cfg.memory.model_copy(update={"memory_name": name})})
    if attach_to:
        provisioner = AgentCoreMemoryProvisioner(cfg.memory)
        if dry_run:
            console.print("[bold yellow]DRY RUN: UpdateMemory payload[/bold yellow]")
            console.print_json(json.dumps(provisioner.build_attach_payload(attach_to), indent=2))
            return
        mem = provisioner.attach_to_existing(attach_to, wait=wait)
        names = ", ".join(s.get("name", "?") for s in mem.get("strategies") or [])
        console.print(
            f"[bold green]Strategies attached:[/bold green] id={mem.get('id')} "
            f"status={mem.get('status')} strategies=[{names}]"
        )
        console.print(f"Ingest with: --memory-id {attach_to}")
        return
    if dry_run:
        # Allow dry-run preview even if role_arn is still a placeholder
        preview_cfg = cfg.memory
        if preview_cfg.strategy_mode == "custom" and not preview_cfg.memory_execution_role_arn:
            preview_cfg = preview_cfg.model_copy(
                update={
                    "memory_execution_role_arn": (
                        "arn:aws:iam::<AWS_ACCOUNT_ID>:role/BedrockAgentCoreMemoryExecutionRole"
                    )
                }
            )
        payload = build_create_memory_payload(preview_cfg)
        console.print("[bold yellow]DRY RUN: CreateMemory payload[/bold yellow]")
        console.print_json(json.dumps(payload, indent=2))
        return

    provisioner = AgentCoreMemoryProvisioner(cfg.memory)
    mem = provisioner.ensure_memory(wait=wait, reuse_existing=reuse_existing)
    console.print(
        f"[bold green]AgentCore Memory ready:[/bold green] "
        f"name={mem.get('name')} id={mem.get('id')} status={mem.get('status')}"
    )
    console.print(f"ARN: {mem.get('arn')}")


@app.command("scrape")
def scrape_cmd(
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to YAML config file.")],
    repo: Annotated[str | None, typer.Option("--repo", help="Override owner/repo.")] = None,
    max_prs: Annotated[int | None, typer.Option("--max-prs", help="Override max historical PRs.")] = None,
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Output JSON cache path.")] = None,
    github_token: Annotated[str | None, typer.Option("--github-token", envvar="GITHUB_TOKEN", help="GitHub API token.")] = None,
) -> None:
    """Scrape historical PRs, review threads, CODEOWNERS, and contributor stats from GitHub."""
    cfg = _load_cfg(config, repo=repo)
    if max_prs is not None:
        cfg = cfg.model_copy(update={"scrape": cfg.scrape.model_copy(update={"max_prs": max_prs})})

    out_path = output or default_cache_path(cfg)
    limit_str = "all" if cfg.scrape.max_prs is None else str(cfg.scrape.max_prs)
    console.print(f"Scraping historical PRs from [bold]{cfg.repo}[/bold] (max_prs={limit_str})...")
    with GitHubHistoricalScraper(cfg, token=github_token) as scraper:
        scraped = scraper.scrape()

    saved = save_scraped_repo(scraped, out_path)
    console.print(
        f"[bold green]Saved snapshot:[/bold green] {saved} "
        f"(PRs={len(scraped.pull_requests)}, CODEOWNERS rules={len(scraped.codeowners_rules)}, "
        f"contributors={len(scraped.contributor_commits)})"
    )


@app.command("score")
def score_cmd(
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to YAML config file.")],
    repo: Annotated[str | None, typer.Option("--repo", help="Override owner/repo.")] = None,
    input_path: Annotated[Path | None, typer.Option("--input", "-i", help="Scraped JSON snapshot path.")] = None,
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Scored report JSON output path.")] = None,
    use_decider: Annotated[bool | None, typer.Option("--decider/--no-decider", help="Enable or disable Stage-2 classifier.")] = None,
    decider_provider: Annotated[str | None, typer.Option("--decider-provider", help="bedrock | sagemaker")] = None,
    decider_region: Annotated[str | None, typer.Option("--decider-region", help="Override AWS region for Stage-2 decider (e.g. us-west-2 for SageMaker).")] = None,
    decider_endpoint: Annotated[str | None, typer.Option("--decider-endpoint", help="Existing Strands Decider SageMaker endpoint name.")] = None,
    ephemeral_decider: Annotated[bool | None, typer.Option("--ephemeral-decider/--no-ephemeral-decider", help="Auto-deploy and delete a temporary JumpStart Decider endpoint for this run.")] = None,
    sagemaker_role_arn: Annotated[str | None, typer.Option("--sagemaker-role-arn", help="SageMaker execution role ARN for ephemeral JumpStart deployment.")] = None,
    top: Annotated[int, typer.Option("--top", help="Number of top weighted units to display.")] = 12,
) -> None:
    """Run contributor trust scoring and hand-written feedback weighting on a scraped snapshot."""
    cfg = _load_cfg(config, repo=repo)
    cfg = _apply_decider_overrides(
        cfg,
        use_decider=use_decider,
        decider_provider=decider_provider,
        decider_region=decider_region,
        decider_endpoint=decider_endpoint,
        ephemeral_decider=ephemeral_decider,
        sagemaker_role_arn=sagemaker_role_arn,
    )
    src = input_path or default_cache_path(cfg)
    scraped = load_scraped_repo(src)
    report = _score_with_optional_decider(scraped, cfg)

    out_path = output or _default_report_path(cfg)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    _print_scoring_summary(report, top_n=top)
    console.print(f"\n[bold green]Saved scoring report:[/bold green] {out_path}")


@app.command("decider-cleanup")
def decider_cleanup_cmd(
    endpoint: Annotated[str, typer.Option("--endpoint", help="SageMaker endpoint name to delete.")],
    region: Annotated[str, typer.Option("--region", help="AWS region.")] = "us-east-1",
) -> None:
    """Safety cleanup: delete a Strands Decider SageMaker endpoint, its config, and model."""
    deleted = delete_sagemaker_endpoint_resources(endpoint, region)
    console.print_json(json.dumps(deleted, indent=2))


@app.command("ingest")
def ingest_cmd(
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to YAML config file.")],
    repo: Annotated[str | None, typer.Option("--repo", help="Override owner/repo.")] = None,
    region: Annotated[str | None, typer.Option("--region", help="Override AWS region.")] = None,
    input_path: Annotated[Path | None, typer.Option("--input", "-i", help="Scored report JSON path.")] = None,
    memory_id: Annotated[str | None, typer.Option("--memory-id", help="Target AgentCore Memory ID.")] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Prepare & export events without calling AWS.")] = False,
    export_events: Annotated[Path | None, typer.Option("--export-events", help="Save prepared CreateEvent payloads to JSON.")] = None,
    replace: Annotated[bool, typer.Option("--replace", help="Rebuild in place: delete this repo's records and events in the memory, then re-ingest (memory ID unchanged).")] = False,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Skip the --replace confirmation.")] = False,
) -> None:
    """Ingest weighted historical PR review sessions into Bedrock AgentCore Memory."""
    cfg = _load_cfg(config, repo=repo, region=region)
    src = input_path or _default_report_path(cfg)
    report = ScoringReport.model_validate_json(src.read_text(encoding="utf-8"))
    events = prepare_memory_events(report, cfg)

    if export_events or dry_run:
        export_path = export_events or _default_events_path(cfg)
        export_path.parent.mkdir(parents=True, exist_ok=True)
        export_path.write_text(
            json.dumps([e.model_dump(mode="json") for e in events], indent=2),
            encoding="utf-8",
        )
        console.print(f"[bold]Exported {len(events)} prepared AgentCore events to:[/bold] {export_path}")

    if dry_run:
        console.print(
            f"[bold yellow]DRY RUN:[/bold yellow] Prepared {len(events)} PR review event(s) "
            f"for actorId={cfg.resolved_actor_id()!r}."
        )
        return

    resolved_memory_id = memory_id
    if not resolved_memory_id:
        provisioner = AgentCoreMemoryProvisioner(cfg.memory)
        existing = provisioner.find_existing_by_name(cfg.memory.memory_name)
        if not existing:
            raise typer.BadParameter(
                f"No existing AgentCore Memory named {cfg.memory.memory_name!r}. "
                "Run `setup-memory` first or pass `--memory-id`."
            )
        resolved_memory_id = str(existing["id"])

    if replace:
        actor = cfg.resolved_actor_id()
        if not yes:
            typer.confirm(
                f"Delete all records and events for actorId={actor} in {resolved_memory_id} and re-ingest?",
                abort=True,
            )
        ingestor = AgentCoreReviewIngestor(
            cfg, memory_id=resolved_memory_id, token_salt=datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        )
        purged = ingestor.purge_own_data()
        console.print(f"Purged {purged['records']} record(s) and {purged['events']} event(s) for actorId={actor}.")
    else:
        ingestor = AgentCoreReviewIngestor(cfg, memory_id=resolved_memory_id)
    results = ingestor.ingest_events(events, dry_run=False)
    console.print(
        f"[bold green]Ingested {len(results)} historical PR review event(s)[/bold green] "
        f"into memoryId={resolved_memory_id} (actorId={cfg.resolved_actor_id()})."
    )


@app.command("playbook")
def playbook_cmd(
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to YAML config file.")],
    memory_id: Annotated[str, typer.Option("--memory-id", help="AgentCore Memory ID.")],
    strategy: Annotated[str, typer.Option("--strategy", help="all | standards | preferences | reflections")] = "all",
    module: Annotated[str | None, typer.Option("--module", help="Filter deterministic module (e.g. models).")] = None,
    path: Annotated[str | None, typer.Option("--path", help="Derive --module from a changed file path.")] = None,
    general: Annotated[bool, typer.Option("--general", help="Only general rules (records with no module).")] = False,
    trust_tier: Annotated[str | None, typer.Option("--trust-tier", help="Filter trust_tier (senior | high_volume | team).")] = None,
    enforcement: Annotated[str | None, typer.Option("--enforcement", help="blocking | advisory | review_waiver")] = None,
    language: Annotated[str | None, typer.Option("--language", help="Filter sdk_language (e.g. python, typescript, rust).")] = None,
    review_tag: Annotated[str | None, typer.Option("--review-tag", help="Filter deterministic review_tag (e.g. api-bar-raiser).")] = None,
    max_records: Annotated[int, typer.Option("--max-records", help="Top N records ranked by trust tier, then recency.")] = 30,
) -> None:
    """List records via list_memory_records (e.g. --general to draft REVIEW_GUIDELINES.md)."""
    cfg = _load_cfg(config)
    module = _resolve_module(cfg, module, path)
    ingestor = AgentCoreReviewIngestor(cfg, memory_id=memory_id)
    records = ingestor.list_review_playbook(
        strategy=strategy,
        module=module,
        general_only=general,
        trust_tier=trust_tier,
        enforcement=enforcement,
        sdk_language=language,
        review_tag=review_tag,
        max_records=max_records,
    )
    console.print_json(json.dumps(records, indent=2, default=str))


@app.command("query")
def query_cmd(
    query: Annotated[str, typer.Argument(help="Natural language search query.")],
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to YAML config file.")],
    memory_id: Annotated[str, typer.Option("--memory-id", help="AgentCore Memory ID.")],
    strategy: Annotated[str, typer.Option("--strategy", help="standards | preferences | reflections | all")] = "standards",
    module: Annotated[str | None, typer.Option("--module", help="Filter deterministic module (e.g. models).")] = None,
    path: Annotated[str | None, typer.Option("--path", help="Derive --module from a changed file path.")] = None,
    general: Annotated[bool, typer.Option("--general", help="Only general rules (records with no module).")] = False,
    trust_tier: Annotated[str | None, typer.Option("--trust-tier", help="Filter trust_tier (senior | high_volume | team).")] = None,
    enforcement: Annotated[str | None, typer.Option("--enforcement", help="blocking | advisory | review_waiver")] = None,
    area: Annotated[str | None, typer.Option("--area", help="Filter review_area (correctness, design-api, security-reliability, performance, testing, maintainability).")] = None,
    language: Annotated[str | None, typer.Option("--language", help="Filter sdk_language (e.g. python, typescript, rust).")] = None,
    review_tag: Annotated[str | None, typer.Option("--review-tag", help="Filter deterministic review_tag (e.g. api-bar-raiser).")] = None,
    top_k: Annotated[int, typer.Option("--top-k", help="Maximum records to retrieve.")] = 10,
    min_score: Annotated[float | None, typer.Option("--min-score", help="Drop semantic hits below this similarity score (e.g. 0.45).")] = None,
) -> None:
    """Query PR review knowledge with authority/language/module filters (plain native retrieval)."""
    cfg = _load_cfg(config)
    module = _resolve_module(cfg, module, path)
    ingestor = AgentCoreReviewIngestor(cfg, memory_id=memory_id)
    records = ingestor.query_review_knowledge(
        query,
        strategy=strategy,
        module=module,
        general_only=general,
        trust_tier=trust_tier,
        enforcement=enforcement,
        review_area=area,
        sdk_language=language,
        review_tag=review_tag,
        top_k=top_k,
        min_score=min_score,
    )
    console.print_json(json.dumps(records, indent=2, default=str))


def _resolve_module(cfg: ExtractorConfig, module: str | None, path: str | None) -> str | None:
    if path is None:
        return module
    derived = module_for_path(path, cfg.memory.module_path_roots)
    if derived is None:
        raise typer.BadParameter(f"{path!r} maps to no module (general rule); use --general instead.")
    return derived


@app.command("dedup")
def dedup_cmd(
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to YAML config file.")],
    memory_id: Annotated[str, typer.Option("--memory-id", help="AgentCore Memory ID.")],
    threshold: Annotated[float, typer.Option("--threshold", help="Token Jaccard similarity for near-duplicates.")] = 0.90,
    apply: Annotated[bool, typer.Option("--apply", help="Delete duplicates (default is a dry-run report).")] = False,
) -> None:
    """Post-ingest sweep: delete exact/near-duplicate records (contradictions are left alone)."""
    cfg = _load_cfg(config)
    ingestor = AgentCoreReviewIngestor(cfg, memory_id=memory_id)
    report = dedup_memory_records(ingestor, threshold=threshold, apply=apply)
    log_path = Path(cfg.scrape.cache_dir) / f"{cfg.repo.replace('/', '__')}.dedup.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    for strategy, clusters in report.items():
        n_del = sum(len(c["delete"]) for c in clusters)
        verb = "Deleted" if apply else "Would delete"
        console.print(f"[bold]{strategy}:[/bold] {len(clusters)} duplicate cluster(s); {verb} {n_del} record(s).")
    console.print(f"Log: {log_path}")


@app.command("backtest-split")
def backtest_split_cmd(
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to YAML config file.")],
    cutoff: Annotated[str, typer.Option("--cutoff", help="ISO date; units before it train, PRs from it on are tested.")],
    input_path: Annotated[Path | None, typer.Option("--input", "-i", help="Full scored report JSON.")] = None,
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Train report JSON to ingest.")] = None,
) -> None:
    """Write the pre-cutoff training report (ingest it into a fresh backtest memory)."""
    cfg = _load_cfg(config)
    src = input_path or _default_report_path(cfg)
    report = ScoringReport.model_validate_json(src.read_text(encoding="utf-8"))
    train, test = split_report(report, _parse_cutoff(cutoff))
    out = output or src.with_name(src.stem + f".train-before-{cutoff}.json")
    out.write_text(train.model_dump_json(indent=2), encoding="utf-8")
    n_test = sum(len(v) for v in test.values())
    console.print(
        f"Train: {len(train.scored_units)} units -> {out}\nTest: {len(test)} PRs, {n_test} maintainer units"
    )


@app.command("backtest")
def backtest_cmd(
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to YAML config file.")],
    memory_id: Annotated[str, typer.Option("--memory-id", help="Backtest memory built from pre-cutoff units only.")],
    cutoff: Annotated[str, typer.Option("--cutoff", help="Same ISO date used for backtest-split.")],
    input_path: Annotated[Path | None, typer.Option("--input", "-i", help="Full scored report JSON.")] = None,
    top_k: Annotated[int, typer.Option("--top-k", help="Records per consumer query.")] = 5,
    min_score: Annotated[float, typer.Option("--min-score", help="Consumer similarity floor.")] = 0.45,
    judge_model: Annotated[str, typer.Option("--judge-model", help="Bedrock model for the offline judge.")] = DEFAULT_JUDGE_MODEL,
    max_prs: Annotated[int | None, typer.Option("--max-prs", help="Limit test PRs (most recent first).")] = None,
) -> None:
    """Run the temporal backtest: hit rate, precision, coverage (offline LLM judge)."""
    cfg = _load_cfg(config)
    src = input_path or _default_report_path(cfg)
    report = ScoringReport.model_validate_json(src.read_text(encoding="utf-8"))
    _, test = split_report(report, _parse_cutoff(cutoff))
    if max_prs:
        test = {k: test[k] for k in sorted(test, reverse=True)[:max_prs]}
    ingestor = AgentCoreReviewIngestor(cfg, memory_id=memory_id)
    summary = run_backtest(
        ingestor,
        test,
        roots=cfg.memory.module_path_roots,
        judge=Judge(judge_model, region=cfg.memory.region),
        top_k=top_k,
        min_score=min_score,
    )
    # Not Path.with_suffix: the dotted stem would be treated as the suffix and replaced.
    stem = Path(cfg.scrape.cache_dir) / f"{cfg.repo.replace('/', '__')}.backtest-{cutoff}"
    Path(f"{stem}.json").write_text(dump(summary), encoding="utf-8")
    md = render_markdown(summary, cutoff=cutoff, memory_id=memory_id)
    Path(f"{stem}.md").write_text(md, encoding="utf-8")
    console.print(md)
    console.print(f"\nSaved: {stem}.json / .md")


@app.command("backtest-context")
def backtest_context_cmd(
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to YAML config file.")],
    cutoff: Annotated[str, typer.Option("--cutoff", help="Same ISO date used for the backtest.")],
    scraped_path: Annotated[Path, typer.Option("--scraped", help="Scraped corpus JSON (PR bodies, file lists).")],
    input_path: Annotated[Path | None, typer.Option("--input", "-i", help="Full scored report JSON.")] = None,
    judge_model: Annotated[str, typer.Option("--judge-model", help="Bedrock model for the offline judge.")] = DEFAULT_JUDGE_MODEL,
) -> None:
    """Label each rule a backtest retrieved as applies/topical/irrelevant to its PR (useful-context rate)."""
    cfg = _load_cfg(config)
    stem = Path(cfg.scrape.cache_dir) / f"{cfg.repo.replace('/', '__')}.backtest-{cutoff}"
    summary = json.loads(Path(f"{stem}.json").read_text(encoding="utf-8"))
    src = input_path or _default_report_path(cfg)
    report = ScoringReport.model_validate_json(src.read_text(encoding="utf-8"))
    _, test = split_report(report, _parse_cutoff(cutoff))
    prs = {p["number"]: p for p in json.loads(scraped_path.read_text(encoding="utf-8"))["pull_requests"]}
    out = run_applicability(summary, test, prs, judge=Judge(judge_model, region=cfg.memory.region))
    Path(f"{stem}.context.json").write_text(dump(out), encoding="utf-8")
    table = Table(title="Useful context per PR (rules that apply to the change)")
    for col in ("min_score", "rules/PR", "applicable/PR", "% applicable", "% topical", "% PRs with >=1"):
        table.add_column(col, justify="right")
    for row in out["context"]:
        table.add_row(
            f"{row['min_score']:.2f}",
            str(row["rules_per_pr"]),
            str(row["applicable_per_pr"]),
            f"{row['applicable_pct']}%",
            f"{row['topical_pct']}%",
            f"{row['prs_with_applicable_pct']}%",
        )
    console.print(table)
    console.print(f"Saved: {stem}.context.json")


def _parse_cutoff(value: str) -> datetime:
    dt = datetime.fromisoformat(value)
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


@app.command("run")
def run_cmd(
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to YAML config file.")],
    repo: Annotated[str | None, typer.Option("--repo", help="Override owner/repo.")] = None,
    region: Annotated[str | None, typer.Option("--region", help="Override AWS region.")] = None,
    role_arn: Annotated[str | None, typer.Option("--role-arn", help="Override memoryExecutionRoleArn.")] = None,
    memory_id: Annotated[str | None, typer.Option("--memory-id", help="Use an existing AgentCore Memory ID.")] = None,
    use_decider: Annotated[bool | None, typer.Option("--decider/--no-decider", help="Enable or disable Stage-2 classifier.")] = None,
    decider_provider: Annotated[str | None, typer.Option("--decider-provider", help="bedrock | sagemaker")] = None,
    decider_region: Annotated[str | None, typer.Option("--decider-region", help="Override AWS region for Stage-2 decider.")] = None,
    decider_endpoint: Annotated[str | None, typer.Option("--decider-endpoint", help="Existing Strands Decider SageMaker endpoint name.")] = None,
    ephemeral_decider: Annotated[bool | None, typer.Option("--ephemeral-decider/--no-ephemeral-decider", help="Auto-deploy and delete a temporary JumpStart Decider endpoint.")] = None,
    sagemaker_role_arn: Annotated[str | None, typer.Option("--sagemaker-role-arn", help="SageMaker execution role ARN for ephemeral JumpStart deployment.")] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Scrape + score + export events without calling AWS AgentCore.")] = False,
    from_cache: Annotated[Path | None, typer.Option("--from-cache", help="Skip GitHub scrape and use existing scraped JSON.")] = None,
    github_token: Annotated[str | None, typer.Option("--github-token", envvar="GITHUB_TOKEN", help="GitHub API token.")] = None,
) -> None:
    """Run the full historical one-shot pipeline: setup-memory -> scrape -> score -> ingest."""
    cfg = _load_cfg(config, repo=repo, region=region, role_arn=role_arn)
    cfg = _apply_decider_overrides(
        cfg,
        use_decider=use_decider,
        decider_provider=decider_provider,
        decider_region=decider_region,
        decider_endpoint=decider_endpoint,
        ephemeral_decider=ephemeral_decider,
        sagemaker_role_arn=sagemaker_role_arn,
    )

    # 1. Scrape or load cached historical PRs
    if from_cache is not None:
        scraped = load_scraped_repo(from_cache)
    else:
        with GitHubHistoricalScraper(cfg, token=github_token) as scraper:
            scraped = scraper.scrape()
        save_scraped_repo(scraped, default_cache_path(cfg))

    # 2. Score trust & hand-written weights (optionally via ephemeral/existing Strands Decider v2)
    report = _score_with_optional_decider(scraped, cfg)
    report_path = _default_report_path(cfg)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    _print_scoring_summary(report)

    # 3. Prepare AgentCore events
    events = prepare_memory_events(report, cfg)
    events_path = _default_events_path(cfg)
    events_path.write_text(
        json.dumps([e.model_dump(mode="json") for e in events], indent=2),
        encoding="utf-8",
    )

    if dry_run:
        console.print(
            f"\n[bold yellow]DRY RUN complete:[/bold yellow] "
            f"Prepared {len(events)} weighted event(s) -> {events_path}"
        )
        return

    # 4. Provision/reuse AgentCore Memory & ingest
    resolved_memory_id = memory_id
    if not resolved_memory_id:
        provisioner = AgentCoreMemoryProvisioner(cfg.memory)
        mem = provisioner.ensure_memory(wait=True, reuse_existing=True)
        resolved_memory_id = str(mem["id"])

    ingestor = AgentCoreReviewIngestor(cfg, memory_id=resolved_memory_id)
    results = ingestor.ingest_events(events, dry_run=False)
    console.print(
        f"\n[bold green]Pipeline complete:[/bold green] "
        f"Ingested {len(results)} event(s) into memoryId={resolved_memory_id}."
    )
