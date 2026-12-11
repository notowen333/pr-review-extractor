"""Configuration schemas and YAML loading for pr-review-extractor."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

MEMORY_NAME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_]{0,47}$")


class UserTrustOverride(BaseModel):
    """Manual trust override for a specific GitHub username."""

    trusted: bool | None = None
    weight: float | None = Field(default=None, ge=0.0, le=1.0)
    tier: Literal["core_maintainer", "maintainer", "trusted_contributor"] | None = None
    note: str = ""


class TrustSignalWeights(BaseModel):
    """Relative weights of automatic GitHub signals used to compute author trust."""

    association: float = Field(default=0.35, ge=0.0)
    merge_authority: float = Field(default=0.25, ge=0.0)
    codeowners: float = Field(default=0.15, ge=0.0)
    commit_activity: float = Field(default=0.15, ge=0.0)
    review_activity: float = Field(default=0.10, ge=0.0)

    @model_validator(mode="after")
    def _ensure_positive_total(self) -> TrustSignalWeights:
        total = (
            self.association
            + self.merge_authority
            + self.codeowners
            + self.commit_activity
            + self.review_activity
        )
        if total <= 0:
            raise ValueError("Sum of trust signal weights must be > 0")
        return self

    def normalized(self) -> TrustSignalWeights:
        total = (
            self.association
            + self.merge_authority
            + self.codeowners
            + self.commit_activity
            + self.review_activity
        )
        return TrustSignalWeights(
            association=self.association / total,
            merge_authority=self.merge_authority / total,
            codeowners=self.codeowners / total,
            commit_activity=self.commit_activity / total,
            review_activity=self.review_activity / total,
        )


class TrustConfig(BaseModel):
    """Controls how trusted contributors and author weights are determined."""

    min_author_trust: float = Field(default=0.45, ge=0.0, le=1.0)
    core_maintainer_threshold: float = Field(default=0.78, ge=0.0, le=1.0)
    maintainer_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    require_allowlist: bool = False
    signal_weights: TrustSignalWeights = Field(default_factory=TrustSignalWeights)
    users: dict[str, UserTrustOverride] = Field(default_factory=dict)
    exclude_users: list[str] = Field(default_factory=list)
    extra_bot_patterns: list[str] = Field(default_factory=list)

    @field_validator("users", mode="before")
    @classmethod
    def _normalize_user_keys(cls, value: dict[str, object] | None) -> dict[str, object]:
        if not value:
            return {}
        return {k.lower().lstrip("@"): v for k, v in value.items()}

    @field_validator("exclude_users", mode="before")
    @classmethod
    def _normalize_excludes(cls, value: list[str] | None) -> list[str]:
        if not value:
            return []
        return [u.lower().lstrip("@") for u in value]


class WeightingConfig(BaseModel):
    """Controls hand-written feedback detection and combined review weighting."""

    min_final_weight: float = Field(default=0.30, ge=0.0, le=1.0)
    min_handwritten_score: float = Field(default=0.35, ge=0.0, le=1.0)
    min_prose_words: int = Field(default=8, ge=1)
    author_weight_exponent: float = Field(default=1.0, ge=0.2, le=3.0)
    handwritten_weight_exponent: float = Field(default=1.0, ge=0.2, le=3.0)
    codeowner_path_boost: float = Field(default=1.15, ge=1.0, le=2.0)
    changes_requested_boost: float = Field(default=1.20, ge=0.5, le=2.0)
    inline_comment_boost: float = Field(default=1.10, ge=0.5, le=2.0)
    thread_discussion_boost: float = Field(default=1.08, ge=1.0, le=2.0)
    issue_comment_multiplier: float = Field(default=0.80, ge=0.1, le=1.5)
    recency_half_life_days: int | None = Field(
        default=540,
        ge=30,
        description="Gentle recency decay half-life in days; set null to disable.",
    )
    recency_floor: float = Field(default=0.70, ge=0.1, le=1.0)
    include_pr_author_context_replies: bool = True
    boilerplate_repeat_threshold: int = Field(
        default=3,
        ge=2,
        description="Penalize normalized comments repeated across >= N distinct PRs.",
    )


class ScrapeConfig(BaseModel):
    """Controls historical GitHub PR scraping."""

    states: list[Literal["MERGED", "CLOSED", "OPEN"]] = Field(
        default_factory=lambda: ["MERGED", "CLOSED"]
    )
    max_prs: int = Field(default=250, ge=1, le=10000)
    since: str | None = Field(
        default=None,
        description="Optional ISO-8601 date/timestamp cutoff (e.g. '2024-01-01').",
    )
    until: str | None = Field(
        default=None,
        description="Optional ISO-8601 upper bound timestamp.",
    )
    skip_drafts: bool = True
    include_issue_comments: bool = True
    max_diff_hunk_chars: int = Field(default=1400, ge=200, le=10000)
    github_api_base: str = "https://api.github.com"
    cache_dir: str = ".cache/pr-review-extractor"


class AgentCoreMemoryConfig(BaseModel):
    """Configuration for the Amazon Bedrock AgentCore Memory resource."""

    memory_name: str = Field(
        default="pr_review_knowledge_memory",
        description="Must match ^[a-zA-Z][a-zA-Z0-9_]{0,47}$.",
    )
    description: str = (
        "Historical pull request review knowledge extracted from trusted maintainers, "
        "weighted by contributor authority and hand-written review substance."
    )
    region: str = "us-west-2"
    strategy_mode: Literal["custom", "builtin"] = "custom"
    memory_execution_role_arn: str | None = Field(
        default=None,
        description="Required when strategy_mode='custom' to allow Bedrock model invocation.",
    )
    encryption_key_arn: str | None = None
    event_expiry_duration_days: int = Field(default=365, ge=7, le=3650)
    record_expiry_days: int | None = Field(default=None, ge=1, le=3650)
    extraction_model_id: str = "us.anthropic.claude-3-7-sonnet-20250219-v1:0"
    consolidation_model_id: str = "us.anthropic.claude-3-7-sonnet-20250219-v1:0"
    reflection_model_id: str = "us.anthropic.claude-3-7-sonnet-20250219-v1:0"
    enable_semantic_strategy: bool = True
    enable_preference_strategy: bool = True
    enable_episodic_strategy: bool = False
    enable_metadata_schema: bool = True
    namespace_prefix: str = "/review-knowledge"
    domain_context: str = (
        "Software engineering pull request code reviews covering architecture, API contracts, "
        "correctness, testing, error handling, security, performance, and repository conventions."
    )
    tags: dict[str, str] = Field(
        default_factory=lambda: {"Domain": "PRReviewKnowledge", "ManagedBy": "pr-review-extractor"}
    )

    @field_validator("memory_name")
    @classmethod
    def _validate_memory_name(cls, value: str) -> str:
        if not MEMORY_NAME_RE.match(value):
            raise ValueError(
                f"memory_name {value!r} must start with a letter and contain only "
                "alphanumerics and underscores (max 48 chars)."
            )
        return value

    @field_validator("namespace_prefix")
    @classmethod
    def _normalize_namespace_prefix(cls, value: str) -> str:
        cleaned = "/" + value.strip("/")
        if not re.match(r"^/[a-zA-Z0-9\-_/]+$", cleaned):
            raise ValueError(f"Invalid namespace_prefix: {value!r}")
        return cleaned


class IngestionConfig(BaseModel):
    """Controls how weighted historical PR reviews are formatted and ingested."""

    max_units_per_pr: int = Field(default=15, ge=1, le=100)
    max_prs_to_ingest: int | None = Field(default=None, ge=1)
    max_event_chars: int = Field(default=18000, ge=2000, le=100000)
    actor_id_override: str | None = None
    rate_limit_delay_seconds: float = Field(default=0.2, ge=0.0, le=30.0)


class DeciderConfig(BaseModel):
    """Configuration for optional Stage-2 Strands Decider v2 classification on SageMaker."""

    enabled: bool = False
    mode: Literal["decider", "hybrid"] = Field(
        default="hybrid",
        description="'decider' uses calibrated Decider scores directly; 'hybrid' blends Decider (0.75) + heuristics (0.25).",
    )
    region: str = "us-west-2"
    endpoint_name: str | None = Field(
        default=None,
        description="Existing SageMaker endpoint name. If null and ephemeral=True, one is created and deleted automatically.",
    )
    ephemeral: bool = Field(
        default=False,
        description="When True (and endpoint_name is null), deploy a temporary JumpStart endpoint for scoring and delete it on exit.",
    )
    jumpstart_model_id: str = Field(
        default="strands-decider-E4B-gemma4-v2",
        description="SageMaker JumpStart model ID for ephemeral deployment.",
    )
    jumpstart_model_version: str = "*"
    instance_type: str = "ml.g6e.xlarge"
    sagemaker_execution_role_arn: str | None = Field(
        default=None,
        description="IAM role ARN passed to JumpStartModel when ephemeral=True.",
    )
    accept_eula: bool = True
    endpoint_name_prefix: str = "pr-review-decider"
    min_generalizable_prob: float = Field(default=0.50, ge=0.0, le=1.0)
    min_handwritten_prob: float = Field(default=0.45, ge=0.0, le=1.0)
    noise_reject_confidence: float = Field(default=0.55, ge=0.0, le=1.0)
    max_concurrency: int = Field(default=8, ge=1, le=64)
    cache_path: str | None = Field(
        default=None,
        description="Optional JSON cache for Decider results so threshold tuning doesn't re-invoke SageMaker.",
    )


class ExtractorConfig(BaseModel):
    """Top-level configuration for a repository extraction & AgentCore Memory setup."""

    repo: str = Field(description="GitHub repository in 'owner/repo' format.")
    scrape: ScrapeConfig = Field(default_factory=ScrapeConfig)
    trust: TrustConfig = Field(default_factory=TrustConfig)
    weighting: WeightingConfig = Field(default_factory=WeightingConfig)
    decider: DeciderConfig = Field(default_factory=DeciderConfig)
    memory: AgentCoreMemoryConfig = Field(default_factory=AgentCoreMemoryConfig)
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)

    @field_validator("repo")
    @classmethod
    def _validate_repo(cls, value: str) -> str:
        parts = value.strip().strip("/").split("/")
        if len(parts) != 2 or not all(parts):
            raise ValueError(f"repo must be in 'owner/repo' format, got {value!r}")
        return f"{parts[0]}/{parts[1]}"

    @property
    def owner(self) -> str:
        return self.repo.split("/", 1)[0]

    @property
    def repo_name(self) -> str:
        return self.repo.split("/", 1)[1]

    def resolved_actor_id(self) -> str:
        """Return an AgentCore-safe actorId for the configured repository."""
        raw = self.ingestion.actor_id_override or f"repo:{self.owner}/{self.repo_name}"
        sanitized = re.sub(r"[^a-zA-Z0-9\-_/:]", "_", raw)
        if not sanitized or not sanitized[0].isalnum():
            sanitized = f"r{sanitized}"
        return sanitized


def load_config(path: str | Path) -> ExtractorConfig:
    """Load and validate an ExtractorConfig from a YAML file."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return ExtractorConfig.model_validate(raw)


def sanitize_memory_name(repo: str, suffix: str = "pr_review_memory") -> str:
    """Build a valid AgentCore Memory name matching ^[a-zA-Z][a-zA-Z0-9_]{0,47}$."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", repo).strip("_")
    base = f"{slug}_{suffix}" if suffix else slug
    if not base or not base[0].isalpha():
        base = f"m_{base}"
    return base[:48].rstrip("_")
