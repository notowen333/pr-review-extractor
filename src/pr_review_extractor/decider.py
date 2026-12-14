"""Stage-2 Strands Decider v2 client (SageMaker Runtime) + pure-boto3 ephemeral JumpStart lifecycle."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import signal
import threading
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import boto3
from botocore.exceptions import ClientError

from pr_review_extractor.config import DeciderConfig
from pr_review_extractor.models import DeciderAssessment

logger = logging.getLogger(__name__)

MIN_GENERALIZABLE_PROB = 0.50
MIN_PUSHBACK_PROB = 0.50
# Label the scorer puts on automated-reviewer turns; its presence marks a bot-opened thread.
AUTOMATED_TURN_LABEL = "automated reviewer, context only"
# Bumping this re-scores bot threads only (it is part of their cache key).
PUSHBACK_QUESTION_VERSION = "pushback-v1"
MIN_HANDWRITTEN_PROB = 0.45
NOISE_REJECT_CONFIDENCE = 0.55

SUBSTANCE_CRITERIA: list[str] = [
    "no engineering value or PR-specific trivia",
    "minor stylistic nit with little rationale",
    "substantive reusable engineering guidance",
    "authoritative engineering rule, invariant, or critical bug prevention",
]

DECIDER_QUESTIONS: dict[str, dict[str, Any]] = {
    "is_generalizable": {
        "type": "noul",
        "instructions": (
            "Does this PR review comment express durable, generalizable engineering knowledge, "
            "coding standards, architectural rationale, or bug-prevention guidance useful when "
            "reviewing FUTURE pull requests (rather than one-off PR trivia, status updates, or merge chatter)?"
        ),
    },
    "is_handwritten_judgment": {
        "type": "noul",
        "instructions": (
            "Is this feedback genuine hand-written human engineering judgment explaining WHY "
            "something matters? Answer NO (low probability) for boilerplate, rubber-stamp approvals, "
            "mechanical suggestions without rationale, linter output, OR AI-ghostwritten reviews posted "
            "under a human account (e.g., disclaimers like 'prepared/written by an AI agent' or "
            "'on behalf of @user', collapsible <details> agent review recommendations, structured "
            "emoji recommendation/assessment scorecards, or polished LLM PR walkthrough summaries). "
            "Turns labelled '(automated reviewer, context only)' are an AI reviewer's comment shown as "
            "context: judge ONLY the human replies to it, and do not mark the human reply as ghostwritten "
            "because the thread contains an automated comment. Only substantive human PUSHBACK against the "
            "automated comment (explaining why it is wrong or an intentional tradeoff) is valuable."
        ),
    },
    "knowledge_category": {
        "type": "choice",
        "instructions": "Classify the primary kind of review knowledge in this comment.",
        "criteria": {
            "architectural_standard": "hard engineering rule, invariant, API contract, or cross-SDK parity standard",
            "maintainer_preference": "maintainer coding style, testing taste, PR scoping expectation, or intentional anti-nitpick waiver",
            "bug_or_pitfall": "subtle bug, race condition, edge case, security flaw, or regression caught in review",
            "ephemeral_noise": (
                "one-off PR coordination, commit status update, git rebase/merge-main housekeeping, "
                "PR description test-count updates, AI-ghostwritten review summary/scorecard, "
                "a human merely acknowledging or confirming an automated reviewer's comment ('fixed', 'good catch'), "
                "scheduling/logistics, or trivial typo"
            ),
        },
    },
    "substance_level": {
        "type": "score",
        "instructions": "Rate the engineering depth and reusability of this review comment.",
        "criteria": SUBSTANCE_CRITERIA,
    },
}


PUSHBACK_QUESTION: dict[str, Any] = {
    "type": "noul",
    "instructions": (
        "This thread starts with an AUTOMATED (AI) reviewer comment, followed by human replies. Does the "
        "trusted human PUSH BACK on the automated comment, explaining why it is wrong, not applicable, "
        "or an intentional tradeoff the team accepts? Answer NO (low probability) when the human "
        "accepts, agrees with, confirms, thanks, or fixes the automated finding (e.g. 'good catch', "
        "'fixed in <sha>', 'confirmed and fixed', 'applied your suggestion', '+1')."
    ),
}


def is_bot_thread_state(state: str) -> bool:
    return f"({AUTOMATED_TURN_LABEL})" in state


def questions_for_state(state: str) -> dict[str, dict[str, Any]]:
    if is_bot_thread_state(state):
        return {**DECIDER_QUESTIONS, "is_pushback": PUSHBACK_QUESTION}
    return DECIDER_QUESTIONS


def format_decider_state(
    *,
    repo: str,
    pr_number: int,
    pr_title: str,
    author: str,
    trust_tier: str,
    review_state: str,
    kind: str,
    file_path: str | None,
    diff_hunk: str,
    body: str,
) -> str:
    """Format a candidate review unit into a compact state string for Strands Decider v2."""
    parts = [
        f"Repository: {repo}",
        f"PR #{pr_number}: {pr_title}",
        f"Reviewer: @{author} (trust_tier={trust_tier}, review_state={review_state}, kind={kind})",
    ]
    if file_path:
        parts.append(f"File: {file_path}")
    if diff_hunk:
        snippet = diff_hunk.strip()
        if len(snippet) > 900:
            snippet = "...[truncated]\n" + snippet[-900:]
        parts.append(f"Diff Hunk:\n{snippet}")
    parts.append(f"Review Comment:\n{body.strip()}")
    return "\n".join(parts)


def _extract_noul_prob(answer: dict[str, Any]) -> float:
    for key in ("noul", "probability", "yes", "score"):
        if key in answer and isinstance(answer[key], (int, float)):
            return float(min(1.0, max(0.0, answer[key])))
    if isinstance(answer.get("selected"), bool):
        conf = float(answer.get("confidence", 0.5))
        return conf if answer["selected"] else (1.0 - conf)
    return 0.5


def _extract_choice(answer: dict[str, Any], default_opt: str) -> tuple[str, float]:
    selected = str(
        answer.get("choice") or answer.get("selected") or answer.get("answer") or default_opt
    )
    raw_probs = answer.get("probabilities") or answer.get("probs") or {}
    probs: dict[str, float] = {
        str(k): float(v) for k, v in raw_probs.items() if isinstance(v, (int, float))
    }
    if "confidence" in answer and isinstance(answer["confidence"], (int, float)):
        confidence = float(min(1.0, max(0.0, answer["confidence"])))
    elif selected in probs:
        confidence = float(min(1.0, max(0.0, probs[selected])))
    else:
        confidence = 0.75
    return selected, confidence


def _extract_score(answer: dict[str, Any]) -> tuple[float, str]:
    """Extract normalized [0, 1] score and human-readable label from a `score` answer."""
    raw_val = answer.get("score")
    if isinstance(raw_val, (int, float)):
        val = float(raw_val)
        # Strands Decider `score` returns either normalized [0, 1] or 0..N-1 index
        if val > 1.0:
            val = val / max(len(SUBSTANCE_CRITERIA) - 1, 1)
        val = min(1.0, max(0.0, val))
        idx = min(len(SUBSTANCE_CRITERIA) - 1, round(val * (len(SUBSTANCE_CRITERIA) - 1)))
        label = str(answer.get("label") or answer.get("choice") or SUBSTANCE_CRITERIA[idx])
        return val, label
    return 0.5, "unknown"


def parse_decider_response(
    raw: dict[str, Any],
    config: DeciderConfig,
) -> DeciderAssessment:
    """Parse a Strands Decider v2 System One JSON response into a typed DeciderAssessment."""
    del config  # thresholds are module constants
    answers = raw.get("answers") or {}
    gen_prob = _extract_noul_prob(answers.get("is_generalizable") or {})
    hw_prob = _extract_noul_prob(answers.get("is_handwritten_judgment") or {})
    category, cat_conf = _extract_choice(
        answers.get("knowledge_category") or {},
        default_opt="ephemeral_noise",
    )
    substance_score, sub_level = _extract_score(answers.get("substance_level") or {})

    combined = round(
        min(1.0, max(0.0, 0.45 * hw_prob + 0.35 * substance_score + 0.20 * gen_prob)),
        4,
    )

    pushback_prob = (
        _extract_noul_prob(answers["is_pushback"]) if isinstance(answers.get("is_pushback"), dict) else None
    )

    rejection_reason: str | None = None
    if pushback_prob is not None and pushback_prob < MIN_PUSHBACK_PROB:
        rejection_reason = "decider_bot_thread_not_pushback"
    elif category == "ephemeral_noise" and cat_conf >= NOISE_REJECT_CONFIDENCE:
        rejection_reason = "decider_ephemeral_noise"
    elif gen_prob < MIN_GENERALIZABLE_PROB:
        rejection_reason = "decider_not_generalizable"
    elif hw_prob < MIN_HANDWRITTEN_PROB:
        rejection_reason = "decider_not_handwritten"

    latency = raw.get("latency_ms")
    if latency is None and isinstance(raw.get("metadata"), dict):
        latency = raw["metadata"].get("latency_ms")

    return DeciderAssessment(
        keep=rejection_reason is None,
        generalizable_prob=round(gen_prob, 4),
        handwritten_prob=round(hw_prob, 4),
        substance_score=round(substance_score, 4),
        combined_decider_score=combined,
        knowledge_category=category,
        category_confidence=round(cat_conf, 4),
        substance_level=sub_level,
        model=str(raw.get("model") or ""),
        latency_ms=float(latency) if isinstance(latency, (int, float)) else None,
        rejection_reason=rejection_reason,
        pushback_prob=round(pushback_prob, 4) if pushback_prob is not None else None,
    )


BEDROCK_DECIDER_SYSTEM_PROMPT = (
    "You are a strict code-review knowledge classifier. Given a historical GitHub pull request "
    "review comment (with diff context and reviewer trust tier), decide whether it contains "
    "durable, generalizable engineering knowledge worth storing in repository memory for future PR reviews.\n"
    "Reject: PR-specific status updates ('Done in <sha>', 'I took this PR over'), scheduling/logistics, "
    "git/branch housekeeping ('rebase onto main', 'merge main', updating PR description test counts), "
    "AI-ghostwritten reviews posted under human accounts ('prepared/written by an AI agent', 'on behalf of @', "
    "collapsible Agent Review Recommendation scorecards, emoji assessment headers), "
    "merge-conflict chatter, non-committal remarks, or one-off typo fixes.\n"
    "Keep: durable architectural invariants, cross-SDK parity rules, subtle bug/race-condition pitfalls, "
    "maintainer style/testing conventions, and explicit anti-nitpick waivers ('don't abstract this', "
    "'intentional tradeoff').\n"
    "Turns labelled '(automated reviewer, context only)' are an AI reviewer's comment shown as context: "
    "judge ONLY the human replies to it. Keep ONLY substantive pushback that explains why the automated "
    "comment is wrong or is an intentional tradeoff. Reject (ephemeral_noise) replies that accept, confirm, "
    "or fix the automated finding ('fixed', 'good catch', 'confirmed, fixed in <sha>'), and never treat the "
    "human reply as ghostwritten because of the automated turn.\n"
    "Always call the `record_review_decision` tool with calibrated 0.0-1.0 scores."
)

BEDROCK_DECIDER_TOOL_SPEC: dict[str, Any] = {
    "toolSpec": {
        "name": "record_review_decision",
        "description": "Record structured classification scores for a PR review comment.",
        "inputSchema": {
            "json": {
                "type": "object",
                "required": [
                    "is_generalizable_prob",
                    "is_handwritten_prob",
                    "knowledge_category",
                    "category_confidence",
                    "substance_score",
                ],
                "properties": {
                    "is_generalizable_prob": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                        "description": "Probability (0.0-1.0) that this comment contains durable guidance useful for FUTURE PRs.",
                    },
                    "is_handwritten_prob": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                        "description": "Probability (0.0-1.0) that this is genuine hand-written human engineering judgment.",
                    },
                    "knowledge_category": {
                        "type": "string",
                        "enum": [
                            "architectural_standard",
                            "maintainer_preference",
                            "bug_or_pitfall",
                            "ephemeral_noise",
                        ],
                    },
                    "category_confidence": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                    },
                    "substance_score": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                        "description": "Engineering depth and reusability from 0.0 (no value) to 1.0 (authoritative rule/critical bug).",
                    },
                },
            }
        },
    }
}


class BedrockDeciderClient:
    """Serverless Stage-2 review classifier backed by Bedrock Converse (e.g. Claude Haiku 4.5)."""

    def __init__(
        self,
        config: DeciderConfig,
        *,
        bedrock_client: Any | None = None,
        cache_path: str | Path | None = None,
    ) -> None:
        self.config = config
        self.model_id = config.bedrock_model_id
        self._bedrock = bedrock_client or boto3.client(
            "bedrock-runtime",
            region_name=config.region,
        )
        self._cache_path = Path(cache_path) if cache_path else (
            Path(config.cache_path) if config.cache_path else None
        )
        self._lock = threading.Lock()
        self._cache: dict[str, dict[str, Any]] = self._load_cache()

    def _load_cache(self) -> dict[str, dict[str, Any]]:
        if not self._cache_path or not self._cache_path.exists():
            return {}
        try:
            data = json.loads(self._cache_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def save_cache(self) -> None:
        if not self._cache_path:
            return
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._cache_path.write_text(json.dumps(self._cache, indent=2), encoding="utf-8")

    def _state_hash(self, state: str) -> str:
        raw = f"{self.model_id}\n{state}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]

    def _parse_tool_input(self, tool_input: dict[str, Any], latency_ms: float | None = None) -> DeciderAssessment:
        gen_prob = float(min(1.0, max(0.0, tool_input.get("is_generalizable_prob", 0.0))))
        hw_prob = float(min(1.0, max(0.0, tool_input.get("is_handwritten_prob", 0.0))))
        category = str(tool_input.get("knowledge_category") or "ephemeral_noise")
        cat_conf = float(min(1.0, max(0.0, tool_input.get("category_confidence", 0.75))))
        substance = float(min(1.0, max(0.0, tool_input.get("substance_score", 0.0))))

        idx = min(len(SUBSTANCE_CRITERIA) - 1, round(substance * (len(SUBSTANCE_CRITERIA) - 1)))
        combined = round(min(1.0, max(0.0, 0.45 * hw_prob + 0.35 * substance + 0.20 * gen_prob)), 4)

        rejection_reason: str | None = None
        if category == "ephemeral_noise" and cat_conf >= NOISE_REJECT_CONFIDENCE:
            rejection_reason = "decider_ephemeral_noise"
        elif gen_prob < MIN_GENERALIZABLE_PROB:
            rejection_reason = "decider_not_generalizable"
        elif hw_prob < MIN_HANDWRITTEN_PROB:
            rejection_reason = "decider_not_handwritten"

        return DeciderAssessment(
            keep=rejection_reason is None,
            generalizable_prob=round(gen_prob, 4),
            handwritten_prob=round(hw_prob, 4),
            substance_score=round(substance, 4),
            combined_decider_score=combined,
            knowledge_category=category,
            category_confidence=round(cat_conf, 4),
            substance_level=SUBSTANCE_CRITERIA[idx],
            model=self.model_id,
            latency_ms=latency_ms,
            rejection_reason=rejection_reason,
        )

    def evaluate_state(self, state: str) -> DeciderAssessment:
        """Evaluate a single formatted review state via Bedrock Converse forced tool-use."""
        key = self._state_hash(state)
        with self._lock:
            cached = self._cache.get(key)
        if cached is not None:
            return self._parse_tool_input(cached)

        resp = self._bedrock.converse(
            modelId=self.model_id,
            system=[{"text": BEDROCK_DECIDER_SYSTEM_PROMPT}],
            messages=[{"role": "user", "content": [{"text": state}]}],
            inferenceConfig={"temperature": 0.0, "maxTokens": 256},
            toolConfig={
                "tools": [BEDROCK_DECIDER_TOOL_SPEC],
                "toolChoice": {"tool": {"name": "record_review_decision"}},
            },
        )
        content_blocks = ((resp.get("output") or {}).get("message") or {}).get("content") or []
        tool_input: dict[str, Any] = {}
        for block in content_blocks:
            tu = block.get("toolUse")
            if tu and tu.get("name") == "record_review_decision":
                tool_input = dict(tu.get("input") or {})
                break
        latency = (resp.get("metrics") or {}).get("latencyMs")

        with self._lock:
            self._cache[key] = tool_input
        return self._parse_tool_input(
            tool_input,
            latency_ms=float(latency) if isinstance(latency, (int, float)) else None,
        )

    def evaluate_batch(self, states: dict[str, str]) -> dict[str, DeciderAssessment]:
        """Concurrently evaluate a mapping of {unit_id: state_text} with periodic cache checkpoints."""
        if not states:
            return {}
        total = len(states)
        results: dict[str, DeciderAssessment] = {}
        workers = min(self.config.max_concurrency, total)
        completed = 0
        if workers <= 1:
            for uid, st in states.items():
                results[uid] = self.evaluate_state(st)
                completed += 1
                if completed % 100 == 0:
                    self.save_cache()
                if completed % 250 == 0 or completed == total:
                    print(f"[Decider] Scored {completed}/{total} candidates...", flush=True)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                future_to_uid = {pool.submit(self.evaluate_state, st): uid for uid, st in states.items()}
                for fut in as_completed(future_to_uid):
                    uid = future_to_uid[fut]
                    results[uid] = fut.result()
                    completed += 1
                    if completed % 100 == 0:
                        self.save_cache()
                    if completed % 250 == 0 or completed == total:
                        print(f"[Decider] Scored {completed}/{total} candidates...", flush=True)
        self.save_cache()
        return results


class StrandsDeciderClient:
    """Invokes a Strands Decider v2 SageMaker endpoint with optional local disk caching."""

    def __init__(
        self,
        config: DeciderConfig,
        endpoint_name: str,
        *,
        runtime_client: Any | None = None,
        cache_path: str | Path | None = None,
    ) -> None:
        self.config = config
        self.endpoint_name = endpoint_name
        self._runtime = runtime_client or boto3.client(
            "sagemaker-runtime",
            region_name=config.region,
        )
        self._cache_path = Path(cache_path) if cache_path else (
            Path(config.cache_path) if config.cache_path else None
        )
        self._lock = threading.Lock()
        self._cache: dict[str, dict[str, Any]] = self._load_cache()

    def _load_cache(self) -> dict[str, dict[str, Any]]:
        if not self._cache_path or not self._cache_path.exists():
            return {}
        try:
            data = json.loads(self._cache_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def save_cache(self) -> None:
        if not self._cache_path:
            return
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._cache_path.write_text(json.dumps(self._cache, indent=2), encoding="utf-8")

    @staticmethod
    def _state_hash(state: str) -> str:
        # Bot threads get an extra question, so their key includes its version (others unchanged)
        raw = f"{state}\n{PUSHBACK_QUESTION_VERSION}" if is_bot_thread_state(state) else state
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]

    def evaluate_state(self, state: str) -> DeciderAssessment:
        """Evaluate a single formatted review state against Strands Decider v2."""
        key = self._state_hash(state)
        with self._lock:
            cached = self._cache.get(key)
        if cached is not None:
            return parse_decider_response(cached, self.config)

        payload = {"state": state, "questions": questions_for_state(state)}
        resp = self._runtime.invoke_endpoint(
            EndpointName=self.endpoint_name,
            ContentType="application/json",
            Accept="application/json",
            Body=json.dumps(payload).encode("utf-8"),
        )
        raw_bytes = resp["Body"].read()
        raw = json.loads(raw_bytes.decode("utf-8") if isinstance(raw_bytes, bytes) else raw_bytes)

        with self._lock:
            self._cache[key] = raw
        return parse_decider_response(raw, self.config)

    def evaluate_batch(self, states: dict[str, str]) -> dict[str, DeciderAssessment]:
        """Concurrently evaluate a mapping of {unit_id: state_text} with periodic cache checkpoints."""
        if not states:
            return {}
        total = len(states)
        results: dict[str, DeciderAssessment] = {}
        workers = min(self.config.max_concurrency, total)
        completed = 0
        if workers <= 1:
            for uid, st in states.items():
                results[uid] = self.evaluate_state(st)
                completed += 1
                if completed % 100 == 0:
                    self.save_cache()
                if completed % 250 == 0 or completed == total:
                    print(f"[Decider] Scored {completed}/{total} candidates...", flush=True)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                future_to_uid = {pool.submit(self.evaluate_state, st): uid for uid, st in states.items()}
                for fut in as_completed(future_to_uid):
                    uid = future_to_uid[fut]
                    results[uid] = fut.result()
                    completed += 1
                    if completed % 100 == 0:
                        self.save_cache()
                    if completed % 250 == 0 or completed == total:
                        print(f"[Decider] Scored {completed}/{total} candidates...", flush=True)
        self.save_cache()
        return results


def delete_sagemaker_endpoint_resources(
    endpoint_name: str,
    region: str,
    *,
    sagemaker_client: Any | None = None,
) -> dict[str, list[str]]:
    """Delete a SageMaker endpoint, its endpoint config, and underlying model(s)."""
    sm = sagemaker_client or boto3.client("sagemaker", region_name=region)
    deleted: dict[str, list[str]] = {"endpoints": [], "endpoint_configs": [], "models": []}

    endpoint_config_name: str | None = None
    model_names: list[str] = []

    try:
        ep = sm.describe_endpoint(EndpointName=endpoint_name)
        endpoint_config_name = ep.get("EndpointConfigName")
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") != "ValidationException":
            raise

    # Fall back to convention if endpoint wasn't created yet or was already deleted
    endpoint_config_name = endpoint_config_name or endpoint_name

    try:
        cfg = sm.describe_endpoint_config(EndpointConfigName=endpoint_config_name)
        for prod in cfg.get("ProductionVariants") or []:
            mname = prod.get("ModelName")
            if mname:
                model_names.append(str(mname))
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") != "ValidationException":
            raise

    if not model_names:
        model_names = [endpoint_name]

    def _safe_delete(fn: Any, key: str, **kwargs: Any) -> None:
        name = next(iter(kwargs.values()))
        try:
            fn(**kwargs)
            deleted[key].append(str(name))
            logger.info("Deleted SageMaker %s: %s", key[:-1], name)
        except ClientError as exc:
            msg = str(exc)
            if "Cannot update in-progress endpoint" in msg:
                logger.warning(
                    "SageMaker endpoint %s is still Creating and cannot be deleted yet; "
                    "run `pr-review-extractor decider-cleanup --endpoint %s --region %s` once it finishes.",
                    name,
                    name,
                    region,
                )
                return
            if exc.response.get("Error", {}).get("Code") != "ValidationException":
                raise

    _safe_delete(sm.delete_endpoint, "endpoints", EndpointName=endpoint_name)
    _safe_delete(
        sm.delete_endpoint_config,
        "endpoint_configs",
        EndpointConfigName=endpoint_config_name,
    )
    for mname in dict.fromkeys(model_names):
        _safe_delete(sm.delete_model, "models", ModelName=mname)

    return deleted


def _deploy_ephemeral_jumpstart_endpoint(
    config: DeciderConfig,
    endpoint_name: str,
    *,
    sagemaker_client: Any | None = None,
) -> str:
    """Deploy a temporary Strands Decider v2 JumpStart endpoint using the official SageMaker SDK."""
    del sagemaker_client  # JumpStartModel manages its own boto3/sagemaker session
    os.environ.setdefault("SAGEMAKER_SUPPRESS_V2_WARNING", "1")
    try:
        import sagemaker
        from sagemaker.jumpstart.model import JumpStartModel
    except ImportError as exc:
        raise RuntimeError(
            "Ephemeral JumpStart deployment requires the official `sagemaker` SDK. "
            "Install it with `uv sync --extra sagemaker` (or pass an existing `--decider-endpoint`)."
        ) from exc

    if not config.sagemaker_execution_role_arn:
        raise ValueError(
            "decider.sagemaker_execution_role_arn is required when deploying an ephemeral JumpStart endpoint."
        )

    boto_sess = boto3.Session(region_name=config.region)
    sm_sess = sagemaker.Session(boto_session=boto_sess)

    model = JumpStartModel(
        model_id=config.jumpstart_model_id,
        model_version=config.jumpstart_model_version,
        role=config.sagemaker_execution_role_arn,
        sagemaker_session=sm_sess,
    )
    logger.info(
        "Deploying ephemeral Strands Decider JumpStart endpoint %s (model=%s, instance=%s)...",
        endpoint_name,
        config.jumpstart_model_id,
        config.instance_type,
    )
    model.deploy(
        initial_instance_count=1,
        instance_type=config.instance_type,
        endpoint_name=endpoint_name,
        accept_eula=config.accept_eula,
        wait=True,
    )
    return endpoint_name


@contextmanager
def managed_decider_endpoint(
    config: DeciderConfig,
    *,
    sagemaker_client: Any | None = None,
    deploy_fn: Any | None = None,
) -> Iterator[str]:
    """Yield an active SageMaker endpoint name; auto-create & auto-delete when ephemeral=True."""
    if config.endpoint_name:
        yield config.endpoint_name
        return

    if not config.ephemeral:
        raise ValueError(
            "Decider is enabled but neither `decider.endpoint_name` nor `decider.ephemeral=True` is set."
        )

    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    endpoint_name = f"{config.endpoint_name_prefix}-{stamp}-{uuid.uuid4().hex[:6]}"
    cleanup_done = False

    def _cleanup() -> None:
        nonlocal cleanup_done
        if cleanup_done:
            return
        cleanup_done = True
        try:
            delete_sagemaker_endpoint_resources(
                endpoint_name,
                config.region,
                sagemaker_client=sagemaker_client,
            )
        except Exception:
            logger.exception(
                "Failed to clean up ephemeral SageMaker endpoint %s! Run `pr-review-extractor decider-cleanup --endpoint %s`.",
                endpoint_name,
                endpoint_name,
            )

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _handle_signal(signum: int, frame: Any) -> None:
        logger.warning("Received signal %s; cleaning up ephemeral SageMaker endpoint %s...", signum, endpoint_name)
        _cleanup()
        raise KeyboardInterrupt(f"Interrupted by signal {signum}")

    in_main_thread = threading.current_thread() is threading.main_thread()
    if in_main_thread:
        signal.signal(signal.SIGINT, _handle_signal)
        signal.signal(signal.SIGTERM, _handle_signal)

    try:
        if deploy_fn is not None:
            deployed_name = deploy_fn(config, endpoint_name)
        else:
            deployed_name = _deploy_ephemeral_jumpstart_endpoint(
                config,
                endpoint_name,
                sagemaker_client=sagemaker_client,
            )
        yield deployed_name
    finally:
        _cleanup()
        if in_main_thread:
            signal.signal(signal.SIGINT, prev_sigint)
            signal.signal(signal.SIGTERM, prev_sigterm)
