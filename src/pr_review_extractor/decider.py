"""Stage-2 Strands Decider v2 client (SageMaker Runtime) + ephemeral JumpStart endpoint lifecycle."""

from __future__ import annotations

import hashlib
import json
import logging
import signal
import threading
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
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
MIN_HANDWRITTEN_PROB = 0.45
NOISE_REJECT_CONFIDENCE = 0.55

SUBSTANCE_WEIGHTS: dict[str, float] = {
    "authoritative_rule": 1.00,
    "substantive_guidance": 0.78,
    "minor_nit": 0.30,
    "no_value": 0.00,
}

DECIDER_QUESTIONS: dict[str, dict[str, Any]] = {
    "is_generalizable": {
        "type": "noul",
        "instructions": (
            "Does this PR review comment express durable, generalizable engineering knowledge, "
            "coding standards, architectural rationale, or bug-prevention guidance useful when "
            "reviewing FUTURE pull requests (rather than one-off PR trivia, typo fixes, or merge chatter)?"
        ),
    },
    "is_handwritten_judgment": {
        "type": "noul",
        "instructions": (
            "Is this feedback genuine hand-written human engineering judgment explaining WHY "
            "something matters (rather than boilerplate, rubber-stamp approval, mechanical "
            "suggestion without rationale, or copy-pasted AI/linter output)?"
        ),
    },
    "knowledge_category": {
        "type": "choice",
        "options": [
            "architectural_standard",
            "maintainer_preference",
            "bug_or_pitfall",
            "ephemeral_noise",
        ],
    },
    "substance_level": {
        "type": "choice",
        "options": [
            "authoritative_rule",
            "substantive_guidance",
            "minor_nit",
            "no_value",
        ],
    },
}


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


def _extract_choice(answer: dict[str, Any], default_opt: str) -> tuple[str, float, dict[str, float]]:
    selected = str(answer.get("selected") or answer.get("answer") or default_opt)
    raw_probs = answer.get("probabilities") or {}
    probs: dict[str, float] = {
        str(k): float(v) for k, v in raw_probs.items() if isinstance(v, (int, float))
    }
    if "confidence" in answer and isinstance(answer["confidence"], (int, float)):
        confidence = float(min(1.0, max(0.0, answer["confidence"])))
    elif selected in probs:
        confidence = float(min(1.0, max(0.0, probs[selected])))
    else:
        confidence = 0.5
    return selected, confidence, probs


def parse_decider_response(
    raw: dict[str, Any],
    config: DeciderConfig,
) -> DeciderAssessment:
    """Parse a Strands Decider System One JSON response into a typed DeciderAssessment."""
    answers = raw.get("answers") or {}
    gen_prob = _extract_noul_prob(answers.get("is_generalizable") or {})
    hw_prob = _extract_noul_prob(answers.get("is_handwritten_judgment") or {})

    category, cat_conf, _ = _extract_choice(
        answers.get("knowledge_category") or {},
        default_opt="ephemeral_noise",
    )
    sub_level, _, sub_probs = _extract_choice(
        answers.get("substance_level") or {},
        default_opt="no_value",
    )

    # Expected calibrated substance value when option probabilities are returned
    if sub_probs and any(k in SUBSTANCE_WEIGHTS for k in sub_probs):
        total_p = sum(v for k, v in sub_probs.items() if k in SUBSTANCE_WEIGHTS)
        if total_p > 0:
            substance_score = sum(
                (v / total_p) * SUBSTANCE_WEIGHTS[k]
                for k, v in sub_probs.items()
                if k in SUBSTANCE_WEIGHTS
            )
        else:
            substance_score = SUBSTANCE_WEIGHTS.get(sub_level, 0.0)
    else:
        substance_score = SUBSTANCE_WEIGHTS.get(sub_level, 0.0)

    combined = round(min(1.0, max(0.0, 0.50 * hw_prob + 0.35 * substance_score + 0.15 * gen_prob)), 4)

    rejection_reason: str | None = None
    if category == "ephemeral_noise" and cat_conf >= NOISE_REJECT_CONFIDENCE:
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
        substance_score=round(min(1.0, max(0.0, substance_score)), 4),
        combined_decider_score=combined,
        knowledge_category=category,
        category_confidence=round(cat_conf, 4),
        substance_level=sub_level,
        model=str(raw.get("model") or ""),
        latency_ms=float(latency) if isinstance(latency, (int, float)) else None,
        rejection_reason=rejection_reason,
    )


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
        return hashlib.sha256(state.encode("utf-8")).hexdigest()[:32]

    def evaluate_state(self, state: str) -> DeciderAssessment:
        """Evaluate a single formatted review state against Strands Decider v2."""
        key = self._state_hash(state)
        with self._lock:
            cached = self._cache.get(key)
        if cached is not None:
            return parse_decider_response(cached, self.config)

        payload = {"state": state, "questions": DECIDER_QUESTIONS}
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
        """Concurrently evaluate a mapping of {unit_id: state_text} and persist cache."""
        if not states:
            return {}
        results: dict[str, DeciderAssessment] = {}
        workers = min(self.config.max_concurrency, len(states))
        if workers <= 1:
            for uid, st in states.items():
                results[uid] = self.evaluate_state(st)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {uid: pool.submit(self.evaluate_state, st) for uid, st in states.items()}
                for uid, fut in futures.items():
                    results[uid] = fut.result()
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

    if endpoint_config_name:
        try:
            cfg = sm.describe_endpoint_config(EndpointConfigName=endpoint_config_name)
            for prod in cfg.get("ProductionVariants") or []:
                mname = prod.get("ModelName")
                if mname:
                    model_names.append(str(mname))
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") != "ValidationException":
                raise

    def _safe_delete(fn: Any, key: str, **kwargs: Any) -> None:
        name = next(iter(kwargs.values()))
        try:
            fn(**kwargs)
            deleted[key].append(str(name))
            logger.info("Deleted SageMaker %s: %s", key[:-1], name)
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") != "ValidationException":
                raise

    _safe_delete(sm.delete_endpoint, "endpoints", EndpointName=endpoint_name)
    if endpoint_config_name:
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
) -> str:
    """Deploy a temporary Strands Decider v2 SageMaker JumpStart real-time endpoint."""
    try:
        import sagemaker
        from sagemaker.jumpstart.model import JumpStartModel
    except ImportError as exc:
        raise RuntimeError(
            "Ephemeral JumpStart deployment requires the `sagemaker` package. "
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
        deployer = deploy_fn or _deploy_ephemeral_jumpstart_endpoint
        deployed_name = deployer(config, endpoint_name)
        yield deployed_name
    finally:
        _cleanup()
        if in_main_thread:
            signal.signal(signal.SIGINT, prev_sigint)
            signal.signal(signal.SIGTERM, prev_sigterm)
