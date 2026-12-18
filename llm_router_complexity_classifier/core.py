"""Structural complexity feature extractor and SLA-aware LLM model router."""
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


CODE_FENCE_RE = re.compile(r"```")
SYMBOL_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*|::|->|=>")
AST_KEYWORD_RE = re.compile(
    r"\b(?:async|await|class|def|function|interface|struct|impl|SELECT|JOIN|CREATE|ALTER|traceback|stacktrace|mutex|deadlock|race)\b",
    re.I,
)
CONSTRAINT_RE = re.compile(
    r"\b(?:must|should|without|preserve|backward[- ]compatible|atomic|idempotent|thread[- ]safe|o\(|complexity|strictly|ensure|verify|prove|compare|trade-?off)\b",
    re.I,
)
MULTI_STEP_RE = re.compile(r"(?:^|\n)\s*(?:\d+[\.\)]|[-*])\s+\S+", re.M)
AMBIGUITY_RE = re.compile(r"\b(?:maybe|somehow|better|improve|clean up|optimize|etc\.?|anything|best way|weird|broken)\b", re.I)
FILE_PATH_RE = re.compile(r"(?:[\w.-]+/)+[\w.-]+\.[A-Za-z0-9]{1,6}")


class RouterError(ValueError):
    """Raised when router policy or prompt input is invalid."""


@dataclass(frozen=True)
class TierModelSpec:
    """Target model tier specification with latency and token limits."""

    tier: str
    model_id: str
    expected_latency_ms: int
    max_context_tokens: int
    cost_per_1m_input: float


DEFAULT_TIERS: Tuple[TierModelSpec, ...] = (
    TierModelSpec("fast", "model-fast-8b", expected_latency_ms=450, max_context_tokens=32768, cost_per_1m_input=0.15),
    TierModelSpec("balanced", "model-balanced-70b", expected_latency_ms=1400, max_context_tokens=131072, cost_per_1m_input=0.90),
    TierModelSpec("frontier", "model-frontier-reasoning", expected_latency_ms=3800, max_context_tokens=200000, cost_per_1m_input=3.50),
)


@dataclass(frozen=True)
class RouterPolicy:
    """Routing thresholds, token budgets, and latency SLA constraints."""

    fast_max_score: float = 28.0
    balanced_max_score: float = 62.0
    latency_sla_ms: Optional[int] = None
    max_input_tokens: int = 128000
    require_frontier_for_security_or_concurrency: bool = True
    tiers: Tuple[TierModelSpec, ...] = DEFAULT_TIERS

    def __post_init__(self) -> None:
        if not (0.0 < self.fast_max_score < self.balanced_max_score < 100.0):
            raise RouterError("Tier thresholds must satisfy 0 < fast_max_score < balanced_max_score < 100")
        if self.max_input_tokens <= 0:
            raise RouterError("max_input_tokens must be positive")
        if len(self.tiers) < 3:
            raise RouterError("tiers must define fast, balanced, and frontier specs")


@dataclass(frozen=True)
class PromptFeatures:
    """Extracted structural complexity signals for a developer prompt."""

    estimated_tokens: int
    line_count: int
    code_fence_count: int
    code_density: float
    ast_cue_count: int
    constraint_count: int
    multi_step_count: int
    file_ref_count: int
    ambiguity_hits: int
    ambiguity_score: float
    has_concurrency_or_security_risk: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "estimated_tokens": self.estimated_tokens,
            "line_count": self.line_count,
            "code_fence_count": self.code_fence_count,
            "code_density": round(self.code_density, 4),
            "ast_cue_count": self.ast_cue_count,
            "constraint_count": self.constraint_count,
            "multi_step_count": self.multi_step_count,
            "file_ref_count": self.file_ref_count,
            "ambiguity_hits": self.ambiguity_hits,
            "ambiguity_score": round(self.ambiguity_score, 4),
            "has_concurrency_or_security_risk": self.has_concurrency_or_security_risk,
        }


@dataclass(frozen=True)
class RoutingDecision:
    """Final routing decision with score breakdown and SLA adjustments."""

    tier: str
    selected_model: str
    complexity_score: float
    confidence: float
    sla_downgraded: bool
    reason_codes: Tuple[str, ...]
    features: PromptFeatures

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tier": self.tier,
            "selected_model": self.selected_model,
            "complexity_score": round(self.complexity_score, 2),
            "confidence": round(self.confidence, 4),
            "sla_downgraded": self.sla_downgraded,
            "reason_codes": list(self.reason_codes),
            "features": self.features.to_dict(),
        }


def extract_prompt_features(prompt: str) -> PromptFeatures:
    """Compute structural complexity signals from prompt text."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise RouterError("prompt must be a non-empty string")

    stripped = prompt.strip()
    words = stripped.split()
    est_tokens = max(1, math.ceil(len(stripped) / 3.8))
    lines = stripped.splitlines() or [stripped]
    fences = len(CODE_FENCE_RE.findall(stripped))
    symbols = len(SYMBOL_TOKEN_RE.findall(stripped))
    ast_cues = len(AST_KEYWORD_RE.findall(stripped))
    constraints = len(CONSTRAINT_RE.findall(stripped))
    multi_steps = len(MULTI_STEP_RE.findall(stripped))
    file_refs = len(set(FILE_PATH_RE.findall(stripped)))
    ambig_hits = len(AMBIGUITY_RE.findall(stripped))

    code_chars = sum(1 for ch in stripped if ch in "{}[]();=<>+-*/\\`")
    code_density = min(1.0, (code_chars / max(1, len(stripped))) * 6.0 + (0.25 if fences >= 2 else 0.0) + min(0.3, symbols * 0.03))
    ambiguity_score = min(1.0, ambig_hits / max(2.0, len(words) / 14.0))

    risk_hit = bool(
        re.search(r"\b(?:race condition|deadlock|sql injection|xss|ssrf|cryptograph|auth bypass|zero[- ]downtime|consensus)\b", stripped, re.I)
    )
    return PromptFeatures(
        estimated_tokens=est_tokens,
        line_count=len(lines),
        code_fence_count=fences,
        code_density=code_density,
        ast_cue_count=ast_cues,
        constraint_count=constraints,
        multi_step_count=multi_steps,
        file_ref_count=file_refs,
        ambiguity_hits=ambig_hits,
        ambiguity_score=ambiguity_score,
        has_concurrency_or_security_risk=risk_hit,
    )


def classify_and_route(prompt: str, policy: Optional[RouterPolicy] = None) -> RoutingDecision:
    """Score prompt complexity and select a model tier honoring token and SLA limits."""
    pol = policy or RouterPolicy()
    feat = extract_prompt_features(prompt)
    if feat.estimated_tokens > pol.max_input_tokens:
        raise RouterError(f"Prompt tokens ({feat.estimated_tokens}) exceed max_input_tokens ({pol.max_input_tokens})")

    score = 0.0
    reasons: List[str] = []

    token_pts = min(20.0, math.log2(max(2, feat.estimated_tokens)) * 1.8)
    score += token_pts
    code_pts = min(22.0, feat.code_density * 22.0 + min(8.0, feat.ast_cue_count * 2.5))
    score += code_pts
    constraint_pts = min(24.0, feat.constraint_count * 6.0 + feat.multi_step_count * 5.0)
    score += constraint_pts
    scope_pts = min(16.0, feat.file_ref_count * 6.5 + (6.0 if feat.line_count > 12 else 0.0))
    score += scope_pts
    ambig_pts = min(12.0, feat.ambiguity_score * 12.0)
    score += ambig_pts

    if feat.code_density >= 0.35 or feat.ast_cue_count >= 2:
        reasons.append("HIGH_CODE_AST_DENSITY")
    if feat.constraint_count >= 2 or feat.multi_step_count >= 2:
        reasons.append("MULTI_STEP_CONSTRAINTS")
    if feat.file_ref_count >= 2:
        reasons.append("MULTI_FILE_SCOPE")
    if feat.ambiguity_score >= 0.35:
        reasons.append("HIGH_AMBIGUITY")
    if feat.has_concurrency_or_security_risk and pol.require_frontier_for_security_or_concurrency:
        score = max(score, pol.balanced_max_score + 8.0)
        reasons.append("CRITICAL_CONCURRENCY_OR_SECURITY")

    score = min(100.0, score)

    if score <= pol.fast_max_score:
        target_tier = "fast"
    elif score <= pol.balanced_max_score:
        target_tier = "balanced"
    else:
        target_tier = "frontier"

    tier_map: Dict[str, TierModelSpec] = {t.tier: t for t in pol.tiers}
    tier_order = ["fast", "balanced", "frontier"]
    idx = tier_order.index(target_tier)
    sla_downgraded = False

    # Enforce context window and latency SLA
    while idx < len(tier_order) - 1 and tier_map[tier_order[idx]].max_context_tokens < feat.estimated_tokens:
        idx += 1
        reasons.append("CONTEXT_WINDOW_UPGRADE")

    if pol.latency_sla_ms is not None:
        while idx > 0 and tier_map[tier_order[idx]].expected_latency_ms > pol.latency_sla_ms:
            idx -= 1
            sla_downgraded = True
        if sla_downgraded:
            reasons.append("LATENCY_SLA_DOWNGRADE")

    chosen = tier_map[tier_order[idx]]
    if not reasons:
        reasons.append("LOW_COMPLEXITY_DIRECT")

    # Confidence peaks away from tier boundaries
    boundaries = (pol.fast_max_score, pol.balanced_max_score)
    min_dist = min(abs(score - b) for b in boundaries)
    confidence = min(0.99, max(0.55, 0.58 + (min_dist / 35.0) * 0.40))

    return RoutingDecision(
        tier=chosen.tier,
        selected_model=chosen.model_id,
        complexity_score=score,
        confidence=confidence,
        sla_downgraded=sla_downgraded,
        reason_codes=tuple(reasons),
        features=feat,
    )


def route_batch(prompts: Sequence[Mapping[str, Any]], policy: Optional[RouterPolicy] = None) -> List[Dict[str, Any]]:
    """Route a sequence of prompt items with optional per-item latency_sla_ms."""
    base_pol = policy or RouterPolicy()
    results: List[Dict[str, Any]] = []
    for item in prompts:
        prompt_text = str(item["prompt"])
        sla = item.get("latency_sla_ms", base_pol.latency_sla_ms)
        item_pol = RouterPolicy(
            fast_max_score=base_pol.fast_max_score,
            balanced_max_score=base_pol.balanced_max_score,
            latency_sla_ms=int(sla) if sla is not None else None,
            max_input_tokens=base_pol.max_input_tokens,
            require_frontier_for_security_or_concurrency=base_pol.require_frontier_for_security_or_concurrency,
            tiers=base_pol.tiers,
        )
        decision = classify_and_route(prompt_text, item_pol)
        results.append({"id": item.get("id", f"prompt-{len(results) + 1}"), "decision": decision.to_dict()})
    return results
