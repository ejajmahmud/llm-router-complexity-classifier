"""LLM Router Complexity Classifier: routes prompts across model tiers by structural complexity."""
from .core import (
    PromptFeatures,
    RouterError,
    RouterPolicy,
    RoutingDecision,
    TierModelSpec,
    classify_and_route,
    extract_prompt_features,
)

__version__ = "0.1.0"
__all__ = [
    "PromptFeatures",
    "RouterError",
    "RouterPolicy",
    "RoutingDecision",
    "TierModelSpec",
    "classify_and_route",
    "extract_prompt_features",
]
