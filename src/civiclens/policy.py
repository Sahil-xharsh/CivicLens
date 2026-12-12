"""Deterministic review policy for model predictions."""

from dataclasses import asdict, dataclass

from civiclens.baseline import Prediction


@dataclass(frozen=True)
class PolicyDecision:
    action: str
    reasons: tuple[str, ...]
    suggested_route: str | None


class ReviewPolicy:
    """Flag risky or uncertain outputs for a human; never dispatch automatically."""

    def __init__(
        self,
        *,
        borderline_emergency_probability: float = 0.35,
        emergency_threshold: float = 0.55,
        low_category_confidence: float = 0.45,
    ) -> None:
        for name, value in (
            ("borderline_emergency_probability", borderline_emergency_probability),
            ("emergency_threshold", emergency_threshold),
            ("low_category_confidence", low_category_confidence),
        ):
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1.")
        self.borderline_emergency_probability = borderline_emergency_probability
        self.emergency_threshold = emergency_threshold
        self.low_category_confidence = low_category_confidence
        if borderline_emergency_probability > emergency_threshold:
            raise ValueError("Borderline emergency probability cannot exceed the emergency threshold.")

    def decide(self, prediction: Prediction) -> PolicyDecision:
        reasons = []
        if prediction.is_emergency:
            reasons.append("emergency_risk_flagged")
        if prediction.urgency == "critical":
            reasons.append("critical_urgency")
        if (
            self.borderline_emergency_probability
            <= prediction.emergency_probability
            < self.emergency_threshold
        ):
            reasons.append("borderline_emergency_score")
        if prediction.confidence < self.low_category_confidence:
            reasons.append("low_category_confidence")

        if reasons:
            return PolicyDecision("human_review", tuple(reasons), None)
        return PolicyDecision("suggested_route", (), prediction.category)


def decision_dict(decision: PolicyDecision) -> dict:
    """Return a JSON-friendly representation of the policy decision."""
    result = asdict(decision)
    result["reasons"] = list(decision.reasons)
    return result
