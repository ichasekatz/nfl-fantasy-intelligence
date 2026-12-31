"""Model Confidence and Signal Reliability module.

Assesses forecast reliability by combining multiple uncertainty sources:
  - Predictive interval width (sharpness)
  - Historical calibration error for this player/stat
  - Training distribution shift (feature distance from training mean)
  - Ensemble disagreement (when multiple models available)
  - Data freshness (days since last observation)
  - Player role uncertainty (target share variance)

Produces a [0, 1] confidence score and an abstain flag when uncertainty
exceeds a configurable threshold.

Usage:
    assessor = ModelConfidenceAssessor()
    report = assessor.assess(
        predicted_mean=14.5,
        predicted_sigma=4.2,
        calibration_error=0.08,
        interval_width_80=12.1,
        training_sigma_ref=5.0,
        days_since_last_obs=4,
        role_share_std=0.05,
    )
    print(report.confidence, report.should_abstain)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class ConfidenceReport:
    """Confidence assessment for a single prediction.

    Attributes:
        confidence: Composite [0, 1] confidence score.
        should_abstain: True if confidence below abstain_threshold.
        sharpness_score: Score based on interval width.
        calibration_score: Score based on historical calibration error.
        freshness_score: Score based on data age.
        distribution_shift_score: Score for feature distance from training.
        role_stability_score: Score for player role stability.
        components: Dict of raw component values for diagnostics.
        warnings: Human-readable warning strings.
    """

    confidence: float
    should_abstain: bool
    sharpness_score: float
    calibration_score: float
    freshness_score: float
    distribution_shift_score: float
    role_stability_score: float
    components: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


class ModelConfidenceAssessor:
    """Assess prediction confidence from multiple uncertainty sources.

    Args:
        abstain_threshold: Confidence below this triggers abstain flag.
        weights: Component weights for composite score.
    """

    _DEFAULT_WEIGHTS = {
        "sharpness": 0.25,
        "calibration": 0.30,
        "freshness": 0.15,
        "distribution_shift": 0.15,
        "role_stability": 0.15,
    }

    def __init__(
        self,
        abstain_threshold: float = 0.35,
        weights: dict[str, float] | None = None,
    ) -> None:
        self.abstain_threshold = abstain_threshold
        self.weights = weights or self._DEFAULT_WEIGHTS

    def assess(
        self,
        predicted_mean: float,
        predicted_sigma: float,
        calibration_error: float = 0.0,
        interval_width_80: float | None = None,
        training_sigma_ref: float | None = None,
        days_since_last_obs: int = 7,
        role_share_std: float = 0.0,
        ensemble_std: float | None = None,
    ) -> ConfidenceReport:
        """Compute confidence report for one prediction.

        Args:
            predicted_mean: Model point estimate.
            predicted_sigma: Predictive standard deviation.
            calibration_error: |empirical_coverage - nominal_coverage| from holdout.
            interval_width_80: Width of 80% prediction interval.
            training_sigma_ref: Typical sigma from training distribution.
            days_since_last_obs: Days since player's most recent game/observation.
            role_share_std: Std of recent target/snap share (role instability).
            ensemble_std: Std across ensemble members (disagreement).

        Returns:
            ConfidenceReport with composite score and diagnostics.
        """
        warnings: list[str] = []
        components: dict[str, float] = {}

        # 1. Sharpness: compare interval width to reference
        if interval_width_80 is not None and training_sigma_ref is not None and training_sigma_ref > 0:
            ref_width = 2 * 1.28 * training_sigma_ref  # 80% interval for reference sigma
            sharpness = float(np.clip(1.0 - max(interval_width_80 / ref_width - 1.0, 0.0), 0, 1))
        else:
            # Fall back: use coefficient of variation
            cv = predicted_sigma / max(abs(predicted_mean), 1e-6)
            sharpness = float(np.clip(1.0 - cv, 0, 1))
        components["interval_width_80"] = interval_width_80 or 2 * 1.28 * predicted_sigma
        components["sharpness_raw"] = sharpness
        if sharpness < 0.4:
            warnings.append(f"Wide prediction interval (sharpness={sharpness:.2f}). Low forecast precision.")

        # 2. Calibration: penalize large calibration error
        calibration = float(np.clip(1.0 - 2.0 * abs(calibration_error), 0, 1))
        components["calibration_error"] = calibration_error
        if calibration_error > 0.10:
            warnings.append(f"Calibration error {calibration_error:.2f} exceeds 0.10 threshold.")

        # 3. Freshness: exponential decay over days
        freshness = float(np.exp(-days_since_last_obs / 10.0))
        components["days_since_last_obs"] = days_since_last_obs
        if days_since_last_obs > 14:
            warnings.append(f"Last observation {days_since_last_obs}d ago. Stale data.")

        # 4. Distribution shift: how unusual is this sigma vs training
        if training_sigma_ref is not None and training_sigma_ref > 0:
            sigma_ratio = predicted_sigma / training_sigma_ref
            dist_shift = float(np.clip(1.0 - abs(sigma_ratio - 1.0), 0, 1))
        else:
            dist_shift = 0.70  # neutral when unknown
        components["sigma_ratio"] = predicted_sigma / max(training_sigma_ref or predicted_sigma, 1e-9)
        if dist_shift < 0.5:
            warnings.append("Prediction sigma far from training distribution. Possible covariate shift.")

        # 5. Role stability
        role_stability = float(np.clip(1.0 - 5.0 * role_share_std, 0, 1))
        components["role_share_std"] = role_share_std
        if role_share_std > 0.10:
            warnings.append(f"High role instability (share std={role_share_std:.2f}).")

        # 6. Ensemble disagreement penalty (if provided)
        if ensemble_std is not None:
            disagreement_ratio = ensemble_std / max(predicted_sigma, 1e-6)
            if disagreement_ratio > 0.5:
                warnings.append(f"High ensemble disagreement (std={ensemble_std:.2f}).")
            # Reduce sharpness score by disagreement
            sharpness = sharpness * max(0.0, 1.0 - disagreement_ratio * 0.5)
            components["ensemble_std"] = ensemble_std

        # Composite score
        w = self.weights
        score = (
            w["sharpness"] * sharpness
            + w["calibration"] * calibration
            + w["freshness"] * freshness
            + w["distribution_shift"] * dist_shift
            + w["role_stability"] * role_stability
        )
        score = float(np.clip(score, 0.0, 1.0))
        components["composite"] = score

        return ConfidenceReport(
            confidence=score,
            should_abstain=score < self.abstain_threshold,
            sharpness_score=sharpness,
            calibration_score=calibration,
            freshness_score=freshness,
            distribution_shift_score=dist_shift,
            role_stability_score=role_stability,
            components=components,
            warnings=warnings,
        )

    def assess_batch(
        self,
        predictions: list[dict[str, Any]],
    ) -> list[ConfidenceReport]:
        """Assess confidence for multiple predictions.

        Args:
            predictions: List of kwarg dicts for assess().

        Returns:
            List of ConfidenceReport objects.
        """
        return [self.assess(**p) for p in predictions]
