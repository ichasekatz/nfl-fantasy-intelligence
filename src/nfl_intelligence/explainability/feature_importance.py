"""Feature importance and prediction explainability tools.

Provides model-agnostic feature contribution analysis without
look-ahead bias. Uses permutation importance and linear attribution
rather than requiring SHAP library (optional SHAP integration noted).

Research use only — attributions are approximations, not causal claims.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import polars as pl


@dataclass
class FeatureContribution:
    """Single feature's contribution to a prediction."""

    feature_name: str
    contribution: float  # +/- change in predicted value
    baseline_value: float
    feature_value: float
    pct_of_total: float = 0.0


@dataclass
class PredictionExplanation:
    """Full explanation of a single prediction."""

    player_id: str
    stat_col: str
    prediction: float
    baseline_prediction: float
    contributions: list[FeatureContribution] = field(default_factory=list)
    residual: float = 0.0  # prediction - baseline - sum(contributions)

    def top_features(self, n: int = 5) -> list[FeatureContribution]:
        """Return top-n features by absolute contribution."""
        return sorted(self.contributions, key=lambda c: abs(c.contribution), reverse=True)[:n]

    def to_dict(self) -> dict:
        return {
            "player_id": self.player_id,
            "stat_col": self.stat_col,
            "prediction": self.prediction,
            "baseline_prediction": self.baseline_prediction,
            "residual": round(self.residual, 4),
            "contributions": [
                {
                    "feature": c.feature_name,
                    "value": c.feature_value,
                    "contribution": round(c.contribution, 4),
                    "pct_of_total": round(c.pct_of_total, 2),
                }
                for c in self.contributions
            ],
        }


def linear_attribution(
    features: dict[str, float],
    coefficients: dict[str, float],
    baseline_features: dict[str, float],
    intercept: float = 0.0,
) -> list[FeatureContribution]:
    """Attribute a linear model prediction to individual features.

    For linear model: pred = intercept + sum(coef_i * feat_i)
    Contribution of feature i = coef_i * (feat_i - baseline_i)

    Args:
        features: Feature values for the prediction.
        coefficients: Model coefficients per feature.
        baseline_features: Reference feature values (e.g. population mean).
        intercept: Model intercept.

    Returns:
        List of feature contributions sorted by absolute value.
    """
    contribs = []
    total_abs = sum(
        abs(coef * (features.get(name, 0.0) - baseline_features.get(name, 0.0)))
        for name, coef in coefficients.items()
    )

    for name, coef in coefficients.items():
        feat_val = features.get(name, 0.0)
        base_val = baseline_features.get(name, 0.0)
        contribution = coef * (feat_val - base_val)
        pct = (abs(contribution) / total_abs * 100.0) if total_abs > 1e-9 else 0.0
        contribs.append(
            FeatureContribution(
                feature_name=name,
                contribution=contribution,
                baseline_value=base_val,
                feature_value=feat_val,
                pct_of_total=pct,
            )
        )

    return sorted(contribs, key=lambda c: abs(c.contribution), reverse=True)


def permutation_importance(
    model_fn: Callable[[np.ndarray], np.ndarray],
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    n_repeats: int = 10,
    random_state: int = 42,
    metric: str = "mae",
) -> pl.DataFrame:
    """Compute permutation importance for any model function.

    Permutes each feature column and measures degradation in metric.
    Higher degradation → more important feature.

    Args:
        model_fn: Callable (n_samples, n_features) → (n_samples,).
        X: Feature matrix, shape (n_samples, n_features).
        y: True target, shape (n_samples,).
        feature_names: Names for each column in X.
        n_repeats: Number of permutations per feature.
        random_state: RNG seed.
        metric: "mae" or "rmse".

    Returns:
        Polars DataFrame with columns: feature, mean_importance, std_importance.
    """
    rng = np.random.default_rng(random_state)

    def _score(preds: np.ndarray) -> float:
        if metric == "mae":
            return float(np.mean(np.abs(preds - y)))
        return float(np.sqrt(np.mean((preds - y) ** 2)))

    baseline_preds = model_fn(X)
    baseline_score = _score(baseline_preds)

    results = []
    for col_idx, name in enumerate(feature_names):
        deltas = []
        for _ in range(n_repeats):
            X_perm = X.copy()
            X_perm[:, col_idx] = rng.permutation(X_perm[:, col_idx])
            perm_score = _score(model_fn(X_perm))
            deltas.append(perm_score - baseline_score)
        results.append({
            "feature": name,
            "mean_importance": float(np.mean(deltas)),
            "std_importance": float(np.std(deltas)),
        })

    return (
        pl.DataFrame(results)
        .sort("mean_importance", descending=True)
    )


def rank_features_by_variance(
    df: pl.DataFrame,
    feature_cols: list[str],
    target_col: str,
) -> pl.DataFrame:
    """Rank features by their correlation with target.

    Simple Pearson correlation ranking — fast baseline before
    running full permutation importance.

    Args:
        df: DataFrame with feature and target columns.
        feature_cols: Columns to rank.
        target_col: Target statistic column.

    Returns:
        DataFrame with columns: feature, pearson_r, abs_r, rank.
    """
    rows = []
    target = df[target_col].to_numpy()
    for col in feature_cols:
        if col not in df.columns:
            continue
        vals = df[col].to_numpy()
        mask = ~(np.isnan(vals) | np.isnan(target))
        if mask.sum() < 5:
            continue
        r = float(np.corrcoef(vals[mask], target[mask])[0, 1])
        rows.append({"feature": col, "pearson_r": r, "abs_r": abs(r)})

    if not rows:
        return pl.DataFrame({"feature": [], "pearson_r": [], "abs_r": [], "rank": []})

    return (
        pl.DataFrame(rows)
        .sort("abs_r", descending=True)
        .with_columns(pl.arange(1, pl.len() + 1).alias("rank"))
    )


def context_multiplier_attribution(
    base_projection: float,
    multipliers: dict[str, float],
) -> list[FeatureContribution]:
    """Attribute final projection to named context multipliers.

    For multiplicative pipelines: final = base × m1 × m2 × ...
    Log-space attribution: log(mi) / sum(|log(mi)|) × (final - base)

    Args:
        base_projection: Pre-context projection.
        multipliers: Dict of factor_name → multiplier value.

    Returns:
        List of contributions summing to (final - base).
    """
    if not multipliers:
        return []

    final = base_projection
    for m in multipliers.values():
        final *= m

    delta = final - base_projection
    log_parts = {k: np.log(max(v, 1e-9)) for k, v in multipliers.items()}
    total_abs_log = sum(abs(lp) for lp in log_parts.values())
    total_signed_log = sum(log_parts.values())

    contribs = []
    for name, lp in log_parts.items():
        pct = (abs(lp) / total_abs_log * 100.0) if total_abs_log > 1e-9 else 0.0
        # Contribution: fraction of signed log-space shift this factor contributes
        if abs(total_signed_log) > 1e-9:
            contribution = delta * (lp / total_signed_log)
        elif total_abs_log > 1e-9:
            # All logs cancel — attribute by absolute weight, preserve sign of delta×lp
            contribution = abs(delta) * (lp / total_abs_log)
        else:
            contribution = 0.0
        contribs.append(
            FeatureContribution(
                feature_name=name,
                contribution=contribution,
                baseline_value=1.0,
                feature_value=multipliers[name],
                pct_of_total=pct,
            )
        )

    return sorted(contribs, key=lambda c: abs(c.contribution), reverse=True)
