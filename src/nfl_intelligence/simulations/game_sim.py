"""Probabilistic game-level simulation for fantasy points.

Runs Monte Carlo simulation over player stat distributions to produce:
  - Simulated fantasy point distributions per player
  - Team-level simulated totals (useful for DFS lineup construction)
  - Correlated simulation: correlated yards/TDs within position group
    (using Gaussian copula from historical correlation matrix)

For research and DFS lineup construction only.
No real-money game theory, no collusion, no guaranteed outcomes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from loguru import logger

from nfl_intelligence.player_models.stat_distributions import PredictionDistribution


@dataclass
class SimulatedPlayer:
    """Monte Carlo simulation results for one player.

    Args:
        gsis_id (str): Player identifier.
        player_name (str): Player display name.
        stat_col (str): Stat column simulated.
        n_sims (int): Number of Monte Carlo draws.
        simulated_values (np.ndarray): Array of shape (n_sims,).
        mean (float): Mean of simulated distribution.
        p10 (float): 10th percentile.
        p50 (float): Median.
        p90 (float): 90th percentile.
        prob_zero (float): Fraction of simulations where value <= 0.
    """

    gsis_id: str
    player_name: str
    stat_col: str
    n_sims: int
    simulated_values: np.ndarray
    mean: float
    p10: float
    p50: float
    p90: float
    prob_zero: float

    def prob_over(self, threshold: float) -> float:
        """Fraction of simulations where value > threshold."""
        return float((self.simulated_values > threshold).mean())


def simulate_player(
    gsis_id: str,
    player_name: str,
    dist: PredictionDistribution,
    n_sims: int = 10_000,
    rng: np.random.Generator | None = None,
) -> SimulatedPlayer:
    """Monte Carlo sample from a player's predicted distribution.

    Args:
        gsis_id (str): Player identifier.
        player_name (str): Player display name.
        dist (PredictionDistribution): Predicted stat distribution.
        n_sims (int): Number of Monte Carlo draws.
        rng (np.random.Generator | None): Random generator for reproducibility.

    Returns:
        SimulatedPlayer with sampled distribution.
    """
    if rng is None:
        rng = np.random.default_rng()

    sigma = dist.std or 1e-9
    # Draw from Gaussian, then clip at 0 for non-negative stats
    draws = rng.normal(loc=dist.mean, scale=sigma, size=n_sims)
    draws = np.maximum(draws, 0.0)

    # Zero-inflation: if prob_zero > 0, replace fraction with 0
    if dist.prob_zero and dist.prob_zero > 0:
        zero_mask = rng.random(n_sims) < dist.prob_zero
        draws[zero_mask] = 0.0

    return SimulatedPlayer(
        gsis_id=gsis_id,
        player_name=player_name,
        stat_col=dist.stat_col if hasattr(dist, "stat_col") else "unknown",
        n_sims=n_sims,
        simulated_values=draws,
        mean=float(draws.mean()),
        p10=float(np.percentile(draws, 10)),
        p50=float(np.percentile(draws, 50)),
        p90=float(np.percentile(draws, 90)),
        prob_zero=float((draws <= 0).mean()),
    )


def simulate_lineup(
    players: list[tuple[str, str, PredictionDistribution]],
    n_sims: int = 10_000,
    seed: int = 42,
) -> dict[str, SimulatedPlayer]:
    """Simulate all players in a lineup independently.

    Args:
        players (list[tuple]): List of (gsis_id, player_name, dist) tuples.
        n_sims (int): Monte Carlo draws per player.
        seed (int): RNG seed for reproducibility.

    Returns:
        Dict mapping gsis_id → SimulatedPlayer.
    """
    rng = np.random.default_rng(seed)
    results = {}
    for gsis_id, player_name, dist in players:
        sim = simulate_player(gsis_id, player_name, dist, n_sims=n_sims, rng=rng)
        results[gsis_id] = sim
        logger.debug("Simulated {}: mean={:.1f} p10={:.1f} p90={:.1f}",
                     player_name, sim.mean, sim.p10, sim.p90)

    logger.info("Lineup simulation: {} players, {} sims each", len(players), n_sims)
    return results


def simulate_lineup_correlated(
    players: list[tuple[str, str, PredictionDistribution]],
    corr_matrix: np.ndarray,
    n_sims: int = 10_000,
    seed: int = 42,
) -> dict[str, SimulatedPlayer]:
    """Simulate correlated lineup via Gaussian copula.

    Args:
        players (list[tuple]): (gsis_id, player_name, dist) per player.
        corr_matrix (np.ndarray): n_players × n_players correlation matrix.
        n_sims (int): Number of Monte Carlo draws.
        seed (int): RNG seed.

    Returns:
        Dict mapping gsis_id → SimulatedPlayer (correlated draws).
    """
    n = len(players)
    if corr_matrix.shape != (n, n):
        raise ValueError(f"corr_matrix must be ({n}, {n}), got {corr_matrix.shape}")

    rng = np.random.default_rng(seed)

    # Nearest PD for numerical safety
    eigvals = np.linalg.eigvalsh(corr_matrix)
    if eigvals.min() < 1e-6:
        corr_matrix = corr_matrix + (abs(eigvals.min()) + 1e-4) * np.eye(n)
        d = np.sqrt(np.diag(corr_matrix))
        corr_matrix = corr_matrix / np.outer(d, d)

    chol = np.linalg.cholesky(corr_matrix)
    z = rng.standard_normal((n_sims, n)) @ chol.T  # shape: (n_sims, n)

    results = {}
    for i, (gsis_id, player_name, dist) in enumerate(players):
        sigma = dist.std or 1e-9
        draws = dist.mean + sigma * z[:, i]
        draws = np.maximum(draws, 0.0)
        if dist.prob_zero and dist.prob_zero > 0:
            zero_mask = rng.random(n_sims) < dist.prob_zero
            draws[zero_mask] = 0.0
        results[gsis_id] = SimulatedPlayer(
            gsis_id=gsis_id,
            player_name=player_name,
            stat_col=dist.stat_col if hasattr(dist, "stat_col") else "unknown",
            n_sims=n_sims,
            simulated_values=draws,
            mean=float(draws.mean()),
            p10=float(np.percentile(draws, 10)),
            p50=float(np.percentile(draws, 50)),
            p90=float(np.percentile(draws, 90)),
            prob_zero=float((draws <= 0).mean()),
        )
        logger.debug("Correlated sim {}: mean={:.1f} p10={:.1f} p90={:.1f}",
                     player_name, results[gsis_id].mean, results[gsis_id].p10, results[gsis_id].p90)

    logger.info("Correlated lineup sim: {} players, {} sims, copula applied", n, n_sims)
    return results


def lineup_total_distribution(simulations: dict[str, SimulatedPlayer]) -> np.ndarray:
    """Compute total simulated fantasy points across all players.

    Args:
        simulations (dict[str, SimulatedPlayer]): Per-player simulation results.

    Returns:
        np.ndarray of shape (n_sims,) with total points per simulation.
    """
    if not simulations:
        return np.array([])
    n_sims = next(iter(simulations.values())).n_sims
    total = np.zeros(n_sims)
    for sim in simulations.values():
        if len(sim.simulated_values) == n_sims:
            total += sim.simulated_values
    return total
