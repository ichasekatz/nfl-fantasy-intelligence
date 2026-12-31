"""Tests for NB/ZIP discrete distribution utilities in stat_distributions."""

import numpy as np
import pytest

from nfl_intelligence.player_models.stat_distributions import (
    fit_negative_binomial,
    fit_zip,
    nb_prob_at_least,
    zip_prob_at_least,
    StatFamily,
)


class TestFitNegativeBinomial:
    def test_basic_fit(self):
        rng = np.random.default_rng(0)
        samples = rng.negative_binomial(5, 0.4, 500)
        r, p = fit_negative_binomial(samples.astype(float))
        assert r > 0 and 0 < p < 1

    def test_overdispersed(self):
        # High variance relative to mean → NB not Poisson
        samples = np.array([0, 0, 0, 1, 2, 10, 15, 0, 1, 0] * 20, dtype=float)
        r, p = fit_negative_binomial(samples)
        assert r > 0 and p > 0

    def test_empty_array_fallback(self):
        r, p = fit_negative_binomial(np.array([1.0]))
        assert r > 0 and 0 < p < 1

    def test_all_zeros(self):
        # Edge case: all zeros → mean=0, variance=0
        r, p = fit_negative_binomial(np.zeros(50))
        assert r > 0 and p > 0


class TestFitZIP:
    def test_basic_fit(self):
        rng = np.random.default_rng(1)
        # 60% structural zeros, rest Poisson(2)
        is_zero = rng.random(500) < 0.6
        counts = np.where(is_zero, 0, rng.poisson(2, 500)).astype(float)
        lambda_, pi = fit_zip(counts)
        assert lambda_ > 0
        assert 0 <= pi <= 0.95

    def test_pi_high_for_many_zeros(self):
        counts = np.array([0.0] * 90 + [1.0, 2.0, 1.0, 1.0, 2.0] * 2)
        _, pi = fit_zip(counts)
        assert pi > 0.1  # Many excess zeros → elevated pi

    def test_no_zeros(self):
        counts = np.ones(100) * 2.0
        lambda_, pi = fit_zip(counts)
        assert lambda_ > 0 and pi >= 0

    def test_small_sample_fallback(self):
        lambda_, pi = fit_zip(np.array([0.0, 1.0]))
        assert lambda_ > 0


class TestNBProbAtLeast:
    def test_at_least_zero_is_one(self):
        assert nb_prob_at_least(0, r=5.0, p=0.4) == 1.0

    def test_at_least_negative_is_one(self):
        assert nb_prob_at_least(-1, r=5.0, p=0.4) == 1.0

    def test_decreasing_with_k(self):
        p1 = nb_prob_at_least(1, r=5.0, p=0.5)
        p2 = nb_prob_at_least(5, r=5.0, p=0.5)
        p3 = nb_prob_at_least(20, r=5.0, p=0.5)
        assert p1 >= p2 >= p3

    def test_high_r_low_p_high_mean(self):
        # r=20, p=0.5 → mean = r*(1-p)/p = 20 → P(X >= 1) ≈ 1
        prob = nb_prob_at_least(1, r=20.0, p=0.5)
        assert prob > 0.99

    def test_low_r_high_p_low_mean(self):
        # r=0.5, p=0.9 → mean = 0.5*0.1/0.9 ≈ 0.056 → P(X >= 2) very small
        prob = nb_prob_at_least(2, r=0.5, p=0.9)
        assert prob < 0.1


class TestZIPProbAtLeast:
    def test_at_least_zero_is_one(self):
        assert zip_prob_at_least(0, lambda_=2.0, pi=0.4) == 1.0

    def test_at_least_negative_is_one(self):
        assert zip_prob_at_least(-1, lambda_=2.0, pi=0.4) == 1.0

    def test_decreasing_with_k(self):
        p1 = zip_prob_at_least(1, lambda_=2.0, pi=0.3)
        p2 = zip_prob_at_least(3, lambda_=2.0, pi=0.3)
        p3 = zip_prob_at_least(8, lambda_=2.0, pi=0.3)
        assert p1 >= p2 >= p3

    def test_high_pi_reduces_prob(self):
        p_low_pi = zip_prob_at_least(1, lambda_=2.0, pi=0.1)
        p_high_pi = zip_prob_at_least(1, lambda_=2.0, pi=0.8)
        assert p_low_pi > p_high_pi

    def test_pi_zero_equals_poisson(self):
        import math
        from scipy.stats import poisson
        k = 2
        lambda_ = 3.0
        zip_p = zip_prob_at_least(k, lambda_=lambda_, pi=0.0)
        pois_p = float(poisson.sf(k - 1, mu=lambda_))
        assert abs(zip_p - pois_p) < 1e-9
