"""
tests/test_dp_analyzer.py — Unit tests for the DP privacy accountant.
Run with: pytest tests/ -v
"""

import math
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.dp_analyzer import DPAnalyzer, DPConfig, DPResult


class TestDPAnalyzer:

    def setup_method(self):
        self.config = DPConfig(noise_multiplier=1.1, delta=1e-5)
        self.analyzer = DPAnalyzer(self.config)

    def test_epsilon_is_positive(self):
        result = self.analyzer.compute_epsilon(num_steps=1000, sample_rate=0.01)
        assert result.epsilon > 0

    def test_epsilon_decreases_with_more_noise(self):
        """Higher noise → smaller ε → better privacy."""
        r1 = DPAnalyzer(DPConfig(noise_multiplier=0.5)).compute_epsilon(1000, 0.01)
        r2 = DPAnalyzer(DPConfig(noise_multiplier=2.0)).compute_epsilon(1000, 0.01)
        assert r2.epsilon < r1.epsilon

    def test_epsilon_increases_with_more_steps(self):
        """More training → higher ε (privacy degrades)."""
        r1 = self.analyzer.compute_epsilon(num_steps=100, sample_rate=0.01)
        r2 = self.analyzer.compute_epsilon(num_steps=1000, sample_rate=0.01)
        assert r2.epsilon > r1.epsilon

    def test_result_has_privacy_level(self):
        result = self.analyzer.compute_epsilon(100, 0.01)
        assert result.privacy_level in {"🟢 Strong", "🟡 Moderate", "🟠 Weak", "🔴 Negligible"}

    def test_privacy_cost_curve_length(self):
        steps, eps = self.analyzer.privacy_cost_curve(
            max_steps=500, sample_rate=0.01, step_size=100
        )
        assert len(steps) == len(eps) == 5

    def test_noise_tradeoff_monotone(self):
        """ε should decrease monotonically as noise increases."""
        noises, eps = self.analyzer.noise_vs_accuracy_tradeoff(
            num_steps=500, sample_rate=0.01,
            noise_range=[0.5, 1.0, 1.5, 2.0, 3.0]
        )
        for i in range(len(eps) - 1):
            assert eps[i] >= eps[i + 1], (
                f"ε should decrease with noise: eps[{i}]={eps[i]}, eps[{i+1}]={eps[i+1]}"
            )

    def test_str_output(self):
        result = self.analyzer.compute_epsilon(200, 0.01)
        s = str(result)
        assert "ε" in s and "δ" in s


class TestDPResult:

    def test_strong_privacy_threshold(self):
        result = DPResult(
            epsilon=0.5, delta=1e-5, noise_multiplier=3.0,
            num_steps=100, sample_rate=0.001
        )
        assert result.privacy_level == "🟢 Strong"

    def test_negligible_privacy_threshold(self):
        result = DPResult(
            epsilon=50.0, delta=1e-5, noise_multiplier=0.1,
            num_steps=10000, sample_rate=0.5
        )
        assert result.privacy_level == "🔴 Negligible"
