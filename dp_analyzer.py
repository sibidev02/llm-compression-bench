"""
dp_analyzer.py — Differential Privacy budget analysis using the Rényi DP accountant.

Computes the privacy budget (ε, δ) for a training run given:
  - noise_multiplier: ratio of Gaussian noise std to gradient clipping norm
  - sample_rate: fraction of data sampled per step (batch_size / dataset_size)
  - num_steps: total training steps
  - delta: target δ (typically 1/dataset_size)

Reference:
  Mironov (2017) — "Rényi Differential Privacy"
  Abadi et al. (2016) — "Deep Learning with Differential Privacy"
"""

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class DPConfig:
    noise_multiplier: float = 1.1   # σ / C (higher = more private, less accurate)
    delta: float = 1e-5             # failure probability
    max_grad_norm: float = 1.0      # gradient clipping norm C


@dataclass
class DPResult:
    epsilon: float
    delta: float
    noise_multiplier: float
    num_steps: int
    sample_rate: float
    privacy_level: str = field(init=False)

    def __post_init__(self):
        if self.epsilon < 1.0:
            self.privacy_level = "🟢 Strong"
        elif self.epsilon < 5.0:
            self.privacy_level = "🟡 Moderate"
        elif self.epsilon < 10.0:
            self.privacy_level = "🟠 Weak"
        else:
            self.privacy_level = "🔴 Negligible"

    def __str__(self):
        return (
            f"Privacy Budget: ε = {self.epsilon:.4f}, δ = {self.delta:.1e}\n"
            f"  Noise multiplier: σ = {self.noise_multiplier}\n"
            f"  Steps: {self.num_steps}, Sample rate: {self.sample_rate:.4f}\n"
            f"  Privacy level: {self.privacy_level}"
        )


class DPAnalyzer:
    """
    Computes (ε, δ)-DP guarantees using a simplified Rényi DP accountant.

    For production use, replace with `opacus.accountants.RDPAccountant`
    which implements the full PRV/RDP accounting used in research.
    """

    def __init__(self, config: Optional[DPConfig] = None):
        self.config = config or DPConfig()

    def compute_epsilon(
        self,
        num_steps: int,
        sample_rate: float,
        orders: Optional[list] = None,
    ) -> DPResult:
        """
        Compute ε using the moments accountant / RDP composition.

        Args:
            num_steps: Number of gradient steps taken.
            sample_rate: q = batch_size / dataset_size.
            orders: Rényi orders to evaluate (default: range 2..64).

        Returns:
            DPResult with computed ε.
        """
        if orders is None:
            orders = list(range(2, 65)) + [128, 256]

        sigma = self.config.noise_multiplier
        delta = self.config.delta

        # Compute RDP at each order, then convert to (ε, δ)-DP
        rdp_budgets = [
            self._rdp_gaussian_mechanism(order, sigma, sample_rate, num_steps)
            for order in orders
        ]

        # Convert RDP to (ε, δ)-DP using tightest known bound
        epsilons = [
            rdp - math.log(delta) / (order - 1)
            for rdp, order in zip(rdp_budgets, orders)
        ]

        best_epsilon = min(epsilons)

        return DPResult(
            epsilon=best_epsilon,
            delta=delta,
            noise_multiplier=sigma,
            num_steps=num_steps,
            sample_rate=sample_rate,
        )

    def _rdp_gaussian_mechanism(
        self, order: float, sigma: float, q: float, steps: int
    ) -> float:
        """
        RDP of the subsampled Gaussian mechanism (Poisson subsampling).
        Uses a simplified tight bound from Mironov et al. (2019).
        """
        if order == 1:
            return q * steps / (sigma ** 2)

        # Single-step RDP via subsampling amplification (approximate)
        # Full implementation should use the exact formula from
        # https://arxiv.org/abs/1702.07476
        rdp_single = order / (2 * sigma ** 2)

        # Guard against overflow for high orders or low noise
        log_term = rdp_single * 2
        if log_term > 700:
            # When exponent is huge, log(1 + q²*(exp(x)-1)) ≈ log(q²*exp(x)) = 2log(q) + x
            rdp_subsampled = (2 * math.log(max(q, 1e-300)) + log_term) / 2
        else:
            rdp_subsampled = math.log(
                1 + q ** 2 * (math.exp(log_term) - 1)
            ) / 2  # simplified bound

        return steps * rdp_subsampled

    def privacy_cost_curve(
        self,
        max_steps: int,
        sample_rate: float,
        step_size: int = 100,
    ) -> tuple[list[int], list[float]]:
        """
        Compute ε as a function of training steps (for plotting).

        Returns:
            (steps_list, epsilon_list)
        """
        steps_range = list(range(step_size, max_steps + step_size, step_size))
        epsilons = [
            self.compute_epsilon(s, sample_rate).epsilon
            for s in steps_range
        ]
        return steps_range, epsilons

    def noise_vs_accuracy_tradeoff(
        self,
        num_steps: int,
        sample_rate: float,
        noise_range: Optional[list] = None,
    ) -> tuple[list[float], list[float]]:
        """
        Show how increasing noise reduces privacy budget (better privacy).

        Returns:
            (noise_multipliers, epsilons)
        """
        if noise_range is None:
            noise_range = [0.5, 0.8, 1.0, 1.1, 1.3, 1.5, 2.0, 3.0]

        original_sigma = self.config.noise_multiplier
        epsilons = []
        for sigma in noise_range:
            self.config.noise_multiplier = sigma
            result = self.compute_epsilon(num_steps, sample_rate)
            epsilons.append(result.epsilon)

        self.config.noise_multiplier = original_sigma
        return noise_range, epsilons


# ── Quick demo ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    config = DPConfig(noise_multiplier=1.1, delta=1e-5)
    analyzer = DPAnalyzer(config)

    # Typical student training scenario: 5000 samples, batch 64, 3 epochs
    dataset_size = 5000
    batch_size = 64
    epochs = 3
    sample_rate = batch_size / dataset_size
    steps = (dataset_size // batch_size) * epochs

    result = analyzer.compute_epsilon(num_steps=steps, sample_rate=sample_rate)
    print(result)

    print("\nNoise vs. Privacy tradeoff:")
    noises, eps = analyzer.noise_vs_accuracy_tradeoff(steps, sample_rate)
    for n, e in zip(noises, eps):
        bar = "█" * max(1, int(min(e, 20)))
        print(f"  σ={n:.1f}  ε={e:6.2f}  {bar}")
