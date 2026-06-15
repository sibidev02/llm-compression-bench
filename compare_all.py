"""
compare_all.py — End-to-end compression benchmark pipeline.

Usage:
    python scripts/compare_all.py --model Qwen/Qwen2.5-0.5B
    python scripts/compare_all.py --model microsoft/phi-2 --skip-int4

This script:
  1. Loads the model in baseline, INT8, and INT4 precision
  2. Evaluates perplexity, accuracy, and throughput for each
  3. Runs a DP privacy budget analysis
  4. Saves comparison plots to results/
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

# Allow running from repo root
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.quantizer import load_baseline, load_int8, load_int4, get_model_size_mb
from src.benchmark import evaluate_perplexity, evaluate_multiple_choice, measure_throughput
from src.dp_analyzer import DPAnalyzer, DPConfig
from src.visualizer import (
    plot_compression_comparison,
    plot_privacy_budget_curve,
    plot_noise_tradeoff,
    plot_pareto_frontier,
)


def parse_args():
    parser = argparse.ArgumentParser(description="LLM Compression Benchmark")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B",
                        help="HuggingFace model name")
    parser.add_argument("--skip-int4", action="store_true",
                        help="Skip INT4 quantization (saves time/memory)")
    parser.add_argument("--n-ppl-samples", type=int, default=100,
                        help="Number of WikiText-2 samples for perplexity")
    return parser.parse_args()


def run_benchmark(result, n_ppl_samples: int) -> dict:
    """Run all evaluations for one quantization variant."""
    model, tokenizer = result.model, result.tokenizer
    return {
        "method": result.method,
        "size_mb": get_model_size_mb(model),
        "perplexity": evaluate_perplexity(model, tokenizer, n_samples=n_ppl_samples),
        "accuracy_pct": evaluate_multiple_choice(model, tokenizer) * 100,
        "tokens_per_second": measure_throughput(model, tokenizer),
    }


def main():
    args = parse_args()
    rows = []

    print("=" * 60)
    print(f"  LLM Compression Benchmark — {args.model}")
    print("=" * 60)

    # ── 1. Baseline ──────────────────────────────────────────────
    baseline = load_baseline(args.model)
    rows.append(run_benchmark(baseline, args.n_ppl_samples))
    del baseline  # free GPU memory

    # ── 2. INT8 Quantization ─────────────────────────────────────
    int8_result = load_int8(args.model)
    rows.append(run_benchmark(int8_result, args.n_ppl_samples))
    del int8_result

    # ── 3. INT4 Quantization ─────────────────────────────────────
    if not args.skip_int4:
        int4_result = load_int4(args.model)
        rows.append(run_benchmark(int4_result, args.n_ppl_samples))
        del int4_result

    # ── 4. Print table ───────────────────────────────────────────
    df = pd.DataFrame(rows)
    print("\n📊 Compression Results:")
    print(df.to_string(index=False, float_format="{:.2f}".format))
    df.to_csv("results/benchmark_results.csv", index=False)

    # ── 5. Plots ─────────────────────────────────────────────────
    plot_compression_comparison(df)
    plot_pareto_frontier(df)

    # ── 6. Differential Privacy Analysis ─────────────────────────
    print("\n🔐 Differential Privacy Analysis")
    config = DPConfig(noise_multiplier=1.1, delta=1e-5)
    analyzer = DPAnalyzer(config)

    # Assume fine-tuning on 10k samples with batch size 32 for 3 epochs
    dataset_size, batch_size, epochs = 10_000, 32, 3
    sample_rate = batch_size / dataset_size
    steps = (dataset_size // batch_size) * epochs

    result = analyzer.compute_epsilon(steps, sample_rate)
    print(result)

    # Plot privacy budget over training
    step_list, eps_list = analyzer.privacy_cost_curve(steps, sample_rate)
    plot_privacy_budget_curve(step_list, eps_list, config.noise_multiplier)

    noise_vals, eps_vals = analyzer.noise_vs_accuracy_tradeoff(steps, sample_rate)
    plot_noise_tradeoff(noise_vals, eps_vals)

    print("\n✅ All results saved to results/")


if __name__ == "__main__":
    main()
