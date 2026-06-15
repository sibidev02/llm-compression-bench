"""
benchmark.py — Evaluation harness for compressed LLMs.

Supports:
  - Perplexity on WikiText-2 (standard LM quality metric)
  - Simple reasoning QA (HellaSwag-style multiple choice)
  - Throughput (tokens/second) measurement
"""

import math
import time
from dataclasses import dataclass
from typing import Optional

import torch
from datasets import load_dataset
from tqdm import tqdm


@dataclass
class BenchmarkResult:
    model_name: str
    compression_method: str
    perplexity: Optional[float]
    accuracy: Optional[float]       # 0.0–1.0
    tokens_per_second: float
    model_size_mb: float

    def summary(self) -> str:
        ppl = f"{self.perplexity:.2f}" if self.perplexity else "N/A"
        acc = f"{self.accuracy*100:.1f}%" if self.accuracy else "N/A"
        return (
            f"{'Method':<22} {'PPL':>8} {'Acc':>8} {'TPS':>8} {'Size (MB)':>12}\n"
            f"{self.compression_method:<22} {ppl:>8} {acc:>8} "
            f"{self.tokens_per_second:>8.1f} {self.model_size_mb:>12.1f}"
        )


def evaluate_perplexity(
    model,
    tokenizer,
    n_samples: int = 200,
    max_length: int = 512,
    stride: int = 256,
) -> float:
    """
    Compute perplexity on a subset of WikiText-2 test split.
    Lower = better language model quality.
    """
    print("[Benchmark] Computing perplexity on WikiText-2...")

    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(dataset["text"][:n_samples])

    encodings = tokenizer(text, return_tensors="pt")
    input_ids = encodings.input_ids

    device = next(model.parameters()).device
    nlls = []
    prev_end = 0

    for begin in tqdm(range(0, input_ids.size(1), stride), desc="PPL"):
        end = min(begin + max_length, input_ids.size(1))
        target_len = end - prev_end

        chunk = input_ids[:, begin:end].to(device)
        target = chunk.clone()
        target[:, :-target_len] = -100  # mask context tokens

        with torch.no_grad():
            outputs = model(chunk, labels=target)
            nll = outputs.loss * target_len

        nlls.append(nll)
        prev_end = end

        if end == input_ids.size(1):
            break

    ppl = math.exp(torch.stack(nlls).sum() / prev_end)
    print(f"[Benchmark] Perplexity = {ppl:.2f}")
    return ppl


def evaluate_multiple_choice(
    model,
    tokenizer,
    examples: Optional[list[dict]] = None,
) -> float:
    """
    Evaluate zero-shot accuracy on multiple-choice questions.

    Each example is a dict:
      {"question": str, "choices": [str, ...], "answer": int (0-indexed)}

    Scoring: pick the choice with highest conditional log-probability.
    """
    if examples is None:
        examples = _default_mc_examples()

    print(f"[Benchmark] Evaluating {len(examples)} multiple-choice questions...")
    device = next(model.parameters()).device
    correct = 0

    for ex in examples:
        question = ex["question"]
        scores = []

        for choice in ex["choices"]:
            prompt = f"{question} {choice}"
            inputs = tokenizer(prompt, return_tensors="pt").to(device)

            with torch.no_grad():
                outputs = model(**inputs, labels=inputs["input_ids"])
                # Use negative loss (log-prob) as score
                scores.append(-outputs.loss.item())

        if scores.index(max(scores)) == ex["answer"]:
            correct += 1

    accuracy = correct / len(examples)
    print(f"[Benchmark] Accuracy = {accuracy*100:.1f}% ({correct}/{len(examples)})")
    return accuracy


def measure_throughput(
    model,
    tokenizer,
    prompt: str = "Artificial intelligence in aerospace applications:",
    n_tokens: int = 100,
    n_runs: int = 5,
) -> float:
    """Measure inference throughput in tokens per second."""
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    # Warm-up
    with torch.no_grad():
        model.generate(**inputs, max_new_tokens=10, do_sample=False)

    times = []
    with torch.no_grad():
        for _ in range(n_runs):
            t0 = time.perf_counter()
            model.generate(**inputs, max_new_tokens=n_tokens, do_sample=False)
            times.append(time.perf_counter() - t0)

    avg_time = sum(times) / len(times)
    tps = n_tokens / avg_time
    print(f"[Benchmark] Throughput = {tps:.1f} tokens/sec")
    return tps


def _default_mc_examples() -> list[dict]:
    """Small built-in QA set covering reasoning and science."""
    return [
        {
            "question": "Which of the following best describes a neural network?",
            "choices": [
                "A system of interconnected layers that learns data representations.",
                "A rule-based expert system with handcrafted logic.",
                "A database indexing algorithm.",
                "A sorting algorithm for tabular data.",
            ],
            "answer": 0,
        },
        {
            "question": "Quantization reduces model size by:",
            "choices": [
                "Removing entire layers from the network.",
                "Representing weights with fewer bits.",
                "Increasing the learning rate during training.",
                "Augmenting the training dataset.",
            ],
            "answer": 1,
        },
        {
            "question": "LoRA fine-tunes a model by:",
            "choices": [
                "Retraining all parameters from scratch.",
                "Freezing all layers and training a new head.",
                "Injecting low-rank matrices into existing weight matrices.",
                "Distilling knowledge from a teacher model.",
            ],
            "answer": 2,
        },
        {
            "question": "Differential Privacy protects training data by:",
            "choices": [
                "Encrypting the model weights after training.",
                "Adding calibrated noise to gradients during training.",
                "Deleting sensitive records before training.",
                "Using a federated network topology.",
            ],
            "answer": 1,
        },
        {
            "question": "DLR stands for:",
            "choices": [
                "Deutsche Luft- und Raumfahrt",
                "Deutsches Zentrum für Luft- und Raumfahrt",
                "Data Learning and Research institute",
                "Dynamic Layer Reduction",
            ],
            "answer": 1,
        },
    ]
