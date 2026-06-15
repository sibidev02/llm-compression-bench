# 🧠 LLM Compression Bench

A benchmarking framework for **LLM compression techniques** (Quantization, LoRA, Pruning) with **privacy-aware evaluation** using Differential Privacy analysis.

Built as a demonstration project aligned with research at [DLR Institute for Data Science, Jena](https://www.dlr.de/de/das-dlr/standorte-und-bueros/jena).

---

## 🔬 What This Project Does

| Module | Technique | Purpose |
|--------|-----------|---------|
| `quantizer.py` | INT8 / INT4 Quantization | Reduce model memory footprint |
| `lora_adapter.py` | Low-Rank Adaptation (LoRA) | Parameter-efficient fine-tuning |
| `pruner.py` | Magnitude-based Pruning | Remove redundant weights |
| `dp_analyzer.py` | Differential Privacy (ε-δ) | Privacy budget analysis |
| `benchmark.py` | Reasoning / QA Benchmarks | Evaluate accuracy vs. compression |

---

## 📊 Example Results

```
Model               | Params  | Size   | Accuracy | Speedup
--------------------|---------|--------|----------|--------
Qwen2.5-0.5B (base)| 494M    | 1.0 GB | 58.3%    | 1.0x
+ INT8 Quant        | 494M    | 0.5 GB | 57.9%    | 1.6x
+ INT4 Quant        | 494M    | 0.3 GB | 56.1%    | 2.1x
+ LoRA (r=8)        | +3.1M   | +12MB  | 61.2%    | 1.0x
+ Pruning (30%)     | 346M    | 0.7 GB | 56.8%    | 1.3x
```

---

## 🚀 Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/llm-compression-bench
cd llm-compression-bench
pip install -r requirements.txt

# Run quantization benchmark
python scripts/run_benchmark.py --model Qwen/Qwen2.5-0.5B --method int8

# Run LoRA fine-tuning
python scripts/run_lora.py --model Qwen/Qwen2.5-0.5B --rank 8

# Run full comparison
python scripts/compare_all.py --model Qwen/Qwen2.5-0.5B
```

---

## 🔐 Privacy Module

The `dp_analyzer.py` module computes the **privacy budget** (ε) for any training run using the Rényi Differential Privacy accountant:

```python
from src.dp_analyzer import DPAnalyzer

analyzer = DPAnalyzer(noise_multiplier=1.1, delta=1e-5)
epsilon = analyzer.compute_epsilon(num_steps=1000, sample_rate=0.01)
print(f"Privacy budget ε = {epsilon:.2f}  (lower = more private)")
```

---

## 📁 Project Structure

```
llm-compression-bench/
├── src/
│   ├── quantizer.py       # INT8/INT4 quantization wrapper
│   ├── lora_adapter.py    # LoRA injection & training
│   ├── pruner.py          # Magnitude & structured pruning
│   ├── dp_analyzer.py     # Differential Privacy budget tracker
│   ├── benchmark.py       # Evaluation harness
│   └── visualizer.py      # Plot generation
├── scripts/
│   ├── run_benchmark.py   # CLI entry point
│   ├── run_lora.py        # LoRA training script
│   └── compare_all.py     # Full comparison pipeline
├── notebooks/
│   └── exploration.ipynb  # Interactive analysis
├── results/               # Auto-generated plots & tables
├── requirements.txt
└── README.md
```

---

## 🧪 Benchmarks Used

- **HellaSwag** — commonsense reasoning
- **TruthfulQA** — factual accuracy
- **GSM8K** — grade-school math
- Custom **German-language** subset (relevant for DLR research context)

---

## 🛠️ Tech Stack

- `transformers` + `peft` — Hugging Face ecosystem
- `bitsandbytes` — INT8/INT4 quantization
- `torch` — PyTorch backend
- `opacus` — Differential Privacy for PyTorch
- `evaluate` + `lm-eval` — benchmark evaluation
- `matplotlib` / `seaborn` — visualization

---

## 📖 References

- Hu et al. (2021) — [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- Dettmers et al. (2022) — [LLM.int8(): 8-bit Matrix Multiplication](https://arxiv.org/abs/2208.07339)
- Abadi et al. (2016) — [Deep Learning with Differential Privacy](https://arxiv.org/abs/1607.00133)
- Frantar & Alistarh (2023) — [SparseGPT: Unstructured Pruning](https://arxiv.org/abs/2301.00774)

---

## 👤 Author

Built by [Your Name] — CS/Data Science student, interested in efficient and trustworthy AI systems.

Inspired by open research problems at DLR Institute for Data Science, Jena.
