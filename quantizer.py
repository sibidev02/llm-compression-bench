"""
quantizer.py — INT8 and INT4 quantization wrapper using bitsandbytes.

Supports loading any HuggingFace causal LM in 8-bit or 4-bit precision
and measuring the resulting memory footprint and inference latency.
"""

import time
import torch
from dataclasses import dataclass
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


@dataclass
class QuantizationResult:
    method: str
    model_size_mb: float
    load_time_s: float
    tokens_per_second: float
    model: object
    tokenizer: object


def get_model_size_mb(model: torch.nn.Module) -> float:
    """Estimate model size in MB by summing parameter storage."""
    total_bytes = sum(
        p.numel() * p.element_size() for p in model.parameters()
    )
    return total_bytes / (1024 ** 2)


def load_baseline(model_name: str, device: str = "auto") -> QuantizationResult:
    """Load model in full float16 precision (baseline)."""
    print(f"[Quantizer] Loading baseline (fp16): {model_name}")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map=device,
    )
    load_time = time.time() - t0

    tps = _measure_throughput(model, tokenizer)
    return QuantizationResult(
        method="fp16 (baseline)",
        model_size_mb=get_model_size_mb(model),
        load_time_s=load_time,
        tokens_per_second=tps,
        model=model,
        tokenizer=tokenizer,
    )


def load_int8(model_name: str, device: str = "auto") -> QuantizationResult:
    """Load model with INT8 quantization via bitsandbytes."""
    print(f"[Quantizer] Loading INT8: {model_name}")
    config = BitsAndBytesConfig(load_in_8bit=True)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=config,
        device_map=device,
    )
    load_time = time.time() - t0

    tps = _measure_throughput(model, tokenizer)
    return QuantizationResult(
        method="INT8",
        model_size_mb=get_model_size_mb(model),
        load_time_s=load_time,
        tokens_per_second=tps,
        model=model,
        tokenizer=tokenizer,
    )


def load_int4(model_name: str, device: str = "auto") -> QuantizationResult:
    """Load model with INT4 (NF4) quantization via bitsandbytes."""
    print(f"[Quantizer] Loading INT4 (NF4): {model_name}")
    config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=config,
        device_map=device,
    )
    load_time = time.time() - t0

    tps = _measure_throughput(model, tokenizer)
    return QuantizationResult(
        method="INT4 (NF4)",
        model_size_mb=get_model_size_mb(model),
        load_time_s=load_time,
        tokens_per_second=tps,
        model=model,
        tokenizer=tokenizer,
    )


def _measure_throughput(
    model, tokenizer, prompt: str = "The German Aerospace Center (DLR) researches",
    n_tokens: int = 50, n_runs: int = 3
) -> float:
    """Generate tokens and return average tokens/second."""
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    latencies = []
    with torch.no_grad():
        for _ in range(n_runs):
            t0 = time.time()
            model.generate(**inputs, max_new_tokens=n_tokens, do_sample=False)
            latencies.append(time.time() - t0)

    avg_latency = sum(latencies) / len(latencies)
    return n_tokens / avg_latency
