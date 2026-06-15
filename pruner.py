"""
pruner.py — Magnitude-based and structured pruning for transformer LLMs.

Implements:
  - Unstructured pruning: zero out lowest-magnitude weights globally
  - Structured pruning: remove entire attention heads by output norm
  - Sparsity analysis: report per-layer and global sparsity stats
"""

import torch
import torch.nn.utils.prune as prune
from dataclasses import dataclass
from typing import Optional


@dataclass
class PruningResult:
    method: str
    sparsity_target: float
    actual_sparsity: float
    params_before: int
    params_nonzero_after: int
    size_reduction_pct: float


def apply_unstructured_pruning(
    model: torch.nn.Module,
    sparsity: float = 0.3,
    layer_types: tuple = (torch.nn.Linear,),
) -> PruningResult:
    """
    Apply global magnitude-based unstructured pruning.

    Zeroes out `sparsity` fraction of the smallest-magnitude weights
    across all layers of the given types.

    Args:
        model: The model to prune (modified in-place).
        sparsity: Fraction of weights to zero out (0.0–1.0).
        layer_types: Which layer classes to target.
    """
    params_before = sum(p.numel() for p in model.parameters())

    # Collect (module, param_name) pairs for target layers
    parameters_to_prune = [
        (module, "weight")
        for module in model.modules()
        if isinstance(module, layer_types)
    ]

    print(f"[Pruner] Applying global unstructured pruning "
          f"(sparsity={sparsity:.0%}) to {len(parameters_to_prune)} layers...")

    prune.global_unstructured(
        parameters_to_prune,
        pruning_method=prune.L1Unstructured,
        amount=sparsity,
    )

    # Make pruning permanent (remove masks, keep zeroed weights)
    for module, name in parameters_to_prune:
        prune.remove(module, name)

    actual_sparsity = _compute_sparsity(model)
    nonzero = sum((p != 0).sum().item() for p in model.parameters())

    return PruningResult(
        method="Unstructured (L1)",
        sparsity_target=sparsity,
        actual_sparsity=actual_sparsity,
        params_before=params_before,
        params_nonzero_after=nonzero,
        size_reduction_pct=(1 - nonzero / params_before) * 100,
    )


def apply_structured_head_pruning(
    model: torch.nn.Module,
    prune_ratio: float = 0.25,
) -> PruningResult:
    """
    Structured pruning: zero out entire attention heads with smallest L2 norm.

    This is a simplified implementation that zeroes the output projection
    weights corresponding to the lowest-norm heads. A full implementation
    would also update the model config to reduce num_heads.

    Args:
        model: Causal LM with attention layers exposing `.weight` on projections.
        prune_ratio: Fraction of heads to prune per layer.
    """
    params_before = sum(p.numel() for p in model.parameters())
    heads_pruned = 0

    for name, module in model.named_modules():
        # Target output projection layers in self-attention
        if hasattr(module, "o_proj") or (
            hasattr(module, "out_proj") and "attn" in name.lower()
        ):
            proj = getattr(module, "o_proj", None) or getattr(module, "out_proj")
            weight = proj.weight  # shape: [out_dim, in_dim]

            n_heads_to_prune = max(1, int(prune_ratio * weight.shape[1]))
            head_norms = weight.norm(dim=0)

            # Find heads (columns) with smallest norm
            _, prune_indices = torch.topk(head_norms, n_heads_to_prune, largest=False)
            weight.data[:, prune_indices] = 0.0
            heads_pruned += n_heads_to_prune

    actual_sparsity = _compute_sparsity(model)
    nonzero = sum((p != 0).sum().item() for p in model.parameters())

    print(f"[Pruner] Structured pruning: zeroed {heads_pruned} head columns.")

    return PruningResult(
        method="Structured (Head L2)",
        sparsity_target=prune_ratio,
        actual_sparsity=actual_sparsity,
        params_before=params_before,
        params_nonzero_after=nonzero,
        size_reduction_pct=(1 - nonzero / params_before) * 100,
    )


def sparsity_report(model: torch.nn.Module) -> dict:
    """Return per-layer sparsity and global sparsity."""
    report = {}
    total, zeros = 0, 0

    for name, param in model.named_parameters():
        n = param.numel()
        z = (param == 0).sum().item()
        report[name] = {"sparsity": z / n, "params": n}
        total += n
        zeros += z

    report["__global__"] = {"sparsity": zeros / total, "params": total}
    return report


def _compute_sparsity(model: torch.nn.Module) -> float:
    total = sum(p.numel() for p in model.parameters())
    zeros = sum((p == 0).sum().item() for p in model.parameters())
    return zeros / total if total > 0 else 0.0
