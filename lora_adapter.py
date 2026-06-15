"""
lora_adapter.py — Low-Rank Adaptation (LoRA) for causal LLMs using PEFT.

Injects trainable rank-decomposition matrices into attention layers,
enabling efficient fine-tuning with a fraction of the parameters.
"""

from dataclasses import dataclass
from typing import Optional

import torch
from peft import LoraConfig, TaskType, get_peft_model, PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from datasets import Dataset


@dataclass
class LoRAConfig:
    """Hyperparameters for LoRA injection."""
    rank: int = 8                      # Rank of decomposition matrices
    alpha: int = 16                    # LoRA scaling factor
    dropout: float = 0.05
    target_modules: tuple = ("q_proj", "v_proj")  # Which layers to adapt
    bias: str = "none"


def inject_lora(model_name: str, lora_cfg: Optional[LoRAConfig] = None) -> tuple:
    """
    Load a base model and inject LoRA adapters.

    Returns:
        (peft_model, tokenizer, trainable_param_ratio)
    """
    if lora_cfg is None:
        lora_cfg = LoRAConfig()

    print(f"[LoRA] Loading base model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_cfg.rank,
        lora_alpha=lora_cfg.alpha,
        lora_dropout=lora_cfg.dropout,
        target_modules=list(lora_cfg.target_modules),
        bias=lora_cfg.bias,
    )

    peft_model = get_peft_model(model, peft_config)
    ratio = _trainable_param_ratio(peft_model)

    print(f"[LoRA] Injected adapters — trainable params: {ratio*100:.2f}% of total")
    peft_model.print_trainable_parameters()

    return peft_model, tokenizer, ratio


def _trainable_param_ratio(model: torch.nn.Module) -> float:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable / total if total > 0 else 0.0


def fine_tune(
    peft_model,
    tokenizer,
    texts: list[str],
    output_dir: str = "./lora_output",
    epochs: int = 1,
    batch_size: int = 2,
    max_length: int = 128,
) -> None:
    """
    Fine-tune a LoRA model on a list of plain text strings.
    Designed for quick demonstration on small datasets.
    """
    def tokenize(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )

    dataset = Dataset.from_dict({"text": texts})
    tokenized = dataset.map(tokenize, batched=True, remove_columns=["text"])

    args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=4,
        fp16=True,
        logging_steps=10,
        save_strategy="no",
        report_to="none",
    )

    trainer = Trainer(
        model=peft_model,
        args=args,
        train_dataset=tokenized,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )

    print("[LoRA] Starting fine-tuning...")
    trainer.train()
    print(f"[LoRA] Done. Adapters saved to {output_dir}")
    peft_model.save_pretrained(output_dir)
