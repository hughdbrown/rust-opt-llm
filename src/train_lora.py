#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "click",
#     "torch",
#     "datasets",
#     "transformers",
#     "trl",
#     "unsloth",
# ]
# ///
"""Load Llama 3.2 through Unsloth, fine-tune with LoRA, and save a merged checkpoint.

Unsloth documents that its Llama 3.2 fine-tuning path is substantially faster and
lighter on memory than a conventional HF + FlashAttention 2 stack.
"""

from pathlib import Path

import click
import torch
from datasets import load_dataset
from transformers import TrainingArguments
from trl import SFTTrainer
from unsloth import FastLanguageModel


@click.command()
@click.option("--model", default="unsloth/Llama-3.2-3B-Instruct", show_default=True)
@click.option(
    "--train",
    "train_path",
    default=Path("data/splits/train.jsonl"),
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    show_default=True,
)
@click.option(
    "--valid",
    "valid_path",
    default=Path("data/splits/valid.jsonl"),
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    show_default=True,
)
@click.option(
    "--outdir",
    default=Path("output/checkpoints"),
    type=click.Path(file_okay=False, path_type=Path),
    show_default=True,
)
@click.option(
    "--merged",
    "merged_dir",
    default=Path("output/merged"),
    type=click.Path(file_okay=False, path_type=Path),
    show_default=True,
)
@click.option("--max-seq-length", default=2048, show_default=True)
@click.option("--epochs", default=3, show_default=True)
@click.option("--batch-size", default=2, show_default=True)
@click.option("--grad-accum", default=4, show_default=True)
@click.option("--lr", default=2e-4, show_default=True)
def main(
    model: str,
    train_path: Path,
    valid_path: Path,
    outdir: Path,
    merged_dir: Path,
    max_seq_length: int,
    epochs: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
) -> None:
    """Fine-tune a Llama 3.2 model with LoRA on Rust commit triples."""
    peft_model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model,
        max_seq_length=max_seq_length,
        load_in_4bit=True,
    )

    peft_model = FastLanguageModel.get_peft_model(
        peft_model,
        r=16,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    train_ds = load_dataset("json", data_files=str(train_path), split="train")
    valid_ds = load_dataset("json", data_files=str(valid_path), split="train")

    has_cuda = torch.cuda.is_available()
    bf16_supported = has_cuda and torch.cuda.is_bf16_supported()
    training_args = TrainingArguments(
        output_dir=str(outdir),
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=epochs,
        learning_rate=lr,
        warmup_ratio=0.05,
        logging_steps=1,
        save_strategy="epoch",
        eval_strategy="epoch",
        fp16=has_cuda and not bf16_supported,
        bf16=bf16_supported,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        seed=42,
    )

    def format_example(ex: dict) -> str:
        return ex["text"] + tokenizer.eos_token

    trainer = SFTTrainer(
        model=peft_model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        max_seq_length=max_seq_length,
        formatting_func=format_example,
        args=training_args,
    )

    trainer.train()

    merged_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained_merged(str(merged_dir), tokenizer, save_method="merged_16bit")
    tokenizer.save_pretrained(str(merged_dir))

    click.echo(f"saved merged model to {merged_dir}")


if __name__ == "__main__":
    main()
