#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "click",
#     "torch",
#     "datasets",
#     "pandas",
#     "unsloth",
# ]
# ///
"""Compare baseline vs. fine-tuned outputs on prompt consistency, compile success,
and a simple quality summary.

For stronger Rust evaluation, benchmarks like RustEvo² and related Rust
code-generation research emphasize compiler validity and API correctness as
central signals.
"""

import json
import re
import subprocess
from pathlib import Path

import click
import pandas as pd
from datasets import load_dataset
from unsloth import FastLanguageModel

RUST_BLOCK = re.compile(r"```rust(.*?)```", flags=re.S)
ANY_BLOCK = re.compile(r"```(.*?)```", flags=re.S)


def extract_code(text: str) -> str:
    if match := RUST_BLOCK.search(text):
        return match.group(1).strip()
    if match := ANY_BLOCK.search(text):
        return match.group(1).strip()
    return text.strip()


def compile_check(code: str, workdir: Path) -> tuple[bool, str]:
    workdir.mkdir(parents=True, exist_ok=True)
    src = workdir / "main.rs"
    src.write_text(code, encoding="utf-8")
    cmd = ["rustc", "--edition=2021", str(src), "-o", str(workdir / "bin")]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode == 0, result.stderr[-2000:]


def generate(model, tokenizer, prompt: str, max_new_tokens: int = 256) -> str:
    messages = [{"role": "user", "content": prompt}]
    input_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    ).to(model.device)
    output = model.generate(input_ids=input_ids, max_new_tokens=max_new_tokens, do_sample=False)
    return tokenizer.decode(output[0], skip_special_tokens=True)


def load_model(name: str):
    return FastLanguageModel.from_pretrained(
        model_name=name,
        max_seq_length=2048,
        load_in_4bit=True,
    )


@click.command()
@click.option("--baseline", default="unsloth/Llama-3.2-3B-Instruct", show_default=True)
@click.option("--finetuned", default="output/merged", show_default=True)
@click.option(
    "--test",
    "test_path",
    default=Path("data/splits/test.jsonl"),
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    show_default=True,
)
@click.option(
    "--outdir",
    default=Path("output/eval"),
    type=click.Path(file_okay=False, path_type=Path),
    show_default=True,
)
def main(baseline: str, finetuned: str, test_path: Path, outdir: Path) -> None:
    """Evaluate baseline vs fine-tuned models with rustc compile checks."""
    outdir.mkdir(parents=True, exist_ok=True)

    base_model, base_tok = load_model(baseline)
    ft_model, ft_tok = load_model(finetuned)

    test_ds = load_dataset("json", data_files=str(test_path), split="train")

    rows = []
    for ex in test_ds:
        prompt = f"{ex['instruction']}\n\n{ex['input']}"
        base_text = generate(base_model, base_tok, prompt)
        ft_text = generate(ft_model, ft_tok, prompt)

        base_ok, base_err = compile_check(extract_code(base_text), outdir / "baseline")
        ft_ok, ft_err = compile_check(extract_code(ft_text), outdir / "finetuned")

        rows.append(
            {
                "id": ex.get("id", ""),
                "prompt": prompt,
                "baseline_text": base_text,
                "finetuned_text": ft_text,
                "baseline_compile_ok": base_ok,
                "finetuned_compile_ok": ft_ok,
                "baseline_stderr": base_err,
                "finetuned_stderr": ft_err,
                "baseline_has_rust_block": "```rust" in base_text,
                "finetuned_has_rust_block": "```rust" in ft_text,
                "baseline_len": len(base_text),
                "finetuned_len": len(ft_text),
            }
        )

    results_path = outdir / "results.json"
    results_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    df = pd.DataFrame(rows)
    summary = pd.DataFrame(
        [
            {
                "n": len(df),
                "baseline_compile_rate": df["baseline_compile_ok"].mean() if len(df) else 0.0,
                "finetuned_compile_rate": df["finetuned_compile_ok"].mean() if len(df) else 0.0,
                "baseline_rust_block_rate": df["baseline_has_rust_block"].mean()
                if len(df)
                else 0.0,
                "finetuned_rust_block_rate": df["finetuned_has_rust_block"].mean()
                if len(df)
                else 0.0,
            }
        ]
    )
    summary.to_csv(outdir / "summary.csv", index=False)
    click.echo(summary.to_string(index=False))


if __name__ == "__main__":
    main()
