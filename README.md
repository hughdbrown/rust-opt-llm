# Rust LLM LoRA Scaffold

This repo fine-tunes a Llama 3.2 model with Unsloth for Rust code generation.

## Files

- `scripts/fetch_git_commits.py`: Exports commit metadata and diffs from a local git repo to JSONL.
- `src/generate_synthetic_commits.py`: Writes a small synthetic dataset for smoke-testing the pipeline.
- `src/prepare_dataset.py`: Converts commit-style JSONL into instruction/input/output triples and splits.
- `src/train_lora.py`: Fine-tunes Llama 3.2 with LoRA using Unsloth.
- `src/evaluate_rust.py`: Compares baseline vs fine-tuned outputs using compile checks.
- `data/raw_commits.jsonl`: Input dataset in commit-style format.

## Install

Each script is a self-contained [uv script](https://docs.astral.sh/uv/guides/scripts/) with
inline PEP 723 dependency metadata — no venv setup is needed. With `uv` installed, run any
script directly (`./src/prepare_dataset.py ...`) or via `uv run src/prepare_dataset.py ...`;
uv resolves and caches the dependencies on first run.

For GPU training, install a CUDA-matched PyTorch build first, then install the remaining packages. Unsloth’s setup examples use the Unsloth package together with `trl`, `peft`, `accelerate`, and `bitsandbytes` for efficient LoRA fine-tuning [web:33][web:37].

## Data format

Each JSONL row should look like:

```json
{
  "id": "abc123",
  "repo": "owner/repo",
  "commit_sha": "abc123",
  "commit_message": "Fix iterator ownership",
  "instruction": "Repair the Rust code using the provided context.",
  "input": "Old code, diff, or failing test context here.",
  "output": "```rust\n// corrected code\n```",
  "file_path": "src/lib.rs"
}
```

## Workflow

```bash
uv run src/prepare_dataset.py --input data/raw_commits.jsonl --outdir data
uv run src/train_lora.py --train data/splits/train.jsonl --valid data/splits/valid.jsonl --merged output/merged
uv run src/evaluate_rust.py --finetuned output/merged --test data/splits/test.jsonl --outdir output/eval
```

## Notes

For Rust code generation, compilation and test pass rate are stronger evaluation signals than text similarity alone. Benchmarks in this area repeatedly show that compiler feedback and unit tests are essential for measuring real usefulness


# Real commit dataset format
Put your raw commit records into data/raw_commits.jsonl. Each line should look like this:

```json
{"id":"abc123","repo":"owner/repo","commit_sha":"abc123","commit_message":"Fix iterator ownership in parser","instruction":"Repair the Rust code using the provided context.","input":"Old code, diff, or failing test context here.","output":"```rust\n// corrected Rust code here\n```","file_path":"src/parser.rs"}
A better version is to store both the original buggy snippet and the final patch, because code-generation evaluation is much stronger when the output can be compiled and tested directly.
```

# How to run it
``` bash
uv run src/prepare_dataset.py --input data/raw_commits.jsonl --outdir data
uv run src/train_lora.py --train data/splits/train.jsonl --valid data/splits/valid.jsonl --merged output/merged
uv run src/evaluate_rust.py --finetuned output/merged --test data/splits/test.jsonl --outdir output/eval
```

# What improvement to expect
For a small Rust-only LoRA on Llama 3.2, the most likely gains are:

- More consistent Rust syntax and formatting.
- Better use of iterators, Option, Result, and ownership-friendly patterns.
- Better prompt adherence and fewer output shape errors.
- Moderate gains in compile success if the training set contains real fixed patches.

The improvement in true correctness depends heavily on your data quality; models trained on execution-verified fixes and API-evolution tasks improve more than models trained on plain commit messages or untested snippets. Training will usually be much faster and lighter with Unsloth, but inference speed after training will not change much unless you also quantize or switch runtimes.

I can turn this into a ready-to-run repo scaffold next, with pyproject.toml, requirements, and a sample raw_commits.jsonl generator.
