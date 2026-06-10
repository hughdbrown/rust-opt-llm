#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "click",
# ]
# ///
"""Ingest commit-style JSONL, normalize it into instruction/input/output triples,
and create train/valid/test splits."""

import json
import random
from pathlib import Path

import click


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def normalize_commit(row: dict) -> dict | None:
    instruction = (
        row.get("instruction")
        or row.get("commit_message")
        or "Transform the Rust code according to the input."
    )
    input_text = row.get("input") or row.get("diff") or row.get("context") or ""
    output = row.get("output") or row.get("final_code") or row.get("patched_code") or ""
    if not output.strip():
        return None
    text = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Output:\n{output}\n"
    return {
        "id": row.get("id") or row.get("commit_id") or row.get("sha") or "",
        "instruction": instruction,
        "input": input_text,
        "output": output,
        "text": text,
        "source_repo": row.get("repo", ""),
        "commit_sha": row.get("commit_sha", row.get("sha", "")),
        "file_path": row.get("file_path", ""),
        "language": "rust",
    }


def split_rows(
    rows: list[dict], train: float, valid: float, seed: int
) -> tuple[list[dict], list[dict], list[dict]]:
    rnd = random.Random(seed)
    shuffled = rows[:]
    rnd.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * train)
    n_valid = int(n * valid)
    return (
        shuffled[:n_train],
        shuffled[n_train : n_train + n_valid],
        shuffled[n_train + n_valid :],
    )


@click.command()
@click.option(
    "--input",
    "input_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="raw_commits.jsonl",
)
@click.option(
    "--outdir",
    default=Path("data"),
    type=click.Path(file_okay=False, path_type=Path),
    show_default=True,
)
@click.option("--train", default=0.8, show_default=True)
@click.option("--valid", default=0.1, show_default=True)
@click.option("--test", default=0.1, show_default=True)
@click.option("--seed", default=42, show_default=True)
def main(
    input_path: Path, outdir: Path, train: float, valid: float, test: float, seed: int
) -> None:
    """Convert raw commit records into training triples and splits."""
    if abs((train + valid + test) - 1.0) > 1e-9:
        raise click.ClickException(
            f"split fractions must sum to 1.0, got {train + valid + test:g}"
        )

    raw = read_jsonl(input_path)
    rows = [nr for r in raw if (nr := normalize_commit(r)) is not None]

    train_rows, valid_rows, test_rows = split_rows(rows, train, valid, seed)

    write_jsonl(outdir / "rust_triplets.jsonl", rows)
    write_jsonl(outdir / "splits" / "train.jsonl", train_rows)
    write_jsonl(outdir / "splits" / "valid.jsonl", valid_rows)
    write_jsonl(outdir / "splits" / "test.jsonl", test_rows)

    click.echo(f"wrote {len(rows)} examples")
    click.echo(f"train={len(train_rows)} valid={len(valid_rows)} test={len(test_rows)}")


if __name__ == "__main__":
    main()
