#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "click",
# ]
# ///
"""Write a small synthetic commit dataset for smoke-testing the pipeline."""

import json
from pathlib import Path

import click

ROWS = [
    {
        "id": "s001",
        "repo": "synthetic/rust",
        "commit_sha": "s001",
        "commit_message": "Return the first item",
        "instruction": "Implement the Rust function described by the input.",
        "input": "Given a slice of i32, return the first element as Option<i32>.",
        "output": (
            "```rust\n"
            "pub fn first_item(values: &[i32]) -> Option<i32> {\n"
            "    values.first().copied()\n"
            "}\n"
            "```"
        ),
        "file_path": "src/lib.rs",
    },
    {
        "id": "s002",
        "repo": "synthetic/rust",
        "commit_sha": "s002",
        "commit_message": "Check if empty",
        "instruction": "Implement the Rust function described by the input.",
        "input": "Given a slice of strings, return true if it is empty.",
        "output": (
            "```rust\npub fn is_empty(values: &[String]) -> bool {\n    values.is_empty()\n}\n```"
        ),
        "file_path": "src/lib.rs",
    },
]


@click.command()
@click.option(
    "--out",
    "out_path",
    default=Path("data/raw_commits.jsonl"),
    type=click.Path(dir_okay=False, path_type=Path),
    show_default=True,
)
def main(out_path: Path) -> None:
    """Generate synthetic commit records for pipeline smoke tests."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in ROWS)
    click.echo(f"wrote {len(ROWS)} rows to {out_path}")


if __name__ == "__main__":
    main()
