#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "click",
# ]
# ///
"""Export commit metadata and diffs from a local git repo to JSONL."""

import base64
import json
import subprocess
from pathlib import Path

import click

RUST_PATHSPECS = ("*.rs", "Cargo.toml")
INSTRUCTION = "Repair or implement the Rust code using the commit diff and context."


def run_git(args: list[str], repo: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed:\n{result.stderr}")
    return result.stdout


def is_git_repo(repo: Path) -> bool:
    try:
        run_git(["rev-parse", "--is-inside-work-tree"], repo)
    except RuntimeError:
        return False
    return True


def list_commits(repo: Path, max_commits: int | None, reverse: bool) -> list[str]:
    args = ["rev-list"]
    if reverse:
        args.append("--reverse")
    if max_commits:
        args.extend(["--max-count", str(max_commits)])
    args.append("HEAD")
    return run_git(args, repo).split()


def show_commit_meta(repo: Path, sha: str) -> dict:
    fmt = "%H%x1f%P%x1f%an%x1f%ae%x1f%cI%x1f%s"
    out = run_git(["show", "-s", f"--format={fmt}", sha], repo)
    fields = out.strip().split("\x1f")
    fields += [""] * (6 - len(fields))
    sha_out, parents, author, email, date, message = fields[:6]
    return {
        "commit_sha": sha_out or sha,
        "parent_shas": parents.split(),
        "author": author,
        "author_email": email,
        "commit_date": date,
        "commit_message": message,
    }


def diff_for_commit(repo: Path, sha: str, rust_only: bool) -> str:
    args = ["diff", "--unified=3", f"{sha}^", sha]
    if rust_only:
        args.extend(["--", *RUST_PATHSPECS])
    try:
        return run_git(args, repo)
    except RuntimeError:
        # Root commits have no parent to diff against.
        return ""


def list_changed_files(repo: Path, sha: str, rust_only: bool) -> list[str]:
    out = run_git(["diff-tree", "--no-commit-id", "--name-only", "-r", sha], repo)
    files = out.split()
    if rust_only:
        files = [f for f in files if f.endswith(".rs") or f == "Cargo.toml"]
    return files


def encode_text(text: str, base64_mode: bool) -> str:
    if not base64_mode:
        return text
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def build_record(
    repo: Path, meta: dict, files: list[str], patch: str, rust_only: bool, base64_mode: bool
) -> dict:
    commit_message = meta["commit_message"].strip()
    input_text = (
        f"Commit message: {commit_message}\n"
        f"Commit SHA: {meta['commit_sha']}\n"
        f"Author: {meta['author']} <{meta['author_email']}>\n"
        f"Date: {meta['commit_date']}\n"
        f"Changed files: {', '.join(files)}\n\n"
        f"Diff:\n{patch}"
    )
    return {
        "id": meta["commit_sha"],
        "repo": str(repo),
        "commit_sha": meta["commit_sha"],
        "parent_shas": meta["parent_shas"],
        "commit_message": commit_message,
        "instruction": INSTRUCTION,
        "input": encode_text(input_text, base64_mode),
        "output": "",
        "file_path": ", ".join(files),
        "author": meta["author"],
        "author_email": meta["author_email"],
        "commit_date": meta["commit_date"],
        "language": "rust" if rust_only else "mixed",
        "diff_b64": encode_text(patch, base64_mode),
    }


def emit_records(
    repo: Path,
    out_path: Path,
    max_commits: int | None,
    reverse: bool,
    rust_only: bool,
    base64_mode: bool,
) -> int:
    commits = list_commits(repo, max_commits=max_commits, reverse=reverse)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with out_path.open("w", encoding="utf-8") as f:
        for sha in commits:
            meta = show_commit_meta(repo, sha)
            files = list_changed_files(repo, sha, rust_only=rust_only)
            if rust_only and not files:
                continue

            patch = diff_for_commit(repo, sha, rust_only=rust_only)
            if not patch.strip():
                continue

            record = build_record(repo, meta, files, patch, rust_only, base64_mode)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    return count


@click.command()
@click.option(
    "--repo",
    "repo_path",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Path to local git repo",
)
@click.option(
    "--out",
    "out_path",
    default=Path("data/raw_commits.jsonl"),
    type=click.Path(dir_okay=False, path_type=Path),
    show_default=True,
)
@click.option("--max-commits", default=500, show_default=True)
@click.option("--reverse", is_flag=True, help="Oldest to newest")
@click.option("--rust-only", is_flag=True, help="Only include .rs and Cargo.toml changes")
@click.option("--base64", "base64_mode", is_flag=True, help="Base64 encode diff text fields")
def main(
    repo_path: Path,
    out_path: Path,
    max_commits: int,
    reverse: bool,
    rust_only: bool,
    base64_mode: bool,
) -> None:
    """Export commit records from REPO to a JSONL training file."""
    repo_path = repo_path.resolve()
    if not is_git_repo(repo_path):
        raise click.ClickException(f"not a git repository: {repo_path}")

    out_path = out_path.resolve()
    n = emit_records(
        repo=repo_path,
        out_path=out_path,
        max_commits=max_commits,
        reverse=reverse,
        rust_only=rust_only,
        base64_mode=base64_mode,
    )
    click.echo(f"wrote {n} commit records to {out_path}")


if __name__ == "__main__":
    main()
