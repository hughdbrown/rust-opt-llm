# GitHub archive option
If you have a GitHub .git clone already, this script works as-is. If you want to ingest a downloaded archive instead, you generally need the extracted repo folder plus .git metadata; plain source zip archives do not contain commit history, so they cannot reproduce diffs by themselves.

# Recommended pipeline
1. Clone or open a local Rust repo with history.
2. Run the exporter to create data/raw_commits.jsonl.
3. Run prepare_dataset.py to convert commit records into instruction triples.
4. Fine-tune with train_lora.py.
5. Evaluate with evaluate_rust.py using compile checks and held-out prompts.

This workflow matters because Rust-specific codegen quality is best judged by whether generated code compiles and passes tests, not just by textual similarity.


# Example usage
``` bash
uv run scripts/fetch_git_commits.py --repo /path/to/rust/repo --out data/raw_commits.jsonl --max-commits 1000 --rust-only
uv run src/prepare_dataset.py --input data/raw_commits.jsonl --outdir data
uv run src/train_lora.py --train data/splits/train.jsonl --valid data/splits/valid.jsonl --merged output/merged
uv run src/evaluate_rust.py --finetuned output/merged --test data/splits/test.jsonl --outdir output/eval
```

# One important note
The script above exports diffs and metadata, but it leaves output empty because commit diffs alone do not tell you the exact target patch in a supervised way. For training, you should pair this exporter with a second pass that reconstructs an input/output example from each commit by extracting the parent file content as input and the post-commit file content as output, or by using the diff hunk as the output target.

A good next step is to extend this script so it emits a supervised example per changed Rust file, with input as the pre-commit source plus surrounding context and output as the post-commit source or patch.
