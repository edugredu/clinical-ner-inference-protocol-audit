# Public Upload Audit

Status after sanitization:

- No model weights, checkpoints, optimizer state, or trainer state files are present.
- No raw `outputs/runs` prediction JSONL files are tracked.
- `outputs/analysis/` contains a sanitized compatibility copy of paper-referenced aggregate artifacts.
- Raw generated diagnostic text and qualitative entity strings were redacted.
- Source document identifiers were replaced with stable public IDs.
- Local absolute filesystem paths were replaced with repo-relative paths or adapter-collection placeholders.
- The repository includes `pyproject.toml`, so `pip install -e .` works from the repo root.

Files intentionally external to Git:

- source datasets under `data/`;
- raw per-run predictions and full scorer traces under `outputs/runs/`;
- LoRA adapter weights and base model weights.

Before publication, the manuscript availability statement should match this layout: GitHub contains code plus sanitized aggregate artifacts; model adapters are hosted separately; raw predictions are not redistributed in Git.
