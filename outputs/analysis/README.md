# Sanitized Frozen Analysis Artifacts

This directory mirrors the paper-referenced `outputs/analysis/` layout using compact aggregate artifacts. The same core CSV/JSON files are also kept in `frozen_results/` for a flatter public-repository layout.

This public copy is sanitized. Raw generated text, entity surface strings, source document identifiers, local absolute paths, and local selected-model paths are redacted where they appeared in analysis artifacts.

Raw per-run predictions and full scorer traces are intentionally not stored here. Restore a licensed external raw run archive under `outputs/runs/` when scripts need document-level predictions or `metadata.infer.json` files.
