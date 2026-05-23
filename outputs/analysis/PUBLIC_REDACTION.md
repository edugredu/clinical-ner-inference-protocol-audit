# Public Redaction Notes

This directory is a sanitized public copy of the analysis artifacts used by the manuscript.

Applied redactions:

- Raw per-document prediction files are not included in Git.
- Raw generated text fields were removed from diagnostic JSONL artifacts.
- Representative TP/FP/FN entity surface strings were replaced with redaction markers.
- Source document identifiers were replaced with stable public IDs such as `public_doc_0001`.
- Local absolute filesystem paths were replaced with repo-relative paths or adapter collection placeholders.
- Model weights, checkpoints, optimizer state, and training state files are not included.

Numeric aggregate metrics, condition labels, dataset/model/seed labels, and run identifiers are preserved for reproducibility.
