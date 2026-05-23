# Balanced Qualitative Examples (Sanitized)

This public copy preserves the case categories and numeric document-level outcomes but redacts document identifiers and entity surface strings to avoid redistributing dataset-derived text.

| Case | Dataset | Model | Seed | Split | Public document | Condition | Pred | TP | FP | FN | Failure type |
|---|---|---|---:|---|---|---|---:|---:|---:|---:|---|
| high_gain_llama | distemist | llama3b | 0 | dev | `public_doc_0066` | right-padded batch-size-64 | 0 | 0 | 0 | 5 | empty-output coverage failure |
| high_gain_llama | distemist | llama3b | 0 | dev | `public_doc_0066` | batch-one/no-padding | 5 | 5 | 0 | 0 | no document-level exact-span error |
| high_gain_llama | distemist | llama3b | 0 | dev | `public_doc_0066` | left-padded batch-size-64 | 5 | 5 | 0 | 0 | no document-level exact-span error |
| near_zero_qwen | symptemist | qwen3b | 2 | dev | `public_doc_0067` | right-padded batch-size-64 | 40 | 22 | 18 | 9 | missing mention; boundary mismatch; non-gold extra |
| near_zero_qwen | symptemist | qwen3b | 2 | dev | `public_doc_0067` | batch-one/no-padding | 40 | 22 | 18 | 9 | missing mention; boundary mismatch; non-gold extra |
| near_zero_qwen | symptemist | qwen3b | 2 | dev | `public_doc_0067` | left-padded batch-size-64 | 40 | 22 | 18 | 9 | missing mention; boundary mismatch; non-gold extra |
| residual_failure | distemist | qwen3b | 2 | dev | `public_doc_0068` | right-padded batch-size-64 | 3 | 1 | 2 | 6 | missing mention; boundary mismatch |
| residual_failure | distemist | qwen3b | 2 | dev | `public_doc_0068` | batch-one/no-padding | 3 | 1 | 2 | 6 | missing mention; boundary mismatch |
| residual_failure | distemist | qwen3b | 2 | dev | `public_doc_0068` | left-padded batch-size-64 | 3 | 1 | 2 | 6 | missing mention; boundary mismatch |
