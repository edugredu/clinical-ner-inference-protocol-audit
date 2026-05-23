# Risk-Control Manifest: offline_truncate

- registry_csv: `outputs/analysis/main_matrix_registry_20260309T181226Z.csv`
- total_requested_cells: 18
- eligible_cells: 18
- skipped_cells: 0

- control: canonical `R0` prompt/output format with no online stop and parser-facing truncation at `### RATIONALES`

## Eligible cells
- `medprocner/qwen3b/seed0` -> `train_medprocner_opt1_r0_qwen3b_seed0_infer_r0offline_trunc` (batch_size=64, matched_stop_only=0, pre_parse_truncate_delimiter='\n### RATIONALES\n')
- `medprocner/qwen3b/seed1` -> `train_medprocner_opt1_r0_qwen3b_seed1_infer_r0offline_trunc` (batch_size=64, matched_stop_only=0, pre_parse_truncate_delimiter='\n### RATIONALES\n')
- `medprocner/qwen3b/seed2` -> `train_medprocner_opt1_r0_qwen3b_seed2_infer_r0offline_trunc` (batch_size=64, matched_stop_only=0, pre_parse_truncate_delimiter='\n### RATIONALES\n')
- `medprocner/llama3b/seed0` -> `train_medprocner_opt1_r0_llama3b_seed0_infer_r0offline_trunc` (batch_size=64, matched_stop_only=0, pre_parse_truncate_delimiter='\n### RATIONALES\n')
- `medprocner/llama3b/seed1` -> `train_medprocner_opt1_r0_llama3b_seed1_infer_r0offline_trunc` (batch_size=64, matched_stop_only=0, pre_parse_truncate_delimiter='\n### RATIONALES\n')
- `medprocner/llama3b/seed2` -> `train_medprocner_opt1_r0_llama3b_seed2_infer_r0offline_trunc` (batch_size=64, matched_stop_only=0, pre_parse_truncate_delimiter='\n### RATIONALES\n')
- `symptemist/qwen3b/seed0` -> `train_symptemist_opt1_r0_qwen3b_seed0_infer_r0offline_trunc` (batch_size=64, matched_stop_only=0, pre_parse_truncate_delimiter='\n### RATIONALES\n')
- `symptemist/qwen3b/seed1` -> `train_symptemist_opt1_r0_qwen3b_seed1_infer_r0offline_trunc` (batch_size=64, matched_stop_only=0, pre_parse_truncate_delimiter='\n### RATIONALES\n')
- `symptemist/qwen3b/seed2` -> `train_symptemist_opt1_r0_qwen3b_seed2_infer_r0offline_trunc` (batch_size=64, matched_stop_only=0, pre_parse_truncate_delimiter='\n### RATIONALES\n')
- `symptemist/llama3b/seed0` -> `train_symptemist_opt1_r0_llama3b_seed0_infer_r0offline_trunc` (batch_size=64, matched_stop_only=0, pre_parse_truncate_delimiter='\n### RATIONALES\n')
- `symptemist/llama3b/seed1` -> `train_symptemist_opt1_r0_llama3b_seed1_infer_r0offline_trunc` (batch_size=64, matched_stop_only=0, pre_parse_truncate_delimiter='\n### RATIONALES\n')
- `symptemist/llama3b/seed2` -> `train_symptemist_opt1_r0_llama3b_seed2_infer_r0offline_trunc` (batch_size=64, matched_stop_only=0, pre_parse_truncate_delimiter='\n### RATIONALES\n')
- `distemist/qwen3b/seed0` -> `train_distemist_opt1_r0_qwen3b_seed0_infer_r0offline_trunc` (batch_size=64, matched_stop_only=0, pre_parse_truncate_delimiter='\n### RATIONALES\n')
- `distemist/qwen3b/seed1` -> `train_distemist_opt1_r0_qwen3b_seed1_infer_r0offline_trunc` (batch_size=64, matched_stop_only=0, pre_parse_truncate_delimiter='\n### RATIONALES\n')
- `distemist/qwen3b/seed2` -> `train_distemist_opt1_r0_qwen3b_seed2_infer_r0offline_trunc` (batch_size=64, matched_stop_only=0, pre_parse_truncate_delimiter='\n### RATIONALES\n')
- `distemist/llama3b/seed0` -> `train_distemist_opt1_r0_llama3b_seed0_infer_r0offline_trunc` (batch_size=64, matched_stop_only=0, pre_parse_truncate_delimiter='\n### RATIONALES\n')
- `distemist/llama3b/seed1` -> `train_distemist_opt1_r0_llama3b_seed1_infer_r0offline_trunc` (batch_size=64, matched_stop_only=0, pre_parse_truncate_delimiter='\n### RATIONALES\n')
- `distemist/llama3b/seed2` -> `train_distemist_opt1_r0_llama3b_seed2_infer_r0offline_trunc` (batch_size=64, matched_stop_only=0, pre_parse_truncate_delimiter='\n### RATIONALES\n')

