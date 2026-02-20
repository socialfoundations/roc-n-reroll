# Data Formats

This repo uses JSON files as the interchange format between generator, verifier, and post-processing.

## Generator output JSON
Produced by `src/scripts/run_generator_specific_question.py`.

Required fields:
- `task_name`: task identifier (e.g., `gsm8k`, `math500`, `gpqa_main_cot_n_shot`).
- `question_text`: question string used for verification.
- `responses`: list of generated completions (strings).
- `test_doc`: raw task document (from lm-eval).

Common metadata fields:
- `question_idx`
- `num_samples`
- `generator`: object with `name`, `num_fewshot`, `chat_template`, `enable_thinking`, `temperature`, `seed`

## Verifier output JSON
Produced by `src/scripts/run_verifier_on_saved_generations.py`.

It preserves all generator fields and adds:
- `verifier_scores`: list of floats in [0,1]
- `verifier_labels`: list of ground-truth labels (float/bool)
- `verifier_history`: list of dictionaries for raw generations and parsed scores
- `verifier`: object with `name`, `strategy`, `n_verifier_votes`, `enable_thinking`, `temperature`, `seed`

The script also writes a CSV with `score`, `label`, and optional per-vote columns.

## TTS summary JSON
Produced by `src/scripts/run_tts_on_single_question_saved_results.py`.

Common fields:
- `source_path`: input verified JSON path
- `task_name`, `question_text`, `generator`, `verifier`
- `method`: `best_of_n` or `rejection_sampling`
- `selected_response`, `selected_score`
- `selected_index`: index in the shuffled sequence
- `selected_index_original`: index in the original sequence
- `selected_label`: ground-truth label if present in the verified JSON
- `num_generations`: compute proxy
- `shuffle_seed`: seed used to shuffle (null if not used)
- `responses_count`: total responses available in the verified file

Method-specific fields:
- Best-of-n: `best_of_n`, `model_stats`
- Rejection sampling: `verifier_threshold`, `model_stats`

## TTS evaluation JSON (cached stats)
Produced by `src/scripts/plot_tts_using_saved_results.py` and cached next to the
verified JSON files:
- `*.best-of-n-results.json`
- `*.rejection-sampling-results.json`
- `*.rejection-sampling-results.randomized-thresholds.json`

Each file maps a threshold or `n` value to a dictionary containing `tts_*` metrics
and (for rejection sampling) `verifier_*` metrics.
