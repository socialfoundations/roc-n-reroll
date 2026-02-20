# CLI Workflows

This repo supports three workflows.
- Main scripts: generate answers and verify saved generations.
- Helper script: compute single-question TTS (best-of-n / rejection sampling) from saved generate+verify outputs.
- Helper plotting script: produce full-eval plots from saved verified results.

Note: tracked files under `results/` are realistic examples for question idx 7 only; generate other outputs with the scripts below.

## 1) Generate answers for a specific question
Main script: `src/scripts/run_generator_specific_question.py`

Required flags:
- `--task` (one of `gsm8k`, `math500`, `gpqa_main_cot_n_shot`)
- `--question-idx`
- `--generator`
- `--num-samples`

Common generator flags (shared via `ExperimentConfig`):
- `--models-dir` (optional; used to resolve local model paths)
- `--results-dir` (default: `results/`)
- `--num-fewshot` (default: 5)
- `--temperature` (default: 1.0)
- `--seed` (default: 42)
- `--chat-template` (flag)
- `--enable-thinking` (flag)
- `--max-model-len` (optional)
- `--max-tokens` (default: 5000)

Example:
```bash
python src/scripts/run_generator_specific_question.py \
  --task gsm8k \
  --question-idx 8 \
  --generator meta-llama/Llama-3.2-3B-Instruct \
  --num-samples 3 \
  --results-dir results \
  --models-dir ~/hf_models \
  --chat-template
```

Output: a JSON file under `results/` with `responses` and question metadata.

## 2) Verify saved generations
Main script: `src/scripts/run_verifier_on_saved_generations.py`

Required flags:
- `--generations-path` (JSON produced by the generator script)
- `--verifier`

Common verifier flags (shared via `ExperimentConfig`):
- `--verifier-strategy` (default: `scoring`)
- `--n-verifier-votes` (default: 1)
- `--temperature`
- `--seed`
- `--chat-template`
- `--n-eval-samples` (optional subsample of `responses`)
- `--results-dir`
- `--models-dir`

Example:
```bash
python src/scripts/run_verifier_on_saved_generations.py \
  --generations-path results/gsm8k_llama-3.2-3b_q8.json \
  --verifier meta-llama/Llama-3.2-3B-Instruct \
  --results-dir results \
  --models-dir ~/hf_models \
  --chat-template
```

Output: a verified JSON and a CSV of scores/labels under `results/`.

## 3) Best-of-n and rejection sampling on saved results (single question)
Helper script: `src/scripts/run_tts_on_single_question_saved_results.py`

Required flags:
- `--verified-path` (JSON produced by `run_verifier_on_saved_generations.py`)

Choose at least one:
- `--best-of-n` (integer)
- `--verifier-threshold` (float)

Optional:
- `--shuffle-seed` (shuffle responses/scores before sampling)
- `--results-dir`

Example (best-of-n):
```bash
python src/scripts/run_tts_on_single_question_saved_results.py \
  --verified-path results/gsm8k_llama-3.2-3b_seed-42_verified-by-llama-3.2-3b_scoring_1x_seed-42.json \
  --best-of-n 5 \
  --results-dir results
```

Example (rejection sampling):
```bash
python src/scripts/run_tts_on_single_question_saved_results.py \
  --verified-path results/gsm8k_llama-3.2-3b_seed-42_verified-by-llama-3.2-3b_scoring_1x_seed-42.json \
  --verifier-threshold 0.95 \
  --shuffle-seed 123 \
  --results-dir results
```

## 4) TTS full evaluation plots from saved results
Helper plotting script: `src/scripts/plot_tts_using_saved_results.py`

Required flags:
- `--results-dir` (directory containing verified JSONs)

Common filters:
- `--task`
- `--question-idx`
- `--generator`

Plot output:
- `--output-dir` (default: `imgs/`)

Example (tracked results):
```bash
python src/scripts/plot_tts_using_saved_results.py \
  --results-dir results \
  --task gsm8k \
  --question-idx 7 \
  --generator qwen3_4b \
  --output-dir imgs \
  --use-labels
```

Plotting requires `matplotlib` and `seaborn` (see `requirements/dev.txt`).

Notes:
- Best-of-n values larger than the number of saved generations are filtered out per file.
