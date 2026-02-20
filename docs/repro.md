# Reproducibility Notes

## Supported datasets
- GSM8K: lm-eval task name `gsm8k`.
- MATH500: custom task config at `src/llm_tts/tasks/math500.yaml`.
- GPQA: lm-eval task name `gpqa_main_cot_n_shot`.

## Task loading
Scripts load tasks through lm-eval `TaskManager`, with `src/llm_tts/tasks/` added
to the include path. Custom configs are only required for MATH500.

## Model runtime
The generator and verifier use vLLM for inference (see `src/llm_tts/llm_utils.py`).
The `--models-dir` flag resolves local model folders, otherwise a Hugging Face ID
is used directly.

## Randomness
Seed controls sampling in both generator and verifier. For multi-vote verification,
the verifier increments the seed per vote.

## Outputs
All script outputs land under `results/` by default. This directory is ignored by git.
Tracked files under `results/` are examples for question idx 7 only; generate other
outputs using the CLI scripts.

## Example results
Tracked results under `results/` are realistic examples for question idx 7 only
(GSM8K, generators `qwen3_1_7b` and `qwen3_4b`). They allow running the TTS
evaluation CLI without regenerating model outputs:

```bash
python src/scripts/plot_tts_using_saved_results.py \
  --results-dir results \
  --task gsm8k \
  --question-idx 7 \
  --generator qwen3_4b \
  --output-dir imgs \
  --use-labels
```

Plotting requires the dev requirements (`matplotlib`, `seaborn`).

## Humaneval (not in scope)
`src/llm_tts/evaluation.py` supports Humaneval scoring via an `evalplus` container.
This is not required for GSM8K/MATH500/GPQA and can be ignored for camera-ready runs.
