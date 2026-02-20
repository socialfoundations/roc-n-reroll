# End-to-end example commands (single question)

Example end-to-end run for GSM8K `question-idx=58`, `verifier-strategy=scoring`, and `generator=Qwen/Qwen3-1.7B`.
Four verifier models are used: Qwen3 models of size `1.7B`, `4B`, `14B`, and `32B`.

## 1) Create output directories
```bash
mkdir -p results_examples results_examples/imgs
```

## 2) Generate 100 samples (generator = Qwen/Qwen3-1.7B)
```bash
python src/scripts/run_generator_specific_question.py \
  --task gsm8k \
  --question-idx 58 \
  --generator Qwen/Qwen3-1.7B \
  --num-samples 1000 \
  --max-tokens 5000 \
  --seed 42 \
  --results-dir results_examples \
  --models-dir /fast/groups/sf/huggingface-models \
  --chat-template
```

## 3) Verify saved generations (scoring, n=5; 4 verifiers)
```bash
python src/scripts/run_verifier_on_saved_generations.py \
  --generations-path results_examples/gsm8k_qwen3_1_7b_1000-generations-for-question-idx-58_seed-42.json \
  --verifier Qwen/Qwen3-1.7B \
  --verifier-strategy scoring \
  --n-verifier-votes 5 \
  --max-tokens 5000 \
  --seed 42 \
  --results-dir results_examples \
  --models-dir /fast/groups/sf/huggingface-models \
  --chat-template

python src/scripts/run_verifier_on_saved_generations.py \
  --generations-path results_examples/gsm8k_qwen3_1_7b_1000-generations-for-question-idx-58_seed-42.json \
  --verifier Qwen/Qwen3-4B \
  --verifier-strategy scoring \
  --n-verifier-votes 5 \
  --max-tokens 5000 \
  --seed 42 \
  --results-dir results_examples \
  --models-dir /fast/groups/sf/huggingface-models \
  --chat-template

python src/scripts/run_verifier_on_saved_generations.py \
  --generations-path results_examples/gsm8k_qwen3_1_7b_1000-generations-for-question-idx-58_seed-42.json \
  --verifier Qwen/Qwen3-14B \
  --verifier-strategy scoring \
  --n-verifier-votes 5 \
  --max-tokens 5000 \
  --seed 42 \
  --results-dir results_examples \
  --models-dir /fast/groups/sf/huggingface-models \
  --chat-template

python src/scripts/run_verifier_on_saved_generations.py \
  --generations-path results_examples/gsm8k_qwen3_1_7b_1000-generations-for-question-idx-58_seed-42.json \
  --verifier Qwen/Qwen3-32B \
  --verifier-strategy scoring \
  --n-verifier-votes 5 \
  --max-tokens 5000 \
  --seed 42 \
  --results-dir results_examples \
  --models-dir /fast/groups/sf/huggingface-models \
  --chat-template
```

## 4) Best-of-n and rejection sampling (n=30, threshold=1.0)
```bash
python src/scripts/run_tts_on_single_question_saved_results.py \
  --verified-path results_examples/gsm8k_qwen3_1_7b_1000-generations-for-question-idx-58_seed-42_verified-by-qwen3_1_7b_scoring_5x_seed-42.json \
  --best-of-n 30 \
  --verifier-threshold 1.0 \
  --results-dir results_examples

python src/scripts/run_tts_on_single_question_saved_results.py \
  --verified-path results_examples/gsm8k_qwen3_1_7b_1000-generations-for-question-idx-58_seed-42_verified-by-qwen3_4b_scoring_5x_seed-42.json \
  --best-of-n 30 \
  --verifier-threshold 1.0 \
  --results-dir results_examples

python src/scripts/run_tts_on_single_question_saved_results.py \
  --verified-path results_examples/gsm8k_qwen3_1_7b_1000-generations-for-question-idx-58_seed-42_verified-by-qwen3_14b_scoring_5x_seed-42.json \
  --best-of-n 30 \
  --verifier-threshold 1.0 \
  --results-dir results_examples

python src/scripts/run_tts_on_single_question_saved_results.py \
  --verified-path results_examples/gsm8k_qwen3_1_7b_1000-generations-for-question-idx-58_seed-42_verified-by-qwen3_32b_scoring_5x_seed-42.json \
  --best-of-n 30 \
  --verifier-threshold 1.0 \
  --results-dir results_examples
```

## 5) Plot all results
```bash
python src/scripts/plot_tts_using_saved_results.py \
  --results-dir results_examples \
  --task gsm8k \
  --question-idx 58 \
  --generator Qwen/Qwen3-1.7B \
  --output-dir results_examples/imgs \
  --use-labels
```
