"""Run a Verifier model on saved generations.

Example usage:

python run_verifier_on_saved_generations.py \
    --generations-path generation-results.json \
    --verifier meta-llama/Llama-3.1-8B-Instruct \
    --results-dir /fast/groups/sf/rejection-sampling-experiments/ \
    --models-dir /fast/groups/sf/huggingface-models/ \
    --seed 42 \
    --chat-template
"""
import json
import logging
import argparse
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from lm_eval.tasks import TaskManager, get_task_dict
from math_verify import parse, verify

from llm_tts.experiment_config import ExperimentConfig
from llm_tts.experiment_config import setup_experiment_arg_parser as setup_base_arg_parser
from llm_tts.utils import sanitize_name, convert_numpy_types
from llm_tts.verifier import Verifier
from llm_tts.llm_utils import cleanup_llm_response
from llm_tts.evaluation import verify_gpqa, verify_humaneval


def process_ans(string: str) -> str:
    string = string.strip()
    if string.startswith("$") and string.endswith("$"):
        return string
    elif string.startswith("$"):
        return string + "$"
    elif string.endswith("$"):
        return "$" + string
    else:
        return "$" + string + "$"


def setup_arg_parser() -> ArgumentParser:
    """Create a command line argument parser for running a verifier on saved generations.

    Returns
    -------
    ArgumentParser
        The configured argument parser.
    """
    parser = setup_base_arg_parser()

    # Add arguments specific to this script
    parser.add_argument(
        "--generations-path",
        type=Path,
        required=True,
        help="Path to the JSON file containing saved generations.",
    )

    # Set irrelevant parameters as optional
    for action in parser._actions:
        if action.dest in ['generator', 'threshold', 'num_samples', 'task', 'num_fewshot']:
            action.required = False
            action.default = None
            action.help = argparse.SUPPRESS

    return parser


def run_verifier_on_saved_generations(exp_cfg: ExperimentConfig):
    # Load generations from the specified file
    if not exp_cfg.generations_path.exists():
        raise FileNotFoundError(
            f"Generations file not found: {exp_cfg.generations_path}")
    with open(exp_cfg.generations_path, "r") as f:
        generations_data = json.load(f)

    # Load generations
    if exp_cfg.n_eval_samples is not None:
        assert len(generations_data.get("responses", [])) >= exp_cfg.n_eval_samples, (
            "Not enough samples in generations file."
        )
        generator_responses: list[str] = generations_data.get("responses", [])[
            :exp_cfg.n_eval_samples]
    else:
        generator_responses: list[str] = generations_data.get("responses", [])

    if len(generator_responses) == 0:
        raise ValueError(
            f"No responses found in generations file: {exp_cfg.generations_path}")

    # Clean up LLM responses (handles Qwen-style think markers and leading prefixes)
    generator_responses = [cleanup_llm_response(r) for r in generator_responses]

    # Load task
    task_name = generations_data.get("task_name")
    if task_name is None:
        raise ValueError(
            f"Could not find 'task_name' key in {exp_cfg.generations_path}")
    BASE_DIR = Path(__file__).resolve().parent
    TASKS_PATH = str(BASE_DIR / ".." / "llm_tts/tasks")
    tm = TaskManager(include_path=TASKS_PATH)
    task_dict = get_task_dict(task_name, task_manager=tm)
    task = next(iter(task_dict.values()))

    # Instantiate Verifier
    verifier = Verifier.from_cfg(exp_cfg)

    # Verify responses
    question_text: str = generations_data.get("question_text")
    test_doc = generations_data.get("test_doc")
    verifier_scores = verifier.verify_responses(
        responses=generator_responses,
        questions=question_text,
        task=task,
        show_pbar=True,
    )

    # Capture verifier history (raw generations, parsed scores, etc.)
    verifier_history = getattr(verifier, "history", [])
    # Evaluate generator responses -- these are the ground-truth labels for the verifier!
    if task.task_name == "gsm8k":
        verifier_labels = [
            task.process_results(test_doc, [r])["exact_match"]
            for r in generator_responses]
    elif task.task_name == "gpqa_main_cot_n_shot":
        verifier_labels = [
            verify_gpqa(r, test_doc)
            for r in generator_responses
        ]
    elif task.task_name == "humaneval":
        verifier_labels = [
            verify_humaneval(r, test_doc)
            for r in generator_responses
        ]
    elif task.task_name == "math500":
        verifier_labels = [
            float(verify(parse(process_ans(test_doc["solution"])), parse(process_ans(r))))
            for r in generator_responses
        ]
        # verifier_labels = generations_data.get("is_correct")
    print(f"Generator accuracy: {np.mean(verifier_labels)}")

    # Save results
    verifier_results_data = generations_data.copy()
    verifier_results_data["verifier_scores"] = verifier_scores
    verifier_results_data["verifier_labels"] = verifier_labels
    verifier_results_data["verifier"] = {
        "name": exp_cfg.verifier_name_or_path,
        "strategy": exp_cfg.verifier_strategy,
        "n_verifier_votes": exp_cfg.n_verifier_votes,
        "enable_thinking": exp_cfg.enable_thinking,
        "temperature": exp_cfg.temperature,
        "seed": exp_cfg.seed,
    }

    # Attach history artifacts
    verifier_results_data["verifier_history"] = verifier_history

    # Create results directory if it doesn't exist
    exp_cfg.results_dir.mkdir(parents=True, exist_ok=True)

    # Construct results filename
    original_generations_filename = exp_cfg.generations_path.stem
    verifier_name_sanitized = sanitize_name(
        exp_cfg.verifier_name_or_path, omit_org=True)
    verifier_name_sanitized = f"{verifier_name_sanitized}_{exp_cfg.verifier_strategy}"
    if "scoring" in verifier_name_sanitized:
        verifier_name_sanitized += f"_{exp_cfg.n_verifier_votes}x"
    if exp_cfg.n_eval_samples is not None:
        verifier_name_sanitized += f"_{exp_cfg.n_eval_samples}"

    # Save JSON results to disk
    results_path = exp_cfg.results_dir / (
        f"{original_generations_filename}_verified-by-{verifier_name_sanitized}_seed-{exp_cfg.seed}.json"
    )

    with open(results_path, "w") as f:
        json.dump(convert_numpy_types(verifier_results_data), f, indent=4)
    print(
        f"Verified {len(generator_responses)} responses. Results saved to {results_path}")

    # Construct a pd.DataFrame for easier analysis
    verifier_predictions_df = pd.DataFrame(dict(
        score=verifier_scores,
        label=verifier_labels,
    ))

    # If the history contains individual vote scores, try to unpack them into columns
    if verifier_history and "parsed_score" in verifier_history[0]:
        # Organize scores per response index and vote
        import collections
        agg = collections.defaultdict(dict)  # resp_idx -> vote->score
        for h in verifier_history:
            idx = h.get("response_index")
            vote = h.get("vote")
            if idx is not None and vote is not None:
                agg[idx][f"score_vote_{vote}"] = h.get("parsed_score")
        for idx, vote_dict in agg.items():
            for col, val in vote_dict.items():
                verifier_predictions_df.loc[idx, col] = val

    # Save predictions to disk
    predictions_path = exp_cfg.results_dir / (
        f"{original_generations_filename}_verified-by-{verifier_name_sanitized}_seed-{exp_cfg.seed}.csv"
    )
    verifier_predictions_df.to_csv(predictions_path, index=False)
    print(f"Saved predictions to {predictions_path}")


def main():
    """Run a Verifier model on saved generations from a single question."""

    # Set logging level for root logger
    logging.getLogger().setLevel(logging.INFO)

    # Parse command line arguments
    parser = setup_arg_parser()
    args = parser.parse_args()

    # Create experiment config
    exp_cfg = ExperimentConfig.from_args(args)

    # Run experiment
    run_verifier_on_saved_generations(exp_cfg)


if __name__ == "__main__":

    # Sanity check that we have a working ld
    import os
    import shutil
    import subprocess
    print("Environment variables:")
    for key, value in os.environ.items():
        print(f"  {key}={value}")
    print("PATH=", os.environ.get("PATH"))
    print("gcc=", shutil.which("gcc"), "ld=", shutil.which("ld"))
    subprocess.check_call(["ld", "--version"], env=os.environ)

    # Run the main function
    main()
