"""Run a Generator model on a specific question of a given task.

Example usage:

python run_generator_specific_question.py \
    --task gsm8k \
    --question-idx 8 \
    --generator meta-llama/Llama-3.2-3B-Instruct \
    --num-samples 3 \
    --batch-size 2 \
    --results-dir results \
    --models-dir ~/huggingface-models/ \
    --chat-template
"""
import json
import logging
import os
from argparse import ArgumentParser
from pathlib import Path

from lm_eval.tasks import get_task_dict, TaskManager

from llm_tts.experiment_config import ExperimentConfig
from llm_tts.experiment_config import setup_experiment_arg_parser as setup_base_arg_parser
from llm_tts.generator import Generator
from llm_tts.utils import sanitize_name

os.environ["HF_ALLOW_CODE_EVAL"] = "1"


def setup_arg_parser() -> ArgumentParser:
    """Create a command line argument parser for running a generator on a specific question.

    Returns
    -------
    ArgumentParser
        The configured argument parser.
    """
    parser = setup_base_arg_parser()

    # Add arguments specific to this script
    parser.add_argument(
        "--question-idx",
        type=int,
        required=True,
        help="Question ID to run the generator on",
    )

    parser.add_argument(
        "--num-samples",
        type=int,
        required=True,
        help="Number of samples to generate",
    )

    # Make verifier parameters optional
    for action in parser._actions:
        if action.dest in ['verifier', 'threshold', 'verifier_strategy']:
            action.required = False
            action.default = None

    return parser


def main():
    """Run a Generator model on a specific question of a given task."""
    args = setup_arg_parser().parse_args()

    # Set logging level for root logger
    logging.getLogger().setLevel(logging.INFO)

    # Build config and instantiate generator via config
    cfg = ExperimentConfig.from_args(args)
    generator = Generator.from_cfg(cfg)

    # Load task
    BASE_DIR = Path(__file__).resolve().parent
    TASKS_PATH = str(BASE_DIR / ".." / "llm_tts/tasks")
    tm = TaskManager(include_path=TASKS_PATH)
    task_dict = get_task_dict(args.task, task_manager=tm)
    task = next(iter(task_dict.values()))

    # Get specific question
    if not cfg.task_name == "gpqa_main_cot_n_shot":
        test_docs = list(task.test_docs())
    else:
        test_docs = list(task.task_docs)
    if args.question_idx >= len(test_docs):
        raise ValueError(
            f"Question index {args.question_idx} out of range (0-{len(test_docs) - 1})")
    test_doc = test_docs[args.question_idx]

    # Generate responses (use vLLM n>1 to sample multiple completions per prompt)
    generator_responses = generator.generate_responses(
        input_docs=[test_doc],
        task=task,
        show_pbar=True,
        n=args.num_samples,
    )
    # Save results
    if task.task_name == "math500":
        results = {
            "test_doc": test_doc,
            "question_text": test_doc["problem"],
            "responses": generator_responses,
            "question_idx": args.question_idx,
            "num_samples": args.num_samples,
            "task_name": args.task,
            "generator": {
                "name": args.generator,
                "num_fewshot": args.num_fewshot,
                "chat_template": args.chat_template,
                "enable_thinking": args.enable_thinking,
                "temperature": args.temperature,
                "seed": args.seed
            },
        }
    elif task.task_name == "gpqa_main_cot_n_shot":

        letters = ['A', 'B', 'C', 'D']
        choices = test_doc["choices"]
        q_text = f"Question: {test_doc['Question']}"
        for letter, choice in zip(letters, choices):
            q_text += "\n" + f"({letter}) " + choice

        results = {
            "test_doc": test_doc,
            "question_text": q_text,
            "responses": generator_responses,
            "question_idx": args.question_idx,
            "num_samples": args.num_samples,
            "task_name": args.task,
            "generator": {
                "name": args.generator,
                "num_fewshot": args.num_fewshot,
                "chat_template": args.chat_template,
                "enable_thinking": args.enable_thinking,
                "temperature": args.temperature,
                "seed": args.seed
            },
        }
    elif task.task_name == "gsm8k":
        results = {
            "test_doc": test_doc,
            "question_text": test_doc["question"],
            "responses": generator_responses,
            "question_idx": args.question_idx,
            "num_samples": args.num_samples,
            "task_name": args.task,
            "generator": {
                "name": args.generator,
                "num_fewshot": args.num_fewshot,
                "chat_template": args.chat_template,
                "enable_thinking": args.enable_thinking,
                "temperature": args.temperature,
                "seed": args.seed
            },
        }
    elif task.task_name == "humaneval":
        results = {
            "test_doc": test_doc,
            "question_text": test_doc["prompt"],
            "responses": generator_responses,
            "question_idx": args.question_idx,
            "num_samples": args.num_samples,
            "task_name": args.task,
            "generator": {
                "name": args.generator,
                "num_fewshot": args.num_fewshot,
                "chat_template": args.chat_template,
                "enable_thinking": args.enable_thinking,
                "temperature": args.temperature,
                "seed": args.seed
            },
        }

    # Create results directory if it doesn't exist
    args.results_dir.mkdir(parents=True, exist_ok=True)

    # Save results to disk
    model_name_sanitized = sanitize_name(args.generator, omit_org=True)
    results_path = args.results_dir / (
        f"{args.task}_{model_name_sanitized}_"
        f"{args.num_samples}-generations-for-question-idx-{args.question_idx}_"
        f"seed-{args.seed}.json"
    )

    with open(results_path, "w") as f:
        json.dump(results, f, indent=4)

    print(
        f"Generated and saved {len(generator_responses)} responses to {results_path}")


if __name__ == "__main__":
    main()
