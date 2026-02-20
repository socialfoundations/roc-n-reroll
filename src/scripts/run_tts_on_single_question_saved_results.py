"""Run best-of-n or rejection sampling on saved verifier results.

Example usage:

python src/scripts/run_tts_on_single_question_saved_results.py \
    --verified-path results/gsm8k_llama_3_2_3b_seed-42_verified-by-llama_3_2_3b_scoring_1x_seed-42.json \
    --best-of-n 5 \
    --results-dir results

python src/scripts/run_tts_on_single_question_saved_results.py \
    --verified-path results/gsm8k_llama_3_2_3b_seed-42_verified-by-llama_3_2_3b_scoring_1x_seed-42.json \
    --verifier-threshold 1.0 \
    --shuffle-seed 123 \
    --results-dir results
"""
import json
import logging
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from llm_tts.best_of_n import BestOfNSamplingModel
from llm_tts.rejection_sampling import RejectionSamplingModel
from llm_tts.mock_generator_verifier import MockGeneratorVerifier
from llm_tts.experiment_config import DEFAULT_RESULTS_DIR
from llm_tts.utils import convert_numpy_types


def setup_arg_parser() -> ArgumentParser:
    parser = ArgumentParser(
        description="Run best-of-n or rejection sampling on saved verifier results."
    )
    parser.add_argument(
        "--verified-path",
        type=Path,
        required=True,
        help="Path to the verified JSON produced by run_verifier_on_saved_generations.py",
    )
    parser.add_argument(
        "--best-of-n",
        type=int,
        default=None,
        help="Number of samples to use for best-of-n selection",
    )
    parser.add_argument(
        "--verifier-threshold",
        type=float,
        default=None,
        help="Verifier score threshold for rejection sampling",
    )
    parser.add_argument(
        "--shuffle-seed",
        type=int,
        default=None,
        help="Shuffle responses/scores before sampling",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help=f"Path to save results (default: {DEFAULT_RESULTS_DIR.as_posix()})",
    )
    return parser


def _format_threshold(value: float) -> str:
    return str(value).replace(".", "p")


def _load_verified_data(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Verified file not found: {path}")
    with open(path, "r") as f:
        data = json.load(f)

    required_keys = ["responses", "verifier_scores", "task_name", "question_text", "test_doc"]
    missing = [key for key in required_keys if key not in data]
    if missing:
        raise ValueError(
            f"Verified file is missing required keys: {missing}. "
            "Make sure this file was produced by run_verifier_on_saved_generations.py."
        )

    responses = data.get("responses", [])
    scores = data.get("verifier_scores", [])
    if len(responses) == 0 or len(scores) == 0:
        raise ValueError("Verified file has no responses or scores to sample from.")
    if len(responses) != len(scores):
        raise ValueError(
            f"Responses ({len(responses)}) and verifier_scores ({len(scores)}) must match in length."
        )

    labels = data.get("verifier_labels")
    if labels is not None and len(labels) != len(responses):
        raise ValueError(
            f"verifier_labels ({len(labels)}) must match responses length ({len(responses)})."
        )

    return data


def _prepare_sequence(
    responses: list[str],
    scores: list[float],
    labels: list[float] | None,
    shuffle_seed: int | None,
) -> tuple[list[str], list[float], list[float] | None, np.ndarray]:
    indices = np.arange(len(responses))
    if shuffle_seed is not None:
        rng = np.random.default_rng(shuffle_seed)
        indices = rng.permutation(indices)

    responses = [responses[i] for i in indices]
    scores = [scores[i] for i in indices]
    labels = [labels[i] for i in indices] if labels is not None else None
    return responses, scores, labels, indices


def _build_mock(
    responses: list[str],
    scores: list[float],
    labels: list[float] | None,
    test_doc: dict | list[dict],
    details: dict,
) -> MockGeneratorVerifier:
    if isinstance(test_doc, dict):
        test_docs = [test_doc] * len(responses)
    else:
        test_docs = test_doc
    return MockGeneratorVerifier(
        generations=responses,
        verifier_scores=scores,
        test_docs=test_docs,
        verifier_labels=labels,
        details=details,
    )


def _run_best_of_n(
    *,
    data: dict,
    responses: list[str],
    scores: list[float],
    labels: list[float] | None,
    indices: np.ndarray,
    best_of_n: int,
    shuffle_seed: int | None,
) -> dict:
    if best_of_n <= 0:
        raise ValueError("--best-of-n must be a positive integer.")
    if best_of_n > len(responses):
        raise ValueError(
            f"--best-of-n ({best_of_n}) exceeds number of available responses ({len(responses)})."
        )

    mock = _build_mock(
        responses=responses,
        scores=scores,
        labels=labels,
        test_doc=data["test_doc"],
        details={
            "task_name": data.get("task_name"),
            "generator": data.get("generator"),
            "verifier": data.get("verifier"),
        },
    )
    model = BestOfNSamplingModel(generator=mock, verifier=mock, n=best_of_n)

    input_doc = {"question": data.get("question_text", "")}
    model.generate_responses(
        [input_doc],
        None,
        gen_kwargs={"check_input_docs": False},
        ver_kwargs={"check_responses": False},
        show_pbar=False,
    )

    history = model.final_responses_history
    if len(history) != 1:
        raise RuntimeError("Expected a single final response from best-of-n sampling.")

    selected = history[0]
    best_local_idx = int(np.argmax(np.array(scores[:best_of_n])))
    selected_index_original = int(indices[best_local_idx])

    return {
        "method": "best_of_n",
        "best_of_n": best_of_n,
        "selected_response": selected["response"],
        "selected_score": float(selected["verifier_score"]),
        "selected_index": best_local_idx,
        "selected_index_original": selected_index_original,
        "selected_label": labels[best_local_idx] if labels is not None else None,
        "num_generations": int(selected["num_generations"]),
        "model_stats": model.model_stats,
        "shuffle_seed": shuffle_seed,
        "responses_count": len(responses),
    }


def _run_rejection_sampling(
    *,
    data: dict,
    responses: list[str],
    scores: list[float],
    labels: list[float] | None,
    indices: np.ndarray,
    threshold: float,
    shuffle_seed: int | None,
) -> dict:
    accept_idx = next(
        (i for i, score in enumerate(scores) if score >= threshold),
        None,
    )
    if accept_idx is None:
        raise ValueError(
            "No verifier scores meet the threshold. "
            "Lower the threshold or provide more responses."
        )

    mock = _build_mock(
        responses=responses,
        scores=scores,
        labels=labels,
        test_doc=data["test_doc"],
        details={
            "task_name": data.get("task_name"),
            "generator": data.get("generator"),
            "verifier": data.get("verifier"),
        },
    )
    model = RejectionSamplingModel(
        generator=mock, verifier=mock, verifier_threshold=threshold
    )

    input_doc = {"question": data.get("question_text", "")}
    model.generate_responses(
        [input_doc],
        None,
        gen_kwargs={"check_input_docs": False},
        ver_kwargs={"check_responses": False},
    )

    history = model.final_responses_history
    if len(history) != 1:
        raise RuntimeError("Expected a single final response from rejection sampling.")

    selected = history[0]
    selected_index_original = int(indices[accept_idx])

    return {
        "method": "rejection_sampling",
        "verifier_threshold": threshold,
        "selected_response": selected["response"],
        "selected_score": float(selected["verifier_score"]),
        "selected_index": accept_idx,
        "selected_index_original": selected_index_original,
        "selected_label": labels[accept_idx] if labels is not None else None,
        "num_generations": int(selected["num_generations"]),
        "model_stats": model.model_stats,
        "shuffle_seed": shuffle_seed,
        "responses_count": len(responses),
    }


def main() -> None:
    logging.getLogger().setLevel(logging.INFO)
    args = setup_arg_parser().parse_args()

    if args.best_of_n is None and args.verifier_threshold is None:
        raise ValueError("Provide --best-of-n and/or --verifier-threshold.")

    data = _load_verified_data(args.verified_path)
    responses, scores, labels, indices = _prepare_sequence(
        data["responses"],
        data["verifier_scores"],
        data.get("verifier_labels"),
        args.shuffle_seed,
    )

    args.results_dir.mkdir(parents=True, exist_ok=True)
    stem = args.verified_path.stem

    results = []
    if args.best_of_n is not None:
        results.append(_run_best_of_n(
            data=data,
            responses=responses,
            scores=scores,
            labels=labels,
            indices=indices,
            best_of_n=args.best_of_n,
            shuffle_seed=args.shuffle_seed,
        ))

    if args.verifier_threshold is not None:
        results.append(_run_rejection_sampling(
            data=data,
            responses=responses,
            scores=scores,
            labels=labels,
            indices=indices,
            threshold=args.verifier_threshold,
            shuffle_seed=args.shuffle_seed,
        ))

    for result in results:
        method = result["method"]
        if method == "best_of_n":
            suffix = f".best-of-n-results.n{result['best_of_n']}.json"
        else:
            threshold_str = _format_threshold(result["verifier_threshold"])
            suffix = f".rejection-sampling-results.threshold{threshold_str}.json"

        output_path = args.results_dir / f"{stem}{suffix}"
        payload = {
            "source_path": str(args.verified_path),
            "task_name": data.get("task_name"),
            "question_text": data.get("question_text"),
            "generator": data.get("generator"),
            "verifier": data.get("verifier"),
            **result,
        }
        with open(output_path, "w") as f:
            json.dump(convert_numpy_types(payload), f, indent=4)
        print(f"Saved {method} results to {output_path}")


if __name__ == "__main__":
    main()
