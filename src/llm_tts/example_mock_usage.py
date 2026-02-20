"""Example usage of MockGeneratorVerifier with RejectionSamplingModel.

This script demonstrates how to set up and use mock objects to experiment with
rejection sampling logic without running actual LLM inference.

There are two examples:
1. ``example_from_json`` – the recommended way: load a tracked results JSON via
   ``MockGeneratorVerifier.from_json`` and run rejection sampling on it.
2. ``example_manual_setup`` – manual construction showing how to wire up the
   mock with explicit lists of generations, scores, and test docs.
"""
from pathlib import Path

from .mock_generator_verifier import MockGeneratorVerifier
from .rejection_sampling import RejectionSamplingModel


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _DummyTask:
    """Minimal stand-in for ``lm_eval.api.task.Task``."""
    pass


def _print_results(
    rejection_model: RejectionSamplingModel,
    input_docs: list[dict],
    final_responses: list[str],
):
    """Pretty-print the results of a rejection sampling run."""
    print(f"\n{'='*60}")
    print("Results")
    print(f"{'='*60}")
    print(f"Final responses ({len(final_responses)}):")
    for i, response in enumerate(final_responses):
        # Truncate long responses for readability
        snippet = response[:120].replace("\n", " ")
        print(f"  {i + 1}. {snippet}...")

    print(f"\n--- Rejection Sampling Statistics ---")
    stats = rejection_model.model_stats
    for key, value in stats.items():
        print(f"  {key}: {value}")

    print(f"\n--- Generation History ---")
    print(f"Total generations attempted: {len(rejection_model._history)}")
    for i, entry in enumerate(rejection_model._history):
        print(
            f"  Generation {i + 1}: "
            f"Score: {entry['verifier_score']:.2f}, "
            f"Attempt: {entry['num_generations']}, "
            f"Accepted: {entry['is_finished']}"
        )

    print(
        f"\nSuccessful final responses: "
        f"{len(rejection_model.final_responses_history)}"
    )


# ---------------------------------------------------------------------------
# Example 1 – from_json (recommended)
# ---------------------------------------------------------------------------

def example_from_json():
    """Load a tracked results JSON and run rejection sampling.

    This is the recommended way to use ``MockGeneratorVerifier``.  The
    ``from_json`` class method handles expanding a single ``test_doc`` to
    match the number of generations, shuffling with a seed, etc.
    """
    print("\n" + "=" * 60)
    print("Example 1: from_json (recommended)")
    print("=" * 60 + "\n")

    # Path to tracked example results (qwen3_1_7b generator, verified by
    # qwen3_14b, GSM8K question index 7).
    json_file_path = (
        Path(__file__).parent.parent.parent
        / "results"
        / "gsm8k_qwen3_1_7b_10000-generations-for-question-idx-7_seed-42_verified-by-qwen3_14b_seed-42.json"  # noqa: E501
    )

    if not json_file_path.exists():
        print(f"JSON file not found: {json_file_path}")
        print("Please update the path to point to your actual JSON file.")
        return

    # Build mock from JSON (shuffles with seed=42 by default)
    mock = MockGeneratorVerifier.from_json(json_file_path, seed=42)

    # The JSON contains generations for a single question, so we use a single
    # input doc.  MockGeneratorVerifier.from_json already expanded the
    # single test_doc to len(generations) entries, so the doc-checking logic
    # inside generate_responses will be satisfied.
    input_docs = [{"question": mock.test_docs[0]["question"]}]

    print(f"Question : {input_docs[0]['question']}")
    print(f"Generator: {mock.generator_name}")
    print(f"Verifier : {mock.verifier_name}")
    print(f"Available generations: {len(mock.generations)}")
    print()

    # Create rejection sampling model
    threshold = 1.0  # Only accept responses scored >= 1.0
    rejection_model = RejectionSamplingModel(
        generator=mock,
        verifier=mock,
        verifier_threshold=threshold,
    )

    # Run
    final_responses = rejection_model.generate_responses(
        input_docs, _DummyTask()
    )
    _print_results(rejection_model, input_docs, final_responses)


# ---------------------------------------------------------------------------
# Example 2 – manual setup
# ---------------------------------------------------------------------------

def example_manual_setup():
    """Manually construct a MockGeneratorVerifier with explicit data.

    This shows the lower-level API where you supply your own lists of
    generations, scores, and test docs.
    """
    print("\n\n" + "=" * 60)
    print("Example 2: Manual setup")
    print("=" * 60 + "\n")

    question = "What is 2 + 2?"
    test_doc = {"question": question, "answer": "4"}

    # Precomputed data — one entry per generation.
    # The mock will serve these in order: gen 0, gen 1, gen 2, …
    precomputed_generations = [
        "The answer is 5.",   # wrong  – score 0.1
        "The answer is 3.",   # wrong  – score 0.2
        "The answer is 4.",   # correct – score 0.95
        "The answer is 4!",   # correct – score 0.99
    ]
    precomputed_scores = [0.1, 0.2, 0.95, 0.99]

    # test_docs must have the same length as generations (one per generation)
    test_docs = [test_doc] * len(precomputed_generations)

    mock = MockGeneratorVerifier(
        precomputed_generations,
        precomputed_scores,
        test_docs=test_docs,
    )

    # Single input doc (same question)
    input_docs = [{"question": question}]

    threshold = 0.9
    rejection_model = RejectionSamplingModel(
        generator=mock,
        verifier=mock,
        verifier_threshold=threshold,
    )

    print(f"Question : {question}")
    print(f"Threshold: {threshold}")
    print(f"Available generations: {len(precomputed_generations)}")
    print()

    final_responses = rejection_model.generate_responses(
        input_docs, _DummyTask()
    )
    _print_results(rejection_model, input_docs, final_responses)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    example_from_json()
    example_manual_setup()
