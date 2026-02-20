"""Utilities for test-time scaling experiments.
"""
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy

import numpy as np
from lm_eval.tasks import Task
from scipy.stats import bootstrap
from sklearn import metrics
from tqdm.auto import tqdm

from .mock_generator_verifier import MockGeneratorVerifier
from .tts_api import TestTimeScalingModel


def compute_rejection_sampling_accuracy_compute(
    *,
    tts_model_class: type[TestTimeScalingModel],
    generator_verifier: MockGeneratorVerifier,
    task: Task,
    test_doc: dict,
    seed: int,
    threshold: float = None,
    best_of_n: int = None,
) -> tuple[float, float]:
    """Compute the TTS accuracy and compute for a given (model, verifier, threshold).
    """
    # Shuffle mock generator/verifier data
    generator_verifier = deepcopy(generator_verifier).shuffle(seed)

    assert threshold is not None or best_of_n is not None, "Either threshold or best_of_n must be provided"
    tts_kwargs = dict(
        verifier_threshold=threshold) if threshold is not None else dict(n=best_of_n)

    # Construct rejection sampling model
    tts_model = tts_model_class(
        generator=generator_verifier,
        verifier=generator_verifier,
        **tts_kwargs,
    )

    # Generate responses
    response, *_ = tts_model.generate_responses([test_doc], task)

    # Check response is correct
    is_correct = task.process_results(test_doc, [response])["exact_match"]

    # Get compute usage (number of generation/verification steps)
    history = tts_model.final_responses_history
    assert len(history) == 1
    num_steps = history[0]["num_generations"]

    return (int(is_correct), int(num_steps))


def sample_accuracy_compute(
    *,
    tts_model_class: type[TestTimeScalingModel],
    generator_verifier: MockGeneratorVerifier,
    task: Task,
    test_doc: dict,
    num_samples: int,
    rng: int,
    threshold: float = None,
    best_of_n: int = None,
    show_pbar: bool = True,
) -> np.ndarray:

    # Randomly sample seeds
    seeds = np.random.default_rng(rng).integers(0, 1_000_000, size=num_samples)

    # For each seed, compute the accuracy and compute
    accuracy_compute_results = []
    for seed in tqdm(seeds, desc="Sampling (accuracy, compute) points", disable=not show_pbar):
        accuracy_compute = compute_rejection_sampling_accuracy_compute(
            tts_model_class=tts_model_class,
            generator_verifier=generator_verifier,
            task=task,
            test_doc=test_doc,
            threshold=threshold,
            best_of_n=best_of_n,
            seed=seed,
        )
        accuracy_compute_results.append(accuracy_compute)

    accuracy_compute_results = np.array(
        accuracy_compute_results, dtype=np.float32)
    return accuracy_compute_results


def _parse_bootstrap_interval(bootstrap_result) -> tuple[float, float]:
    """Parse the confidence interval from a bootstrap result object.
    """
    interval = bootstrap_result.confidence_interval
    return (
        float(interval[0]),
        float(interval[1]),
    )


def compute_accuracy_compute_intervals(
    accuracy_compute_results: np.ndarray,
    confidence_level: float = 0.95,
    n_resamples: int = 999,
    rng: int = 42,
) -> dict[str, float | tuple[float, float]]:
    """Compute the accuracy and compute interval for a given accuracy_compute_results.
    """
    accuracy_interval = bootstrap(
        (accuracy_compute_results[:, 0],),
        statistic=np.mean,
        confidence_level=confidence_level,
        n_resamples=n_resamples,
        rng=rng,
    )
    compute_interval = bootstrap(
        (accuracy_compute_results[:, 1],),
        statistic=np.mean,
        confidence_level=confidence_level,
        n_resamples=n_resamples,
        rng=rng,
    )

    return {
        "accuracy_interval": _parse_bootstrap_interval(accuracy_interval),
        "compute_interval": _parse_bootstrap_interval(compute_interval),
        "accuracy_mean": float(accuracy_compute_results[:, 0].mean()),
        "compute_mean": float(accuracy_compute_results[:, 1].mean()),
    }


def sample_and_compute_accuracy_compute_statistics(
    *,
    tts_model_class: type[TestTimeScalingModel],
    generator_verifier: MockGeneratorVerifier,
    task: Task,
    test_doc: dict,
    n_samples: int,
    threshold: float = None,
    best_of_n: int = None,
    confidence_level: float = 0.95,
    n_bootstrap_resamples: int = 999,
    seed: int = 42,
    show_pbar: bool = True,
) -> dict[str, float | tuple[float, float]]:
    """Sample (accuracy, compute) points and compute relevant statistics.
    """
    assert threshold is not None or best_of_n is not None, "Either threshold or best_of_n must be provided"

    # Sample (accuracy, compute) points
    accuracy_compute_results = sample_accuracy_compute(
        tts_model_class=tts_model_class,
        generator_verifier=generator_verifier,
        task=task,
        test_doc=test_doc,
        threshold=threshold,
        best_of_n=best_of_n,
        num_samples=n_samples,
        rng=seed,
        show_pbar=show_pbar,
    )

    # Compute results statistics
    tts_results_stats = compute_accuracy_compute_intervals(
        accuracy_compute_results,
        confidence_level=confidence_level,
        n_resamples=n_bootstrap_resamples,
        rng=seed,
    )

    # Return early if threshold is None - TODO: check which stuff to pass for best of n
    if threshold is None:
        return {f"tts_{k}": v for k, v in tts_results_stats.items()}

    # Add verifier performance and details at this threshold
    verifier_preds_binary = np.array(
        generator_verifier.verifier_scores >= threshold, dtype=np.float32)
    verifier_labels = np.array(
        generator_verifier.verifier_labels, dtype=np.float32)

    # Compute bootstrap confidence intervals for verifier metrics
    verifier_accuracy_interval = bootstrap(
        (verifier_labels, verifier_preds_binary),
        statistic=metrics.accuracy_score,
        confidence_level=confidence_level,
        n_resamples=n_bootstrap_resamples,
        paired=True,
        rng=seed,
    )

    verifier_precision_interval = bootstrap(
        (verifier_labels, verifier_preds_binary),
        statistic=lambda y_true, y_pred: metrics.precision_score(
            y_true, y_pred, zero_division=0),
        confidence_level=confidence_level,
        n_resamples=n_bootstrap_resamples,
        paired=True,
        rng=seed,
    )

    verifier_tpr_interval = bootstrap(
        (verifier_labels, verifier_preds_binary),
        statistic=lambda y_true, y_pred: metrics.recall_score(
            y_true, y_pred, zero_division=0),
        confidence_level=confidence_level,
        n_resamples=n_bootstrap_resamples,
        paired=True,
        rng=seed,
    )

    def compute_fpr(y_true, y_pred):
        tn, fp, fn, tp = metrics.confusion_matrix(y_true, y_pred).ravel()
        return fp / (fp + tn) if (fp + tn) > 0 else 0

    verifier_fpr_interval = bootstrap(
        (verifier_labels, verifier_preds_binary),
        statistic=compute_fpr,
        confidence_level=confidence_level,
        n_resamples=n_bootstrap_resamples,
        paired=True,
        rng=seed,
    )

    verifier_stats = {
        "accuracy_interval": _parse_bootstrap_interval(verifier_accuracy_interval),
        "accuracy_mean": float(metrics.accuracy_score(verifier_labels, verifier_preds_binary)),
        "precision_interval": _parse_bootstrap_interval(verifier_precision_interval),
        "precision_mean": float(metrics.precision_score(verifier_labels, verifier_preds_binary, zero_division=0)),
        "tpr_interval": _parse_bootstrap_interval(verifier_tpr_interval),
        "tpr_mean": float(metrics.recall_score(verifier_labels, verifier_preds_binary, zero_division=0)),
        "fpr_interval": _parse_bootstrap_interval(verifier_fpr_interval),
        "fpr_mean": float(compute_fpr(verifier_labels, verifier_preds_binary)),
    }

    return {
        **{f"tts_{k}": v for k, v in tts_results_stats.items()},
        **{f"verifier_{k}": v for k, v in verifier_stats.items()},
    }


def _calculate_accuracy_compute_points_for_thresholds_helper(
    *,
    tts_model_class: type[TestTimeScalingModel],
    generator_verifier: MockGeneratorVerifier,
    task: Task,
    test_doc: dict,
    confidence_level: float,
    n_samples: int,
    n_bootstrap_resamples: int,
    seed: int,
    threshold: float = None,
    best_of_n: int = None,
) -> tuple[str, dict]:
    """Process a single threshold value."""
    results_stats = sample_and_compute_accuracy_compute_statistics(
        tts_model_class=tts_model_class,
        generator_verifier=generator_verifier,
        task=task,
        test_doc=test_doc,
        threshold=threshold,
        best_of_n=best_of_n,
        confidence_level=confidence_level,
        n_samples=n_samples,
        n_bootstrap_resamples=n_bootstrap_resamples,
        seed=seed,
        show_pbar=False,
    )
    return (str(threshold or best_of_n), results_stats)


def calculate_accuracy_compute_points_for_thresholds(
    *,
    tts_model_class: type[TestTimeScalingModel],
    generator_verifier: MockGeneratorVerifier,
    task: Task,
    test_doc: dict,
    n_samples: int,
    thresholds_list: list[float] = None,
    best_of_n_list: list[int] = None,
    confidence_level: float = 0.95,
    n_bootstrap_resamples: int = 999,
    seed: int = 42,
    show_pbar: bool = True,
) -> dict[str, dict]:
    """Calculate the accuracy and compute points for a given list of thresholds.
    """
    results: dict[float, dict] = {}
    assert thresholds_list is not None or best_of_n_list is not None, \
        "Either thresholds_list or best_of_n_list must be provided"
    assert thresholds_list is None or best_of_n_list is None, \
        "Only one of thresholds_list or best_of_n_list must be provided"

    num_values = len(thresholds_list or best_of_n_list)
    max_workers = min(num_values, os.cpu_count())

    if thresholds_list is None:
        thresholds_list = [None] * num_values
    elif best_of_n_list is None:
        best_of_n_list = [None] * num_values

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks to the executor
        future_to_threshold = {
            executor.submit(
                _calculate_accuracy_compute_points_for_thresholds_helper,
                tts_model_class=tts_model_class,
                generator_verifier=generator_verifier,
                task=task,
                test_doc=test_doc,
                confidence_level=confidence_level,
                n_samples=n_samples,
                n_bootstrap_resamples=n_bootstrap_resamples,
                seed=seed,
                threshold=thr,
                best_of_n=best_of_n,
            ): (str(thr or best_of_n))
            for thr, best_of_n in zip(thresholds_list, best_of_n_list)
        }

        # Process completed futures with tqdm progress bar
        for future in tqdm(
            as_completed(future_to_threshold),
            total=num_values,
            desc="Sampling (accuracy, compute) points for each threshold",
            disable=not show_pbar,
        ):
            try:
                threshold_or_best_of_n, results_stats = future.result()
                results[threshold_or_best_of_n] = results_stats
            except Exception as exc:
                threshold_or_best_of_n = future_to_threshold[future]
                print(
                    f'Threshold {threshold_or_best_of_n} generated an exception: {exc}')

    return results
