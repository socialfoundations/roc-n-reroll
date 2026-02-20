"""Utilities for the plotting notebooks."""
import re
from collections import OrderedDict

import numpy as np
from scipy import integrate
from scipy.stats import binom
from scipy.interpolate import interp1d


_pretty_name_dict = OrderedDict({
    "llama_3_2_1b_instruct": "Llama 3.2 1B",
    "llama_3_2_3b_instruct": "Llama 3.2 3B",
    "llama_3_1_8b_instruct": "Llama 3.1 8B",
    "llama_4_scout_17b_16e_instruct": "Llama 4 17B 16E",

    "qwen3_1_7b": "Qwen3 1.7B",
    "qwen3_4b": "Qwen3 4B",
    "qwen3_8b": "Qwen3 8B",
    "qwen3_14b": "Qwen3 14B",
    "qwen3_32b": "Qwen3 32B",
})

_minified_name_dict = OrderedDict({
    "llama_3_2_1b_instruct": "L 1B",
    "llama_3_2_3b_instruct": "L 3B",
    "llama_3_1_8b_instruct": "L 8B",
    "llama_4_scout_17b_16e_instruct": "L 17B",

    "qwen3_1_7b": "Q 1.7B",
    "qwen3_4b": "Q 4B",
    "qwen3_8b": "Q 8B",
    "qwen3_14b": "Q 14B",
    "qwen3_32b": "Q 32B",
})


def sanitize_name(name: str, *, omit_org: bool = False) -> str:
    """Sanitize a name for use in a filename."""
    if omit_org:
        if "/" in name:
            name = name.split("/")[-1]
        if "--" in name:
            name = name.split("--")[-1]
    return re.sub(r"[^a-zA-Z0-9]", "_", name.lower())


def get_pretty_name(name: str, minify=False) -> str:
    """Get a prettified name for an LLM."""
    mapping = _pretty_name_dict if not minify else _minified_name_dict
    prettified_name = mapping.get(name)
    if prettified_name is None:
        sanitized_name = sanitize_name(name, omit_org=True)
        prettified_name = mapping.get(sanitized_name, sanitized_name)
    return prettified_name


def get_model_names_with_prefix(prefix: str) -> list[str]:
    """Get all model names that start with a given prefix."""
    return [name for name in _pretty_name_dict.keys() if name.startswith(prefix)]


def get_model_name_order_idx(name: str) -> int:
    """Get the order index of a model name."""
    if name not in _pretty_name_dict:
        name = sanitize_name(name, omit_org=True)
    return list(_pretty_name_dict.keys()).index(name)


def compute_early_stopping_n(
    compute: np.ndarray,
    accuracy: np.ndarray,
    *,
    delta: float = 0.01,
) -> int:
    """Return the compute value at which accuracy stops improving.
    """
    if len(compute) != len(accuracy):
        raise ValueError("compute_mean and accuracy_mean arrays must have the same length")

    if len(compute) < 2:
        return compute[-1]

    # Calculate relative differences in accuracy between consecutive n values
    accuracy_diffs = np.diff(accuracy) / accuracy[:-1]

    # Find the first index where the improvement is smaller than delta
    small_improvement_indices = np.where(accuracy_diffs < delta)[0]

    if len(small_improvement_indices) == 0:
        # If all improvements are >= delta, return the largest n
        return compute[-1]

    # Return the n value at the first point where improvement becomes smaller than delta
    max_n_index = min(small_improvement_indices[0] + 1, len(compute) - 1)
    return int(compute[max_n_index])


def compute_early_stopping_n_for_verifiers(
    pasrsed_verifier_results: dict,
    *,
    delta: float = 0.01,
) -> dict:
    """Compute max_n_bon for all verifiers using the parsed best-of-n results."""
    early_stopping_n_results = {}

    for verifier_name, results in pasrsed_verifier_results.items():
        if "best_of_n_compute_mean" in results:
            compute = results['best_of_n_compute_mean']
            accuracy = results['best_of_n_accuracy_mean']
        elif "rejection_sampling_compute_mean" in results:
            compute = results['rejection_sampling_compute_mean']
            accuracy = results['rejection_sampling_accuracy_mean']
        else:
            raise ValueError(f"No compute or rejection_sampling_compute_mean found in results for verifier: {verifier_name}")

        early_stopping_n = compute_early_stopping_n(
            compute,
            accuracy,
            delta=delta
        )

        early_stopping_n_results[verifier_name] = early_stopping_n

    return early_stopping_n_results


def find_largest_common_prefix(file_names):
    """
    Find the largest starting subsequence (prefix) common to all file names.

    Parameters
    ----------
    file_names : list of str
        List of file names to analyze.

    Returns
    -------
    str
        The largest common starting subsequence among all file names.
    """
    if not file_names:
        return ""

    # Start with the first file name as reference
    common_prefix = file_names[0]

    # Compare with each other file name
    for file_name in file_names[1:]:
        # Find the common prefix between current common_prefix and this file_name
        new_prefix = ""
        min_length = min(len(common_prefix), len(file_name))

        for i in range(min_length):
            if common_prefix[i] == file_name[i]:
                new_prefix += common_prefix[i]
            else:
                break

        common_prefix = new_prefix

        # If no common prefix remains, break early
        if not common_prefix:
            break

    return common_prefix


def expected_runtime(TPR, FPR, x):
    """
    Expected number of samples until the verifier accepts a generation (ŷ = 1).

    Parameters
    ----------
    TPR : float
        True positive rate = Pr(ŷ = 1 | y = 1)
    FPR : float
        False positive rate = Pr(ŷ = 1 | y = 0)
    x : float
        Base rate of correct generations (positives) = Pr(y = 1)

    Returns
    -------
    float
        Expected runtime (number of samples)
    """
    p_accept = x * TPR + (1 - x) * FPR
    return 1 / p_accept


def precision(TPR, FPR, x):
    """
    Precision of verifier: Pr(y = 1 | ŷ = 1).

    Parameters
    ----------
    TPR : float
        True positive rate = Pr(ŷ = 1 | y = 1)
    FPR : float
        False positive rate = Pr(ŷ = 1 | y = 0)
    x : float
        Base rate of correct generations (positives) = Pr(y = 1)

    Returns
    -------
    float
        Precision of the verifier
    """
    numerator = x * TPR
    denominator = x * TPR + (1 - x) * FPR
    return numerator / denominator


def AUROC(FPRs, p, k, f_tpr):
    """
    Calculate AUROC metric.

    Parameters
    ----------
    FPRs : array_like
        False positive rates
    p : int
        Parameter p
    k : int
        Parameter k
    f_tpr : callable
        Function to calculate true positive rate

    Returns
    -------
    float
        AUROC value
    """
    if k == 0:
        return 1.0
    else:
        return k * integrate.quad(
            lambda FPRs: (1 - np.array(FPRs)) ** (k - 1) * (1 - (1 - np.array(f_tpr(FPRs))) ** p),
            0, 1,
        )[0]


def best_of_n(FPRs, x, n, f_tpr):
    """
    Calculate best of n metric.

    Parameters
    ----------
    FPRs : array_like
        False positive rates
    x : float
        Base rate parameter
    n : int
        Number of samples
    f_tpr : callable
        Function to calculate true positive rate

    Returns
    -------
    float
        Best of n value
    """
    out = 0
    for wins in range(n + 1):
        out = out + binom.pmf(wins, n, x) * AUROC(FPRs, wins, n - wins, f_tpr)
    return out


def best_of_n_from_roc(fprs, tprs, x, n) -> float:
    """Calculate best of n metric from ROC curve.

    Parameters
    ----------
    fprs : array_like
        False positive rates (same order as tprs).
    tprs : array_like
        True positive rates (same order as fprs).
    x : float
        Accuracy of generator model.
    n : int
        Number of generations to sample.

    Returns
    -------
    float
        Expected accuracy of best of n generations.
    """
    # Construct function to compute TPR from FPR, interpolating between points
    f_tpr = interp1d(fprs, tprs, kind='linear')

    out = 0
    for wins in range(n + 1):
        out = out + binom.pmf(wins, n, x) * AUROC(fprs, wins, n - wins, f_tpr)
    return float(out)


# Balanced error case: FPR = 1 - TPR
def expected_runtime_balanced(TPR, x):
    """
    Expected runtime for balanced error case where FPR = 1 - TPR.

    Parameters
    ----------
    TPR : float
        True positive rate
    x : float
        Base rate of correct generations

    Returns
    -------
    float
        Expected runtime
    """
    FPR = 1 - TPR
    return expected_runtime(TPR, FPR, x)


def precision_balanced(TPR, x):
    """
    Precision for balanced error case where FPR = 1 - TPR.

    Parameters
    ----------
    TPR : float
        True positive rate
    x : float
        Base rate of correct generations

    Returns
    -------
    float
        Precision
    """
    FPR = 1 - TPR
    return precision(TPR, FPR, x)


def linear_interpolate(points, x):
    """
    Perform linear interpolation.

    Parameters
    ----------
    points : array_like
        Array of (x, y) coordinate pairs
    x : float or array_like
        X-coordinates at which to evaluate the interpolated values

    Returns
    -------
    float or ndarray
        Interpolated y-values
    """
    xp, yp = zip(*points)
    xp = np.array(xp)
    yp = np.array(yp)

    # Use numpy's interp for efficient linear interpolation
    return np.interp(x, xp, yp)
