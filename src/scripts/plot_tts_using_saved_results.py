"""Plotting helper: produce paper-ready TTS evaluation figures from saved results.

This script reproduces the plots in ``notebooks/paper-plots.ipynb``.  It reads
verified JSON files produced by ``run_verifier_on_saved_generations.py``,
computes best-of-n and rejection sampling accuracy/compute curves, and writes
PDF figures to disk.

Plots produced (when enough data is available):
  1. Standalone ROC curve for all verifiers.
  2. Standalone best-of-n accuracy-vs-compute plot.
  3. Standalone rejection sampling accuracy-vs-compute plot.
  4. Standalone combined RS + randomized-threshold plot.
  5. Three-panel combined analysis (ROC + RS + BoN).
  6. Three-panel per-verifier analysis (ROC + RS&BoN verifier 1 + RS&BoN verifier 2).

Example usage::

    python src/scripts/plot_tts_using_saved_results.py \\
        --results-dir results \\
        --task gsm8k \\
        --question-idx 7 \\
        --generator qwen3_1_7b \\
        --output-dir imgs \\
        --use-labels
"""
from __future__ import annotations

import json
import logging
import re
import warnings
from argparse import ArgumentParser
from collections import OrderedDict
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from sklearn.metrics import roc_auc_score, roc_curve, RocCurveDisplay

from lm_eval.tasks import TaskManager, get_task_dict

from llm_tts.best_of_n import BestOfNSamplingModel
from llm_tts.mock_generator_verifier import MockGeneratorVerifier
from llm_tts.randomized_threshold import RandomizedThreshold
from llm_tts.rejection_sampling import RejectionSamplingModel
from llm_tts.tts_utils import calculate_accuracy_compute_points_for_thresholds
from llm_tts.utils import sanitize_name


DEFAULT_BON_RUNTIME = [1, 2, 3, 4, 5, 10, 15, 20, 30, 50, 100, 200]

_PRETTY_NAME_MAP = OrderedDict({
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

_MINIFIED_NAME_MAP = OrderedDict({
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

PREDICTED_MARKER = "X"


def setup_arg_parser() -> ArgumentParser:
    parser = ArgumentParser(
        description="Plotting helper: produce paper-ready TTS evaluation "
        "figures from saved verified results.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Directory containing verified JSON files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("imgs"),
        help="Directory to save plots (PDF).",
    )
    parser.add_argument("--task", type=str, required=False, help="Task name to filter results.")
    parser.add_argument("--question-idx", type=int, required=False, help="Question index to filter results.")
    parser.add_argument("--generator", type=str, required=False, help="Generator name to filter results.")
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for shuffling and sampling.",
    )
    parser.add_argument(
        "--bon-runtime",
        type=str,
        default=None,
        help="Comma-separated list of best-of-n values.",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=9_999,
        help="Number of Monte Carlo samples for accuracy/compute curves.",
    )
    parser.add_argument(
        "--n-bootstrap-resamples",
        type=int,
        default=999,
        help="Bootstrap resamples for confidence intervals.",
    )
    parser.add_argument(
        "--max-thresholds",
        type=int,
        default=None,
        help="Limit number of thresholds for rejection sampling (use quantiles).",
    )
    parser.add_argument(
        "--skip-randomized-thresholds",
        action="store_true",
        help="Skip randomized-threshold rejection sampling curves.",
    )
    parser.add_argument(
        "--use-labels",
        action="store_true",
        help="Use verifier_labels instead of task metrics (offline mode).",
    )
    parser.add_argument(
        "--show-pbar",
        action="store_true",
        help="Show progress bars during sampling.",
    )
    return parser


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _find_largest_common_prefix(file_names: list[str]) -> str:
    if not file_names:
        return ""
    common_prefix = file_names[0]
    for file_name in file_names[1:]:
        new_prefix = ""
        min_length = min(len(common_prefix), len(file_name))
        for i in range(min_length):
            if common_prefix[i] == file_name[i]:
                new_prefix += common_prefix[i]
            else:
                break
        common_prefix = new_prefix
        if not common_prefix:
            break
    return common_prefix.strip("_")


def _get_pretty_name(name: str, minify: bool = False) -> str:
    mapping = _MINIFIED_NAME_MAP if minify else _PRETTY_NAME_MAP
    sanitized = sanitize_name(name, omit_org=True)
    return mapping.get(sanitized, sanitized)


def _get_model_order_idx(name: str) -> int:
    sanitized = sanitize_name(name, omit_org=True)
    if sanitized not in _PRETTY_NAME_MAP:
        return len(_PRETTY_NAME_MAP) + 1
    return list(_PRETTY_NAME_MAP.keys()).index(sanitized)


def _parse_bon_runtime(value: str | None) -> list[int]:
    if value is None:
        return DEFAULT_BON_RUNTIME
    return [int(v.strip()) for v in value.split(",") if v.strip()]


def _load_task(task_name: str):
    base_dir = Path(__file__).resolve().parent
    tasks_path = str(base_dir / ".." / "llm_tts/tasks")
    tm = TaskManager(include_path=tasks_path)
    task_dict = get_task_dict(task_name, task_manager=tm)
    return next(iter(task_dict.values()))


class LabelTask:
    def __init__(self, response_labels: dict[str, float]):
        self.response_labels = response_labels

    def process_results(self, doc: dict, results: list[str]) -> dict:
        response = results[0]
        label = self.response_labels.get(response)
        if label is None:
            raise ValueError("Response not found in label map.")
        return {"exact_match": float(label)}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_verified_files(args) -> list[tuple[Path, dict]]:
    if not args.results_dir.exists():
        raise FileNotFoundError(f"Results directory not found: {args.results_dir}")

    verified_files = []
    for path in args.results_dir.glob("*.json"):
        try:
            with open(path, "r") as f:
                data = json.load(f)
        except json.JSONDecodeError:
            continue

        if "verifier_scores" not in data or "verifier_labels" not in data:
            continue
        if args.task and data.get("task_name") != args.task:
            continue
        if args.question_idx is not None and data.get("question_idx") != args.question_idx:
            continue
        if args.generator:
            gen_name = data.get("generator", {}).get("name")
            if gen_name is None:
                continue
            if sanitize_name(gen_name, omit_org=True) != sanitize_name(args.generator, omit_org=True):
                continue

        verified_files.append((path, data))

    if not verified_files:
        raise ValueError("No verified JSON files matched the filters.")
    return verified_files


def _prepare_generator_verifier_map(verified_files: list[tuple[Path, dict]], seed: int) -> OrderedDict:
    generator_verifier_map = {}
    for path, data in verified_files:
        verifier_name = data.get("verifier", {}).get("name")
        if verifier_name is None:
            raise ValueError(f"Missing verifier name in {path}")
        generator_verifier_map[verifier_name] = MockGeneratorVerifier.from_json(path, seed=seed)

    generator_verifier_map = OrderedDict(
        sorted(generator_verifier_map.items(), key=lambda x: -_get_model_order_idx(x[0]))
    )
    return generator_verifier_map


# ---------------------------------------------------------------------------
# Color / style maps  (matches notebook cell 12)
# ---------------------------------------------------------------------------

def _build_color_maps(generator_name: str, verifier_names: list[str]):
    import seaborn as sns

    sanitized_generator_name = sanitize_name(generator_name, omit_org=True)
    if "qwen3" in sanitized_generator_name:
        base_prefix = "qwen3"
    elif "llama" in sanitized_generator_name:
        base_prefix = "llama"
    else:
        sanitized_verifiers = [sanitize_name(name, omit_org=True) for name in verifier_names]
        qwen_matches = sum(name.startswith("qwen3") for name in sanitized_verifiers)
        llama_matches = sum(name.startswith("llama") for name in sanitized_verifiers)
        base_prefix = "qwen3" if qwen_matches >= llama_matches else "llama"

    model_names = [name for name in _PRETTY_NAME_MAP.keys() if name.startswith(base_prefix)]
    palette = sns.color_palette("tab10", n_colors=len(model_names))
    if base_prefix == "llama":
        palette = [palette[2], palette[0], palette[2], palette[1]] + palette[4:]
        linestyles = ["--", "-", ":", "-."] * 3
    else:
        linestyles = ["-", "--", ":", "-."] * 3

    model_color_map = dict(zip(model_names, palette))
    model_line_style_map = dict(zip(model_names, linestyles))
    return model_color_map, model_line_style_map


# ---------------------------------------------------------------------------
# Theoretical / predicted helpers
# ---------------------------------------------------------------------------

def _best_of_n_from_roc(fprs, tprs, base_acc, n):
    from scipy.stats import binom
    from scipy.interpolate import interp1d
    from scipy import integrate

    def auroc(fprs_inner, p, k, f_tpr):
        if k == 0:
            return 1.0
        return k * integrate.quad(
            lambda fpr_vals: (1 - np.array(fpr_vals)) ** (k - 1)
            * (1 - (1 - np.array(f_tpr(fpr_vals))) ** p),
            0,
            1,
        )[0]

    f_tpr = interp1d(fprs, tprs, kind="linear")
    out = 0
    for wins in range(n + 1):
        out = out + binom.pmf(wins, n, base_acc) * auroc(fprs, wins, n - wins, f_tpr)
    return float(out)


def _expected_runtime(tpr, fpr, base_acc):
    p_accept = base_acc * tpr + (1 - base_acc) * fpr
    return 1 / p_accept


def _precision(tpr, fpr, base_acc):
    numerator = base_acc * tpr
    denominator = base_acc * tpr + (1 - base_acc) * fpr
    return numerator / denominator


# ---------------------------------------------------------------------------
# Result parsers
# ---------------------------------------------------------------------------

def _parse_bon_results(best_of_n_results_stats: dict) -> dict:
    sorted_stats = sorted(best_of_n_results_stats.items(), key=lambda x: int(x[0]))
    bon_accuracy_mean = np.array([d["tts_accuracy_mean"] for _, d in sorted_stats])
    bon_compute_mean = np.array([d["tts_compute_mean"] for _, d in sorted_stats], dtype=np.int32)
    bon_accuracy_conf_int = np.array([d["tts_accuracy_interval"] for _, d in sorted_stats])
    base_accuracy = sorted_stats[0][1]["tts_accuracy_mean"]
    return {
        "best_of_n_accuracy_mean": bon_accuracy_mean,
        "best_of_n_compute_mean": bon_compute_mean,
        "best_of_n_accuracy_conf_int": bon_accuracy_conf_int,
        "base_generator_accuracy": base_accuracy,
    }


def _compute_early_stopping_n(
    compute: np.ndarray,
    accuracy: np.ndarray,
    *,
    delta: float = 0.01,
) -> int:
    if len(compute) != len(accuracy):
        raise ValueError("compute and accuracy arrays must have the same length")
    if len(compute) == 0:
        raise ValueError("compute and accuracy arrays must be non-empty")
    if len(compute) < 2:
        return int(compute[-1])

    accuracy_diffs = np.diff(accuracy) / accuracy[:-1]
    small_improvement_indices = np.where(accuracy_diffs < delta)[0]

    if len(small_improvement_indices) == 0:
        return int(compute[-1])

    max_n_index = min(small_improvement_indices[0] + 1, len(compute) - 1)
    return int(compute[max_n_index])


def _compute_early_stopping_n_for_verifiers(
    parsed_verifier_results: dict,
    *,
    delta: float = 0.01,
) -> dict:
    early_stopping_n_results = {}

    for verifier_name, results in parsed_verifier_results.items():
        if "best_of_n_compute_mean" in results:
            compute = results["best_of_n_compute_mean"]
            accuracy = results["best_of_n_accuracy_mean"]
        elif "rejection_sampling_compute_mean" in results:
            compute = results["rejection_sampling_compute_mean"]
            accuracy = results["rejection_sampling_accuracy_mean"]
        else:
            raise ValueError(
                "No compute or rejection_sampling_compute_mean found in results "
                f"for verifier: {verifier_name}"
            )

        early_stopping_n_results[verifier_name] = _compute_early_stopping_n(
            compute,
            accuracy,
            delta=delta,
        )

    return early_stopping_n_results


def _parse_rejection_sampling_results(rs_results_stats: dict) -> dict:
    sorted_stats = sorted(
        rs_results_stats.items(),
        key=lambda x: float(x[0]) if (x[0] not in {None, "null", "None"}) else 0.0,
    )
    rs_accuracy_mean = np.array([d["tts_accuracy_mean"] for _, d in sorted_stats])
    rs_compute_mean = np.array([d["tts_compute_mean"] for _, d in sorted_stats])
    rs_accuracy_conf_int = np.array([d["tts_accuracy_interval"] for _, d in sorted_stats])
    rs_compute_conf_int = np.array([d["tts_compute_interval"] for _, d in sorted_stats])
    base_accuracy = sorted_stats[0][1]["tts_accuracy_mean"]
    return {
        "rejection_sampling_accuracy_mean": rs_accuracy_mean,
        "rejection_sampling_compute_mean": rs_compute_mean,
        "rejection_sampling_accuracy_conf_int": rs_accuracy_conf_int,
        "rejection_sampling_compute_conf_int": rs_compute_conf_int,
        "base_generator_accuracy": base_accuracy,
    }


def _parse_rs_randomized_thresholds_results(rs_randomized_stats: dict) -> dict:
    sorted_stats = sorted(rs_randomized_stats.items(), key=lambda x: x[1]["tts_compute_mean"])
    rand_acc_mean = []
    rand_compute_mean = []
    rand_acc_conf = []
    rand_compute_conf = []
    rand_alphas = []

    for thr_str, stats in sorted_stats:
        rand_acc_mean.append(stats["tts_accuracy_mean"])
        rand_compute_mean.append(stats["tts_compute_mean"])
        rand_acc_conf.append(stats["tts_accuracy_interval"])
        rand_compute_conf.append(stats["tts_compute_interval"])
        match = re.search(r".*alpha=(?P<alpha>(\d?\.)?\d+)]", str(thr_str))
        if match:
            rand_alphas.append(float(match.group("alpha")))

    return {
        "randomized_accuracy_mean": np.array(rand_acc_mean),
        "randomized_compute_mean": np.array(rand_compute_mean),
        "randomized_accuracy_conf_int": np.array(rand_acc_conf),
        "randomized_compute_conf_int": np.array(rand_compute_conf),
        "randomized_alphas": np.array(rand_alphas),
        "base_generator_accuracy": sorted_stats[0][1]["tts_accuracy_mean"],
    }


def _combine_rejection_sampling_results(
    *,
    generator_verifier: MockGeneratorVerifier,
    rs_results_parsed: dict,
    rs_rand_results_parsed: dict,
    rs_results_stats: dict,
) -> dict:
    rs_acc = rs_results_parsed["rejection_sampling_accuracy_mean"]
    rs_compute = rs_results_parsed["rejection_sampling_compute_mean"]
    rs_acc_ci = rs_results_parsed["rejection_sampling_accuracy_conf_int"]
    rs_compute_ci = rs_results_parsed["rejection_sampling_compute_conf_int"]

    rand_acc = rs_rand_results_parsed["randomized_accuracy_mean"]
    rand_compute = rs_rand_results_parsed["randomized_compute_mean"]
    rand_acc_ci = rs_rand_results_parsed["randomized_accuracy_conf_int"]
    rand_compute_ci = rs_rand_results_parsed["randomized_compute_conf_int"]
    rand_alphas = rs_rand_results_parsed["randomized_alphas"]
    base_acc = rs_results_parsed["base_generator_accuracy"]

    scores = generator_verifier.verifier_scores
    labels = generator_verifier.verifier_labels
    fpr, tpr, _ = roc_curve(labels, scores)
    fpr_tpr_inf = np.array((fpr[0], tpr[0]))
    fpr_tpr_1 = np.array((fpr[1], tpr[1]))

    def predicted_fpr_tpr(alpha: float) -> np.ndarray:
        return (1 - alpha) * fpr_tpr_inf + alpha * fpr_tpr_1

    combined_acc = np.concatenate([rs_acc, rand_acc])
    combined_compute = np.concatenate([rs_compute, rand_compute])
    combined_acc_ci = np.concatenate([rs_acc_ci, rand_acc_ci])
    combined_compute_ci = np.concatenate([rs_compute_ci, rand_compute_ci])

    sort_idx = np.argsort(combined_compute)
    combined_acc = combined_acc[sort_idx]
    combined_compute = combined_compute[sort_idx]
    combined_acc_ci = combined_acc_ci[sort_idx]
    combined_compute_ci = combined_compute_ci[sort_idx]

    rs_theoretical_compute = []
    rs_theoretical_accuracy = []
    for _, stats in rs_results_stats.items():
        verifier_tpr = stats["verifier_tpr_mean"]
        verifier_fpr = stats["verifier_fpr_mean"]
        rs_theoretical_compute.append(_expected_runtime(verifier_tpr, verifier_fpr, base_acc))
        rs_theoretical_accuracy.append(_precision(verifier_tpr, verifier_fpr, base_acc))

    rs_theoretical_compute = np.array(rs_theoretical_compute)
    rs_theoretical_accuracy = np.array(rs_theoretical_accuracy)

    rs_rand_theoretical_compute = []
    rs_rand_theoretical_accuracy = []
    for alpha in rand_alphas:
        verifier_fpr, verifier_tpr = predicted_fpr_tpr(alpha)
        rs_rand_theoretical_compute.append(_expected_runtime(verifier_tpr, verifier_fpr, base_acc))
        rs_rand_theoretical_accuracy.append(_precision(verifier_tpr, verifier_fpr, base_acc))

    rs_rand_theoretical_compute = np.array(rs_rand_theoretical_compute)
    rs_rand_theoretical_accuracy = np.array(rs_rand_theoretical_accuracy)

    combined_theoretical_compute = np.concatenate([
        rs_theoretical_compute,
        rs_rand_theoretical_compute,
    ])
    combined_theoretical_accuracy = np.concatenate([
        rs_theoretical_accuracy,
        rs_rand_theoretical_accuracy,
    ])

    sort_idx = np.argsort(combined_theoretical_compute)
    combined_theoretical_compute = combined_theoretical_compute[sort_idx]
    combined_theoretical_accuracy = combined_theoretical_accuracy[sort_idx]

    return {
        "combined_accuracy_mean": combined_acc,
        "combined_compute_mean": combined_compute,
        "combined_accuracy_conf_int": combined_acc_ci,
        "combined_compute_conf_int": combined_compute_ci,
        "combined_theoretical_compute": combined_theoretical_compute,
        "combined_theoretical_accuracy": combined_theoretical_accuracy,
    }


# ---------------------------------------------------------------------------
# Legend builders  (match notebook exactly)
# ---------------------------------------------------------------------------

def _build_custom_legend(
    ax,
    generator_verifier_map: OrderedDict,
    model_color_map: dict,
    model_line_style_map: dict,
    *,
    include_predicted: bool = True,
    reference_ax=None,
    fontsize: int = 12,
    loc: str = "upper left",
    bbox_to_anchor: tuple = (1.05, 1),
):
    """Build the standard per-verifier custom legend used throughout the notebook."""
    legend_handles = []
    legend_labels = []

    for verifier_name in generator_verifier_map.keys():
        model_key = sanitize_name(verifier_name, omit_org=True)
        color = model_color_map.get(model_key, "steelblue")
        ls = model_line_style_map.get(model_key, "-")
        pretty = _get_pretty_name(verifier_name, minify=True)
        handle = Line2D([0], [0], color=color, linestyle=ls, linewidth=2,
                        markerfacecolor=color, markeredgecolor=color)
        legend_handles.append(handle)
        legend_labels.append(pretty)

    if include_predicted:
        ref = reference_ax if reference_ax is not None else ax
        handles, labels = ref.get_legend_handles_labels()
        for handle, label in zip(handles, labels):
            if label == "Predicted":
                grey_handle = Line2D(
                    [0], [0], color="grey", linestyle=handle.get_linestyle(),
                    linewidth=handle.get_linewidth(), marker=handle.get_marker(),
                    markersize=handle.get_markersize())
                legend_handles.append(grey_handle)
                legend_labels.append(label)
                break

    # 95% c.i. entry
    error_cap_handle = Line2D(
        [0], [0], color="grey", linewidth=0, marker="|", markersize=12,
        markerfacecolor="grey", markeredgecolor="grey")
    legend_handles.append(error_cap_handle)
    legend_labels.append("95% c.i.")

    ax.legend(
        legend_handles, legend_labels,
        fontsize=fontsize, loc=loc,
        bbox_to_anchor=bbox_to_anchor,
        borderaxespad=0.0,
    )


# ---------------------------------------------------------------------------
# Individual plotting functions
# ---------------------------------------------------------------------------

def _plot_roc_curve(
    generator_verifier: MockGeneratorVerifier,
    verifier_name: str,
    ax,
    model_color_map: dict,
    model_line_style_map: dict,
):
    scores = generator_verifier.verifier_scores
    labels = generator_verifier.verifier_labels
    model_key = sanitize_name(verifier_name, omit_org=True)
    RocCurveDisplay.from_predictions(
        labels,
        scores,
        name=_get_pretty_name(verifier_name, minify=True),
        plot_chance_level=False,
        ax=ax,
        color=model_color_map.get(model_key, "steelblue"),
        linestyle=model_line_style_map.get(model_key, "-"),
    )


def _plot_best_of_n_results(
    *,
    ax,
    generator_verifier: MockGeneratorVerifier,
    best_of_n_accuracy_mean: np.ndarray,
    best_of_n_compute_mean: np.ndarray,
    best_of_n_accuracy_conf_int: np.ndarray,
    base_generator_accuracy: float,
    verifier_name: str,
    model_color_map: dict,
    model_line_style_map: dict,
    plot_predicted: bool = False,
    max_n: int | None = None,
    linestyle: str | None = None,
    color: str | None = None,
):
    if max_n is not None:
        mask = best_of_n_compute_mean <= max_n
        best_of_n_compute_mean = best_of_n_compute_mean[mask]
        best_of_n_accuracy_mean = best_of_n_accuracy_mean[: len(best_of_n_compute_mean)]
        best_of_n_accuracy_conf_int = best_of_n_accuracy_conf_int[: len(best_of_n_compute_mean)]

    yerr = np.vstack([
        best_of_n_accuracy_mean - best_of_n_accuracy_conf_int[:, 0],
        best_of_n_accuracy_conf_int[:, 1] - best_of_n_accuracy_mean,
    ])

    model_key = sanitize_name(verifier_name, omit_org=True)
    model_color = color or model_color_map.get(model_key, "steelblue")
    model_ls = linestyle or model_line_style_map.get(model_key, "-")
    label = _get_pretty_name(verifier_name, minify=True)

    ax.plot(
        best_of_n_compute_mean,
        best_of_n_accuracy_mean,
        color=model_color,
        linestyle=model_ls,
        linewidth=2,
        alpha=0.8,
        label=label,
    )
    ax.errorbar(
        best_of_n_compute_mean,
        best_of_n_accuracy_mean,
        yerr=yerr,
        fmt="none",
        capsize=4,
        capthick=2,
        color=model_color,
        alpha=0.6,
    )

    if plot_predicted:
        scores = generator_verifier.verifier_scores
        labels = generator_verifier.verifier_labels
        fprs, tprs, _ = roc_curve(y_true=labels, y_score=scores)
        bon_predicted = [
            _best_of_n_from_roc(fprs, tprs, base_generator_accuracy, n)
            for n in best_of_n_compute_mean
        ]
        ax.plot(
            best_of_n_compute_mean,
            bon_predicted,
            marker=PREDICTED_MARKER,
            color=model_color,
            linewidth=0,
            markersize=8,
            alpha=0.8,
            label="Predicted",
        )

    ax.set_xlabel("Compute", fontweight="bold")
    ax.set_ylabel("Accuracy", fontweight="bold")


def _plot_rejection_sampling_results(
    *,
    ax,
    rejection_sampling_results_stats: dict,
    rejection_sampling_accuracy_mean: np.ndarray,
    rejection_sampling_compute_mean: np.ndarray,
    rejection_sampling_accuracy_conf_int: np.ndarray,
    rejection_sampling_compute_conf_int: np.ndarray,
    base_generator_accuracy: float,
    verifier_name: str,
    model_color_map: dict,
    model_line_style_map: dict,
    plot_predicted: bool = False,
):
    xerr = np.vstack([
        rejection_sampling_compute_mean - rejection_sampling_compute_conf_int[:, 0],
        rejection_sampling_compute_conf_int[:, 1] - rejection_sampling_compute_mean,
    ])
    yerr = np.vstack([
        rejection_sampling_accuracy_mean - rejection_sampling_accuracy_conf_int[:, 0],
        rejection_sampling_accuracy_conf_int[:, 1] - rejection_sampling_accuracy_mean,
    ])

    model_key = sanitize_name(verifier_name, omit_org=True)
    model_color = model_color_map.get(model_key, "steelblue")
    model_ls = model_line_style_map.get(model_key, "-")
    label = _get_pretty_name(verifier_name, minify=True)

    ax.plot(
        rejection_sampling_compute_mean,
        rejection_sampling_accuracy_mean,
        color=model_color,
        linestyle=model_ls,
        linewidth=2,
        alpha=0.8,
        label=label,
    )
    ax.errorbar(
        rejection_sampling_compute_mean,
        rejection_sampling_accuracy_mean,
        xerr=xerr,
        yerr=yerr,
        fmt="none",
        capsize=4,
        capthick=2,
        color=model_color,
        alpha=0.6,
    )

    if plot_predicted:
        rs_theoretical_compute = []
        rs_theoretical_accuracy = []
        for _, stats in rejection_sampling_results_stats.items():
            verifier_tpr = stats["verifier_tpr_mean"]
            verifier_fpr = stats["verifier_fpr_mean"]
            rs_theoretical_compute.append(
                _expected_runtime(verifier_tpr, verifier_fpr, base_generator_accuracy))
            rs_theoretical_accuracy.append(
                _precision(verifier_tpr, verifier_fpr, base_generator_accuracy))
        ax.plot(
            np.array(rs_theoretical_compute),
            np.array(rs_theoretical_accuracy),
            marker=PREDICTED_MARKER,
            color=model_color,
            linewidth=0,
            markersize=8,
            alpha=0.8,
            label="Predicted",
        )

    ax.set_xlabel("Compute", fontweight="bold")
    ax.set_ylabel("Accuracy", fontweight="bold")


def _plot_rejection_sampling_results_combined(
    *,
    ax,
    combined_accuracy_mean: np.ndarray,
    combined_compute_mean: np.ndarray,
    combined_accuracy_conf_int: np.ndarray,
    combined_compute_conf_int: np.ndarray,
    combined_theoretical_compute: np.ndarray,
    combined_theoretical_accuracy: np.ndarray,
    verifier_name: str,
    model_color_map: dict,
    model_line_style_map: dict,
    plot_predicted: bool = True,
    linestyle: str | None = None,
    color: str | None = None,
):
    model_key = sanitize_name(verifier_name, omit_org=True)
    model_color = color or model_color_map.get(model_key, "steelblue")
    model_ls = linestyle or model_line_style_map.get(model_key, "-")
    label = _get_pretty_name(verifier_name, minify=True)

    xerr = np.vstack([
        combined_compute_mean - combined_compute_conf_int[:, 0],
        combined_compute_conf_int[:, 1] - combined_compute_mean,
    ])
    yerr = np.vstack([
        combined_accuracy_mean - combined_accuracy_conf_int[:, 0],
        combined_accuracy_conf_int[:, 1] - combined_accuracy_mean,
    ])

    ax.plot(
        combined_compute_mean,
        combined_accuracy_mean,
        color=model_color,
        linestyle=model_ls,
        linewidth=2,
        alpha=0.8,
        label=label,
    )
    ax.errorbar(
        combined_compute_mean,
        combined_accuracy_mean,
        xerr=xerr,
        yerr=yerr,
        fmt="none",
        capsize=4,
        capthick=2,
        color=model_color,
        alpha=0.6,
    )

    if plot_predicted:
        ax.plot(
            combined_theoretical_compute,
            combined_theoretical_accuracy,
            color=model_color,
            marker=PREDICTED_MARKER,
            linewidth=0,
            markersize=8,
            alpha=0.8,
            label="Predicted",
        )

    ax.set_xlabel("Compute", fontweight="bold")
    ax.set_ylabel("Accuracy", fontweight="bold")


# ---------------------------------------------------------------------------
# Colored tick helper  (matches notebook cell 40)
# ---------------------------------------------------------------------------

def _color_tick_labels(*axes):
    """Color specific x-tick labels to highlight different x-axis scales."""
    tick_val_to_color = {
        1: "darkblue",
        2: "red",
        10: "darkred",
    }
    for ax in axes:
        for label in ax.get_xticklabels():
            try:
                tick_value = float(label.get_text())
            except (ValueError, TypeError):
                continue
            if tick_value in tick_val_to_color:
                label.set_color(tick_val_to_color[tick_value])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    import seaborn as sns
    from scipy.integrate import IntegrationWarning

    logging.getLogger().setLevel(logging.INFO)
    args = setup_arg_parser().parse_args()
    bon_runtime = _parse_bon_runtime(args.bon_runtime)

    # Suppress repetitive scipy integration warnings from theoretical BoN
    # predictions (numerical noise in integrate.quad for large n values).
    warnings.filterwarnings("ignore", category=IntegrationWarning)
    # Suppress matplotlib tight_layout warnings for shared-axis 3-panel plots.
    warnings.filterwarnings("ignore", message=".*tight_layout.*", category=UserWarning)

    # Set seaborn theme to match notebook (cell 11)
    sns.set_theme(style="whitegrid", rc={"grid.linestyle": "--", "grid.alpha": 0.5})

    verified_files = _load_verified_files(args)
    generator_name = args.generator
    if generator_name is None:
        generator_name = verified_files[0][1].get("generator", {}).get("name", "")
    if not generator_name:
        raise ValueError("Could not infer generator name. Provide --generator.")

    generator_verifier_map = _prepare_generator_verifier_map(verified_files, args.seed)
    verifier_names = list(generator_verifier_map.keys())

    img_prefix = _find_largest_common_prefix([p.name for p, _ in verified_files])
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    def img_path(name: str) -> Path:
        return (output_dir / f"{img_prefix}_{name}").with_suffix(".pdf")

    task_name = args.task or verified_files[0][1].get("task_name")
    if task_name is None:
        raise ValueError("Could not infer task name. Provide --task.")

    test_doc = verified_files[0][1].get("test_doc")
    if test_doc is None:
        raise ValueError("Missing test_doc in verified JSON.")

    task = None if args.use_labels else _load_task(task_name)

    def task_for_eval(gen_ver: MockGeneratorVerifier):
        if not args.use_labels:
            return task
        if gen_ver.verifier_labels is None:
            raise ValueError("verifier_labels missing; cannot use --use-labels.")
        label_map = {
            resp: float(label)
            for resp, label in zip(gen_ver.generations.tolist(), gen_ver.verifier_labels.tolist())
        }
        return LabelTask(label_map)

    model_color_map, model_line_style_map = _build_color_maps(generator_name, verifier_names)

    pretty_gen_name = _get_pretty_name(generator_name, minify=False).replace(" ", "-")

    # ------------------------------------------------------------------
    # Compute results for each verifier
    # ------------------------------------------------------------------
    bon_results_for_verifier = OrderedDict()
    bon_results_for_verifier_parsed = OrderedDict()

    rs_results_for_verifier = OrderedDict()
    rs_results_for_verifier_parsed = OrderedDict()

    rs_randomized_results_for_verifier = OrderedDict()
    rs_randomized_results_for_verifier_parsed = OrderedDict()

    for verifier_name, gen_ver in generator_verifier_map.items():
        results_path = Path(gen_ver.details["json_path"])

        max_generations = len(gen_ver.generations)
        bon_runtime_for_verifier = [n for n in bon_runtime if n <= max_generations]
        if not bon_runtime_for_verifier:
            raise ValueError(
                f"Best-of-n list {bon_runtime} exceeds available generations "
                f"({max_generations}) for {verifier_name}."
            )
        if len(bon_runtime_for_verifier) != len(bon_runtime):
            logging.info(
                "Filtered best-of-n list for %s to %s (max generations: %d)",
                verifier_name,
                bon_runtime_for_verifier,
                max_generations,
            )

        # Best-of-n
        bon_results_path = results_path.with_suffix(".best-of-n-results.json")
        if bon_results_path.exists():
            with open(bon_results_path, "r") as f:
                bon_results = json.load(f)
        else:
            bon_results = calculate_accuracy_compute_points_for_thresholds(
                tts_model_class=BestOfNSamplingModel,
                generator_verifier=gen_ver,
                task=task_for_eval(gen_ver),
                test_doc=test_doc,
                confidence_level=0.95,
                n_samples=args.n_samples,
                n_bootstrap_resamples=args.n_bootstrap_resamples,
                seed=args.seed,
                best_of_n_list=bon_runtime_for_verifier,
                show_pbar=args.show_pbar,
            )
            with open(bon_results_path, "w") as f:
                json.dump(bon_results, f, indent=4)
        bon_results_for_verifier[verifier_name] = bon_results
        bon_results_for_verifier_parsed[verifier_name] = _parse_bon_results(bon_results)

        # Rejection sampling thresholds
        thresholds = np.unique(gen_ver.verifier_scores).tolist()
        if args.max_thresholds and len(thresholds) > args.max_thresholds:
            quantiles = np.linspace(0, 1, args.max_thresholds)
            thresholds = np.unique(np.quantile(gen_ver.verifier_scores, quantiles)).tolist()

        rs_results_path = results_path.with_suffix(".rejection-sampling-results.json")
        if rs_results_path.exists():
            with open(rs_results_path, "r") as f:
                rs_results = json.load(f)
        else:
            rs_results = calculate_accuracy_compute_points_for_thresholds(
                tts_model_class=RejectionSamplingModel,
                generator_verifier=gen_ver,
                task=task_for_eval(gen_ver),
                test_doc=test_doc,
                confidence_level=0.95,
                n_samples=args.n_samples,
                n_bootstrap_resamples=args.n_bootstrap_resamples,
                thresholds_list=thresholds,
                seed=args.seed,
                show_pbar=args.show_pbar,
            )
            with open(rs_results_path, "w") as f:
                json.dump(rs_results, f, indent=4)
        rs_results_for_verifier[verifier_name] = rs_results
        rs_results_for_verifier_parsed[verifier_name] = _parse_rejection_sampling_results(rs_results)

        # Randomized thresholds
        if not args.skip_randomized_thresholds:
            rand_results_path = results_path.with_suffix(
                ".rejection-sampling-results.randomized-thresholds.json")
            if rand_results_path.exists():
                with open(rand_results_path, "r") as f:
                    rand_results = json.load(f)
            else:
                if len(thresholds) < 2:
                    rand_results = {}
                else:
                    randomized_thresholds = [
                        RandomizedThreshold(
                            lower_threshold=float(np.mean(thresholds[-2:])),
                            upper_threshold=float("inf"),
                            alpha=a,
                            seed=args.seed,
                        )
                        for a in np.arange(0.1, 1.0, 0.2)
                    ]
                    rand_results = calculate_accuracy_compute_points_for_thresholds(
                        tts_model_class=RejectionSamplingModel,
                        generator_verifier=gen_ver,
                        task=task_for_eval(gen_ver),
                        test_doc=test_doc,
                        confidence_level=0.95,
                        n_samples=args.n_samples,
                        n_bootstrap_resamples=args.n_bootstrap_resamples,
                        thresholds_list=randomized_thresholds,
                        seed=args.seed,
                        show_pbar=args.show_pbar,
                    )
                    with open(rand_results_path, "w") as f:
                        json.dump(rand_results, f, indent=4)

            rs_randomized_results_for_verifier[verifier_name] = rand_results
            if rand_results:
                rs_randomized_results_for_verifier_parsed[verifier_name] = (
                    _parse_rs_randomized_thresholds_results(rand_results)
                )

    # ------------------------------------------------------------------
    # Early stopping
    # ------------------------------------------------------------------
    early_stop_n_per_verifier = _compute_early_stopping_n_for_verifiers(
        bon_results_for_verifier_parsed,
        delta=0.05,
    )
    early_stop_n = max(early_stop_n_per_verifier.values()) + 1
    early_stop_n_for_combined_plot = max(early_stop_n - 1, 1)

    # ==================================================================
    # Plot 1: ROC curves  (notebook cell 14)
    # ==================================================================
    fig, ax = plt.subplots(1, 1, figsize=(4, 3))
    for verifier_name, gen_ver in generator_verifier_map.items():
        _plot_roc_curve(gen_ver, verifier_name, ax, model_color_map, model_line_style_map)
    ax.plot([0, 1], [0, 1], color="black", linestyle="--", alpha=0.5, label="Chance level")
    ax.legend(loc="lower right")
    ax.set_xlabel("False Positive Rate", fontweight="bold")
    ax.set_ylabel("True Positive Rate", fontweight="bold")
    ax.set_title("Verifiers ROC Curves", fontweight="bold")
    fig.savefig(img_path("roc-curve"), dpi=300, bbox_inches="tight")

    # ==================================================================
    # Plot 2: Best-of-n  (notebook cell 25)
    # ==================================================================
    fig, ax = plt.subplots(figsize=(5, 4))
    for verifier_name in generator_verifier_map.keys():
        _plot_best_of_n_results(
            ax=ax,
            generator_verifier=generator_verifier_map[verifier_name],
            plot_predicted=True,
            verifier_name=verifier_name,
            model_color_map=model_color_map,
            model_line_style_map=model_line_style_map,
            max_n=early_stop_n,
            **bon_results_for_verifier_parsed[verifier_name],
        )
    fig.suptitle(r"Best-of-$n$", fontsize=16, fontweight="bold", y=0.93, x=0.41)
    ax.set_title(f"(Generator: {pretty_gen_name})", fontsize=12)
    _build_custom_legend(
        ax, generator_verifier_map, model_color_map, model_line_style_map,
        reference_ax=ax,
    )
    plt.tight_layout()
    fig.savefig(img_path("best-of-n.accuracy-vs-compute.line"), dpi=300, bbox_inches="tight")

    # ==================================================================
    # Plot 3: Rejection sampling  (notebook cell 31)
    # ==================================================================
    fig, ax = plt.subplots(figsize=(5, 4))
    for verifier_name in generator_verifier_map.keys():
        parsed = rs_results_for_verifier_parsed[verifier_name]
        _plot_rejection_sampling_results(
            ax=ax,
            rejection_sampling_results_stats=rs_results_for_verifier[verifier_name],
            plot_predicted=True,
            verifier_name=verifier_name,
            model_color_map=model_color_map,
            model_line_style_map=model_line_style_map,
            **parsed,
        )
    fig.suptitle("Rejection Sampling", fontsize=16, fontweight="bold", y=0.93, x=0.40)
    ax.set_title(f"(Generator: {pretty_gen_name})", fontsize=12)
    _build_custom_legend(
        ax, generator_verifier_map, model_color_map, model_line_style_map,
        reference_ax=ax,
    )
    plt.tight_layout()
    fig.savefig(img_path("rejection-sampling.accuracy-vs-compute.line"), dpi=300, bbox_inches="tight")

    # ------------------------------------------------------------------
    verifiers_for_combined = [
        v for v in generator_verifier_map.keys()
        if v in rs_randomized_results_for_verifier_parsed
    ]

    # ==================================================================
    # Plot 4: Combined RS + randomized thresholds  (notebook cell 39)
    # ==================================================================
    if verifiers_for_combined:
        fig, ax = plt.subplots(figsize=(5, 4))
        for verifier_name in verifiers_for_combined:
            gen_ver = generator_verifier_map[verifier_name]
            combined = _combine_rejection_sampling_results(
                generator_verifier=gen_ver,
                rs_results_parsed=rs_results_for_verifier_parsed[verifier_name],
                rs_rand_results_parsed=rs_randomized_results_for_verifier_parsed[verifier_name],
                rs_results_stats=rs_results_for_verifier[verifier_name],
            )
            _plot_rejection_sampling_results_combined(
                ax=ax,
                verifier_name=verifier_name,
                model_color_map=model_color_map,
                model_line_style_map=model_line_style_map,
                **combined,
            )

        fig.suptitle("Rejection Sampling", fontsize=16, fontweight="bold", y=0.93, x=0.41)
        ax.set_title(f"(Generator: {pretty_gen_name})", fontsize=12)

        rs_max_n = max(
            rs_results_for_verifier_parsed.values(),
            key=lambda x: x["rejection_sampling_compute_mean"][-1],
        )["rejection_sampling_compute_mean"][-1]
        ax.set_xlim(0.98, rs_max_n * 1.05)

        _build_custom_legend(
            ax, generator_verifier_map, model_color_map, model_line_style_map,
            reference_ax=ax,
        )
        plt.tight_layout()
        fig.savefig(
            img_path("rejection-sampling.accuracy-vs-compute.theoretical-vs-empirical.randomized-thresholds"),
            dpi=300,
            bbox_inches="tight",
        )

    # ==================================================================
    # Plot 5: Combined analysis 3-panel  (notebook cell 40)
    # ==================================================================
    if rs_randomized_results_for_verifier_parsed:
        fig, (ax_left, ax_mid, ax_right) = plt.subplots(
            1, 3, figsize=(11, 2.5), gridspec_kw={"wspace": 0.25}
        )
        ax_right.sharey(ax_mid)

        # --- Left: ROC with AUC legend ---
        for verifier_name, gen_ver in generator_verifier_map.items():
            _plot_roc_curve(gen_ver, verifier_name, ax_left, model_color_map, model_line_style_map)
        ax_left.plot([0, 1], [0, 1], color="black", linestyle="--", alpha=0.5, label="Chance level")

        # AUC legend (matches notebook cell 40)
        roc_handles = []
        roc_labels = []
        for verifier_name, gen_ver in generator_verifier_map.items():
            auc = roc_auc_score(gen_ver.verifier_labels, gen_ver.verifier_scores)
            model_key = sanitize_name(verifier_name, omit_org=True)
            roc_handles.append(Line2D(
                [0], [0],
                color=model_color_map.get(model_key, "steelblue"),
                linestyle=model_line_style_map.get(model_key, "-"),
                linewidth=2,
            ))
            roc_labels.append(f"AUC: {auc:.2f}")
        ax_left.legend(roc_handles, roc_labels, fontsize=12, loc="lower right")
        ax_left.set_xlabel("False Positive Rate", fontweight="bold")
        ax_left.set_ylabel("True Positive Rate", fontweight="bold")
        ax_left.set_title("Verifier ROC", fontweight="bold")

        # --- Mid: RS combined ---
        rs_max_n = max(
            rs_results_for_verifier_parsed.values(),
            key=lambda x: x["rejection_sampling_compute_mean"][-1],
        )["rejection_sampling_compute_mean"][-1]

        for verifier_name in verifiers_for_combined:
            gen_ver = generator_verifier_map[verifier_name]
            combined = _combine_rejection_sampling_results(
                generator_verifier=gen_ver,
                rs_results_parsed=rs_results_for_verifier_parsed[verifier_name],
                rs_rand_results_parsed=rs_randomized_results_for_verifier_parsed[verifier_name],
                rs_results_stats=rs_results_for_verifier[verifier_name],
            )
            _plot_rejection_sampling_results_combined(
                ax=ax_mid,
                verifier_name=verifier_name,
                model_color_map=model_color_map,
                model_line_style_map=model_line_style_map,
                **combined,
            )
        ax_mid.set_xlim(0.97, rs_max_n * 1.05)
        ax_mid.set_title("Rejection Sampling", fontweight="bold")
        ax_mid.set_xlabel("Number of Generations", fontweight="bold")

        # --- Right: BoN ---
        for verifier_name in verifiers_for_combined:
            _plot_best_of_n_results(
                ax=ax_right,
                generator_verifier=generator_verifier_map[verifier_name],
                plot_predicted=True,
                verifier_name=verifier_name,
                model_color_map=model_color_map,
                model_line_style_map=model_line_style_map,
                max_n=early_stop_n_for_combined_plot,
                **bon_results_for_verifier_parsed[verifier_name],
            )
        ax_right.set_title(r"Best-of-$n$", fontweight="bold")
        ax_right.set_xlabel("Number of Generations", fontweight="bold")
        ax_right.set_ylabel("")

        # Colored x-tick labels
        _color_tick_labels(ax_mid, ax_right)

        # Custom legend on right panel
        _build_custom_legend(
            ax_right, generator_verifier_map, model_color_map, model_line_style_map,
            reference_ax=ax_right,
        )

        plt.tight_layout()
        fig.savefig(img_path("combined-analysis"), dpi=300, bbox_inches="tight")

    # ==================================================================
    # Plot 6: Aggregated per verifier  (notebook cell 41)
    # ==================================================================
    if len(verifiers_for_combined) >= 2:
        fig, (ax_left, ax_mid, ax_right) = plt.subplots(
            1, 3, figsize=(11, 2.5), gridspec_kw={"wspace": 0.25}
        )
        verifier_list = list(verifiers_for_combined)
        verifier_1, verifier_2 = verifier_list[0], verifier_list[-1]

        # --- Left: ROC ---
        for verifier_name, gen_ver in generator_verifier_map.items():
            _plot_roc_curve(gen_ver, verifier_name, ax_left, model_color_map, model_line_style_map)
        ax_left.plot([0, 1], [0, 1], color="black", linestyle="--", alpha=0.5, label="Chance level")

        # Per-verifier legend (matches notebook cell 41)
        roc_handles = []
        roc_labels = []
        for verifier_name in generator_verifier_map.keys():
            model_key = sanitize_name(verifier_name, omit_org=True)
            color = model_color_map.get(model_key, "steelblue")
            ls = model_line_style_map.get(model_key, "-")
            pretty = _get_pretty_name(verifier_name, minify=True)
            roc_handles.append(Line2D([0], [0], color=color, linestyle=ls, linewidth=2,
                                      markerfacecolor=color, markeredgecolor=color))
            roc_labels.append(pretty)
        ax_left.legend(roc_handles, roc_labels, fontsize=12, loc="lower right")
        ax_left.set_xlabel("False Positive Rate", fontweight="bold")
        ax_left.set_ylabel("True Positive Rate", fontweight="bold")
        ax_left.set_title("Verifier ROC", fontweight="bold")

        # --- Mid: verifier 1 (RS solid + BoN dashed) ---
        _plot_rejection_sampling_results_combined(
            ax=ax_mid,
            verifier_name=verifier_1,
            model_color_map=model_color_map,
            model_line_style_map=model_line_style_map,
            linestyle="-",
            **_combine_rejection_sampling_results(
                generator_verifier=generator_verifier_map[verifier_1],
                rs_results_parsed=rs_results_for_verifier_parsed[verifier_1],
                rs_rand_results_parsed=rs_randomized_results_for_verifier_parsed[verifier_1],
                rs_results_stats=rs_results_for_verifier[verifier_1],
            ),
        )
        _plot_best_of_n_results(
            ax=ax_mid,
            generator_verifier=generator_verifier_map[verifier_1],
            plot_predicted=True,
            verifier_name=verifier_1,
            model_color_map=model_color_map,
            model_line_style_map=model_line_style_map,
            max_n=early_stop_n,
            linestyle="--",
            **bon_results_for_verifier_parsed[verifier_1],
        )
        ax_mid.set_title(
            f"Verifier: {_get_pretty_name(verifier_1).replace(' ', '-')}",
            fontweight="bold",
        )
        ax_mid.set_xlabel("Number of Generations", fontweight="bold")
        ax_mid.set_ylabel("Accuracy", fontweight="bold")

        # --- Right: verifier 2 (RS solid + BoN dashed) ---
        _plot_rejection_sampling_results_combined(
            ax=ax_right,
            verifier_name=verifier_2,
            model_color_map=model_color_map,
            model_line_style_map=model_line_style_map,
            linestyle="-",
            **_combine_rejection_sampling_results(
                generator_verifier=generator_verifier_map[verifier_2],
                rs_results_parsed=rs_results_for_verifier_parsed[verifier_2],
                rs_rand_results_parsed=rs_randomized_results_for_verifier_parsed[verifier_2],
                rs_results_stats=rs_results_for_verifier[verifier_2],
            ),
        )
        _plot_best_of_n_results(
            ax=ax_right,
            generator_verifier=generator_verifier_map[verifier_2],
            plot_predicted=True,
            verifier_name=verifier_2,
            model_color_map=model_color_map,
            model_line_style_map=model_line_style_map,
            max_n=early_stop_n,
            linestyle="--",
            **bon_results_for_verifier_parsed[verifier_2],
        )
        ax_right.set_title(
            f"Verifier: {_get_pretty_name(verifier_2).replace(' ', '-')}",
            fontweight="bold",
        )
        ax_right.set_xlabel("Number of Generations", fontweight="bold")
        ax_right.set_ylabel("")

        # Method legend (RS=solid, BoN=dashed, Predicted, 95% c.i.)
        method_handles = []
        method_labels = []
        method_handles.append(Line2D([0], [0], color="black", linestyle="-", linewidth=2))
        method_labels.append("RS")
        method_handles.append(Line2D([0], [0], color="black", linestyle="--", linewidth=2))
        method_labels.append("BoN")

        handles, labels = ax_mid.get_legend_handles_labels()
        for handle, label in zip(handles, labels):
            if label == "Predicted":
                grey_handle = Line2D(
                    [0], [0], color="grey", linestyle=handle.get_linestyle(),
                    linewidth=handle.get_linewidth(), marker=handle.get_marker(),
                    markersize=handle.get_markersize())
                method_handles.append(grey_handle)
                method_labels.append(label)
                break

        error_cap = Line2D(
            [0], [0], color="grey", linewidth=0, marker="|", markersize=12,
            markerfacecolor="grey", markeredgecolor="grey")
        method_handles.append(error_cap)
        method_labels.append("95% c.i.")

        ax_right.legend(
            method_handles, method_labels,
            fontsize=12, loc="upper left",
            bbox_to_anchor=(1.05, 1), borderaxespad=0.0,
        )

        plt.tight_layout()
        fig.savefig(img_path("analysis-aggregated-per-verifier"), dpi=300, bbox_inches="tight")

    print(f"Saved plots to {output_dir}")


if __name__ == "__main__":
    main()
