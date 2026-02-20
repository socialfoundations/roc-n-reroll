"""Evaluation utilities for test-time scaling experiments."""
import json
import logging
import os
import tempfile
from datetime import datetime

from .experiment_config import ExperimentConfig
from .generator_api import BaseGenerator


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


def construct_experiment_metadata(
    model: BaseGenerator,
    cfg: ExperimentConfig,
) -> dict:
    """Construct comprehensive metadata for experiment results.

    Parameters
    ----------
    model : BaseGenerator
        The model used for evaluation.
    cfg : ExperimentConfig
        The experiment configuration.

    Returns
    -------
    dict
        Complete results dict with metrics and metadata.
    """
    # Create experiment configuration metadata
    experiment_metadata = {
        "generator_name_or_path": cfg.generator_name_or_path,
        "verifier_name_or_path": cfg.verifier_name_or_path,
        "task_name": cfg.task_name,
        "verifier_threshold": cfg.verifier_threshold,
        "verifier_strategy": cfg.verifier_strategy,
        "num_fewshot": cfg.num_fewshot,
        "chat_template": cfg.chat_template,
        "temperature": cfg.temperature,
        "seed": cfg.seed,
        "n_eval_samples": cfg.n_eval_samples,
        "experiment_hash": cfg.hash(),
        "timestamp": datetime.now().isoformat(),
    }

    # Add rejection sampling statistics
    if hasattr(model, "model_stats"):
        experiment_metadata["model_stats"] = model.model_stats

    # Combine metrics and metadata
    return experiment_metadata


def verify_gpqa(response, test_doc):
    if "The correct answer is" not in response:
        logging.warning(
            "Could not evaluate response for question: 'The correct answer is' "
            "not found in response. Falling back to finding the last brackets."
        )
        if "(" in response:
            answer_letter = "(" + response.split("(")[-1].split(")")[0] + ")"
        else:
            return 0.0
    else:
        answer_letter = response.split("The correct answer is")[-1]
    true_answer = test_doc["answer"]
    return 1.0 if true_answer in answer_letter else 0.0


default_completion = "    raise NotImplementedError\n"


def preprocess_python(code: str) -> str:
    # Remove markdown wrappers if present.
    if code.startswith("```python") and code.endswith("```"):
        code = "\n".join(code.split("\n")[1:-1])
    if code.startswith("```") and code.endswith("```"):
        code = "\n".join(code.split("\n")[1:-1])
    return code


def verify_humaneval(response, test_doc, *, evalplus_image: str | None = None):
    """Verify a HumanEval response using the evalplus container.

    Parameters
    ----------
    response : str
        The generated code response.
    test_doc : dict
        The HumanEval test document (must contain ``task_id``).
    evalplus_image : str, optional
        Path to the evalplus Singularity image.  Falls back to the
        ``EVALPLUS_IMAGE`` environment variable.
    """
    from spython.main import Client

    if evalplus_image is None:
        evalplus_image = os.environ.get("EVALPLUS_IMAGE")
    if not evalplus_image:
        raise ValueError(
            "No evalplus image path provided.  Pass evalplus_image= or set "
            "the EVALPLUS_IMAGE environment variable."
        )

    response_dicts = [
        {"task_id": "HumanEval/" + str(i), "solution": default_completion}
        for i in range(164)
    ]
    response_dicts[int(test_doc["task_id"].split("/")[-1])]["solution"] = preprocess_python(response)
    with tempfile.TemporaryDirectory() as tmp:
        samples_path = os.path.join(tmp, "samples.jsonl")

        with open(samples_path, "w", encoding="utf-8") as f:
            for obj in response_dicts:
                f.write(json.dumps(obj))
                f.write("\n")

        Client.execute(
            evalplus_image,
            [
                "evalplus.evaluate",
                "--dataset",
                "humaneval",
                "--samples",
                "/app/samples.jsonl",
                "--parallel",
                "16",
            ],
            bind=[f"{tmp}:/app"],
        )
        # Read 'tmp/samples_eval_results.json'.
        with open(os.path.join(tmp, "samples_eval_results.json"), "r", encoding="utf-8") as f:
            results = json.load(f)

        eval_result = results["eval"][test_doc["task_id"]][0]
        return float(
            eval_result["base_status"] == "pass"
            and eval_result["plus_status"] == "pass"
        )
