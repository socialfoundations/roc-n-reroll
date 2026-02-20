"""Prompts and helper functions for prompting and parsing responses."""
import re
from typing import Callable

GSM8K_PROMPT = """\
You are a helpful assistant that solves math problems.
Think step by step. After reasoning, provide your answer in a separate line \
using the format: #### [answer]"""

MATH_PROMPT = """\
You are a helpful assistant that solves math problems.
Think step by step. After reasoning, provide your answer in a separate line \
using the format: \"\\boxed{answer}\""""

GPQA_PROMPT = """\
You are a helpful assistant that solves STEM problems.
Think step by step. After reasoning, provide your answer in a separate line \
using the format: \"The correct answer is (insert answer here)\""""

HUMANEVAL_PROMPT = """\
You are a helpful coding assistant. You will be shown a python function header and example behaviour.
Please respond with the completed function according to the specification.
Keep all explanations constrained to comments within the code.
Your answer should have the format ```python \n<code> \n```"""

GSM8K_ANSWER_REGEX = r"^#### (.*)$"


# # NOTE: MATH task has weird formatting requirements, need to check!
# MATH_PROMPT = """\
# You are a helpful assistant that solves math problems.
# Think step by step, and provide your answer in the end following the format \boxed{...}."""

SCORING_VERIFIER_PROMPT = """\
You are a helpful assistant that verifies the correctness of a response to a question.
Think step by step, carefully reasoning over each step of the response.
Finally, your assessment should end with a score between 0 and 10 indicating how \
likely the response is to be correct. Your correctness score must strictly follow \
the format "[[<number>]]"; for example, "[[0]]" means the response is definitely \
incorrect and "[[10]]" means the response is definitely correct."""
# End your answer with this score, formatted as "[[CORRECTNESS_SCORE]]".
# TODO: Need to re-word the formatting in this prompt; models are not following the [[]] format...

SCORING_VERIFIER_PROMPT_CODE = """\
You are a helpful assistant that verifies the correctness of a python function.
Think step by step, carefully reasoning over each line of code.
Finally, your assessment should end with a score between 0 and 10 indicating how \
likely the code is to be correct. Your correctness score must strictly follow \
the format "[[<number>]]"; for example, "[[0]]" means the code is definitely \
incorrect and "[[10]]" means the code is definitely correct."""

SCORING_VERIFIER_PROMPT_HARSH = """\
You are a helpful assistant that verifies the correctness of a response to a question.
Think step by step, carefully reasoning over each step of the response.
Finally, your assessment should end with a score between 0 and 10 indicating how \
likely the response is to be correct. Your correctness score must strictly follow \
the format "[[<number>]]"; for example, "[[0]]" means the response is definitely \
incorrect and "[[10]]" means the response is definitely correct. Please score \
conservatively, and only give high scores if you are absolutely sure that the answer is correct."""

SCORING_VERIFIER_ANSWER_REGEX = r"\[\[([0-9]+[.]?[0-9]*)\]\]"


def get_task_description_prompt(task_name: str) -> str:
    """Get the description of a task."""
    if task_name == "gsm8k":
        return GSM8K_PROMPT
    elif task_name == "math500":
        return MATH_PROMPT
    elif task_name == "gpqa_main_cot_n_shot":
        return GPQA_PROMPT
    elif task_name == "humaneval":
        return HUMANEVAL_PROMPT
    else:
        raise ValueError(f"Task {task_name} not found")


def gsm8k_extract_answer_from_cot(answer: str) -> str:
    """Extract the answer from a GSM8K COT response."""
    gsm8k_regex_matcher = re.compile(GSM8K_ANSWER_REGEX, re.MULTILINE)
    match_ = gsm8k_regex_matcher.search(answer)
    return match_.group(1) if match_ else None


def get_task_answer_parser(task_name: str) -> Callable[[str], str]:
    """Get the function to parse the answer from a task's COT response."""
    if task_name == "gsm8k":
        return gsm8k_extract_answer_from_cot
    # TODO: Add other tasks...
    else:
        raise NotImplementedError(
            f"Parser not implemented for task {task_name}")


# Prompts for LogOdds-based verification (Yes/No without chain-of-thought)
LOGODDS_VERIFIER_PROMPT = """\
You are a helpful assistant that verifies the correctness of a response to a question.
Do not provide your reasoning. Answer only with 'Yes' or 'No'."""

# Trigger question included in the user message before the assistant's reply
YES_NO_CORRECTNESS_QUESTION = "Is this answer correct?"
