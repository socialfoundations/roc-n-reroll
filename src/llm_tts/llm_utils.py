"""Common functions to use with transformer LLMs."""
import logging
import re
from pathlib import Path


def _import_torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "torch is required for model loading. Install requirements/main.txt for runtime dependencies."
        ) from exc
    return torch


def _import_auto_tokenizer():
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "transformers is required for model loading. Install requirements/main.txt for runtime dependencies."
        ) from exc
    return AutoTokenizer


def _import_vllm_llm():
    try:
        from vllm import LLM
    except ImportError as exc:
        raise ImportError(
            "vllm is required for model loading. Install requirements/main.txt for runtime dependencies."
        ) from exc
    return LLM


# Tokens used to indicate the start and end of the thinking process
# (for Qwen3 models)
THINK_TOKEN = "<think>"
END_OF_THINK_TOKEN = "</think>"


def check_tokenizer_supports_think_token(tokenizer) -> bool:
    try:
        if hasattr(tokenizer, "get_vocab") and callable(tokenizer.get_vocab):
            return THINK_TOKEN in tokenizer.get_vocab()
    except Exception:
        logging.warning("Failed to check if model supports thinking; assuming it does not.")
    return False


def get_model_folder_path(model_name: str, root_dir: str | Path) -> str:
    """Returns the folder where the model is saved."""
    folder_name = model_name.replace("/", "--")
    return (Path(root_dir) / folder_name).resolve().as_posix()


def add_pad_token(tokenizer):
    """Add a pad token to the model and tokenizer if it doesn't already exist.

    Here we're using the end-of-sentence token as the pad token. Both the model
    weights and tokenizer vocabulary are untouched.

    Another possible way would be to add a new token `[PAD]` to the tokenizer
    and update the tokenizer vocabulary and model weight embeddings accordingly.
    The embedding for the new pad token would be the average of all other
    embeddings.
    """
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'pad_token': tokenizer.eos_token})


def is_bf16_compatible() -> bool:
    """Checks if the current environment is bfloat16 compatible."""
    torch = _import_torch()
    return torch.cuda.is_available() and torch.cuda.is_bf16_supported()


def _select_vllm_dtype() -> str:
    """Return vLLM dtype string based on hardware support."""
    return "bfloat16" if is_bf16_compatible() else "float16"


def load_model_tokenizer(model_name_or_path: str | Path, **kwargs):
    """Load a vLLM model engine and a HF tokenizer.

    Returns a tuple (LLM, AutoTokenizer).
    """
    logging.info(f"Loading model '{model_name_or_path}' with vLLM")

    # Load tokenizer from disk for prompt building and chat templates
    AutoTokenizer = _import_auto_tokenizer()
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        trust_remote_code=True,
        use_fast=True,
    )
    tokenizer.padding_side = "left"  # Set padding to left side for causal models

    # Add pad token to the tokenizer if it doesn't already exist
    add_pad_token(tokenizer)

    # Initialize vLLM engine. Use all visible GPUs by default (tensor parallelism).
    torch = _import_torch()
    LLM = _import_vllm_llm()
    num_gpus = max(1, torch.cuda.device_count())
    vllm_kwargs = dict(
        model=str(model_name_or_path),
        gpu_memory_utilization=0.9,           # reserve less VRAM for KV cache
        tensor_parallel_size=num_gpus,
        max_model_len=15000,
        dtype=_select_vllm_dtype(),
    )

    # Other params like `max_model_len` are passed directly from `kwargs` on to vLLM
    vllm_kwargs.update(kwargs)

    model = LLM(**vllm_kwargs)

    logging.info(
        f"Initialized vLLM with tensor_parallel_size={vllm_kwargs['tensor_parallel_size']} "
        f"and dtype={vllm_kwargs['dtype']}"
    )

    return model, tokenizer


def cleanup_llm_response(response: str) -> str:
    """Clean up and normalize a raw LLM response.

    Removes an initial "assistant" role prefix, strips whitespace, and handles
    Qwen-style thinking markers by either extracting the thought content when
    both markers are well-formed or, in edge cases (missing/misordered markers),
    by dropping the marker tokens without altering the surrounding text.

    Parameters
    ----------
    response : str
        Raw response text returned by the LLM.

    Returns
    -------
    str
        Cleaned response with any thinking markers and leading "assistant"
        prefix removed, and without trailing/leading whitespace.
    """
    def _find_substr_idx(substr: str, text: str) -> int:
        try:
            return text.index(substr)
        except ValueError:
            return -1

    start_of_thinking_idx = _find_substr_idx(THINK_TOKEN, response)
    end_of_thinking_idx = _find_substr_idx(END_OF_THINK_TOKEN, response)

    cleaned = response

    # Well-formed thinking block: extract thought and move it to the top.
    if start_of_thinking_idx >= 0 and end_of_thinking_idx >= 0 and start_of_thinking_idx < end_of_thinking_idx:
        thinking_response = cleaned[
            start_of_thinking_idx + len(THINK_TOKEN): end_of_thinking_idx
        ].strip()
        remaining_response = cleaned[
            end_of_thinking_idx + len(END_OF_THINK_TOKEN):
        ].strip()
        cleaned = f"Answer:\n{thinking_response}\n\n{remaining_response}".strip()

    # Ill-formed thinking block: only one marker present.
    elif (start_of_thinking_idx >= 0) ^ (end_of_thinking_idx >= 0):     # XOR
        which_marker_present = THINK_TOKEN if start_of_thinking_idx >= 0 else END_OF_THINK_TOKEN
        which_marker_missing = THINK_TOKEN if start_of_thinking_idx < 0 else END_OF_THINK_TOKEN
        logging.warning(
            f"Detected '{which_marker_present}' without matching '{which_marker_missing}' in LLM response; "
            "stripping markers and preserving text."
        )

    # Ill-formed thinking block: misordered markers.
    elif start_of_thinking_idx >= 0 and end_of_thinking_idx >= 0 and start_of_thinking_idx > end_of_thinking_idx:
        logging.warning(
            "Detected misordered thinking markers ('</think>' before '<think>'); "
            "stripping markers and preserving text."
        )

    # Remove any lingering think markers regardless of branch
    if THINK_TOKEN in cleaned or END_OF_THINK_TOKEN in cleaned:
        cleaned = cleaned.replace(THINK_TOKEN, "")
        cleaned = cleaned.replace(END_OF_THINK_TOKEN, "").strip()

    # Remove leading "assistant" prefix if present
    assistant_prefix_pattern = re.compile(
        r"^\s*(?i:assistant)\s*:?\s*", re.UNICODE
    )
    cleaned = assistant_prefix_pattern.sub("", cleaned.strip(), count=1).strip()

    return cleaned
