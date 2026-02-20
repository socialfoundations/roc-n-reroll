import logging
from argparse import ArgumentParser, Namespace
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from .llm_utils import get_model_folder_path
from .utils import hash_dict, sanitize_name

DEFAULT_RESULTS_DIR = Path(__file__).parent.parent / "results"
DEFAULT_SEED = 42
DEFAULT_NUM_FEWSHOT = 5
DEFAULT_TEMPERATURE = 1.0
DEFAULT_N_VERIFIER_VOTES = 1
DEFAULT_ENABLE_THINKING = False


@dataclass(frozen=True)
class ExperimentConfig:

    # Experiment settings
    generator_name_or_path: str
    verifier_name_or_path: str
    task_name: str
    verifier_threshold: float
    results_dir: Path = DEFAULT_RESULTS_DIR
    seed: int = DEFAULT_SEED

    # Generator settings
    num_fewshot: int = DEFAULT_NUM_FEWSHOT
    chat_template: bool = True
    enable_thinking: bool = DEFAULT_ENABLE_THINKING

    # Verifier settings
    verifier_strategy: Literal["scoring", "logodds",
                               "sampling", "scoring_harsh"] = "scoring"
    n_verifier_votes: int = DEFAULT_N_VERIFIER_VOTES

    # LLM inference settings
    temperature: float = DEFAULT_TEMPERATURE

    # LLM prompt/model limits
    max_model_len: int | None = None
    max_tokens: int = 5000

    # Other
    n_eval_samples: int | None = None
    best_of_n: int | None = None

    # Specific to specific tasks
    num_responses_per_question: int | None = None
    generations_path: Path | None = None

    @classmethod
    def from_args(cls, args: Namespace) -> "ExperimentConfig":

        if hasattr(args, "chat_template") and not getattr(args, "chat_template"):
            logging.warning(
                "--chat-template is not enabled. This is not recommended for chat models."
            )

        # Check if generator and verifier are the same model
        def parse_model_name_or_path(model_name_or_path: str | None) -> str | None:
            if args.models_dir is not None and model_name_or_path is not None:
                return get_model_folder_path(model_name_or_path, args.models_dir)
            else:
                return model_name_or_path

        return cls(
            generator_name_or_path=parse_model_name_or_path(args.generator),
            verifier_name_or_path=parse_model_name_or_path(args.verifier),
            verifier_strategy=args.verifier_strategy,
            n_verifier_votes=args.n_verifier_votes,
            task_name=args.task,
            verifier_threshold=args.threshold,
            num_fewshot=args.num_fewshot,
            chat_template=args.chat_template,
            enable_thinking=getattr(args, "enable_thinking", DEFAULT_ENABLE_THINKING),
            temperature=args.temperature,
            max_model_len=getattr(args, "max_model_len", None),
            max_tokens=getattr(args, "max_tokens", 5000),
            results_dir=args.results_dir,
            seed=args.seed,
            n_eval_samples=getattr(args, "n_eval_samples", None),
            best_of_n=getattr(args, "best_of_n", None),
            num_responses_per_question=getattr(
                args, "num_responses_per_question", None),
            generations_path=getattr(args, "generations_path", None),
        )

    def get(self, attribute: str, default: Any = None) -> Any:
        return asdict(self).get(attribute, default)

    def hash(self) -> str:
        return hash_dict(asdict(self))

    def get_results_file_prefix(self) -> str:
        gen = sanitize_name(
            Path(self.generator_name_or_path).name, omit_org=True)
        ver = sanitize_name(
            Path(self.verifier_name_or_path).name, omit_org=True)
        return f"experiment_{gen}_{ver}_{self.hash()}"

    def get_results_file_path(self, file_type: str) -> Path:
        return (
            self.results_dir
            / f"{self.get_results_file_prefix()}"
        ).with_suffix(f".{file_type}")


def setup_experiment_arg_parser() -> ArgumentParser:
    """Create a command line argument parser for rejection sampling TTS experiments."""

    parser = ArgumentParser(description="Rejection sampling TTS experiment")

    # Mandatory arguments
    parser.add_argument(
        "--generator", "--generator-name", "--generator-path",
        type=str,
        required=True,
        help="Name of the model to use for generation"
    )

    parser.add_argument(
        "--verifier", "--verifier-name", "--verifier-path",
        type=str,
        required=True,
        help="Name of the model to use for verifying"
    )

    parser.add_argument(
        "--task", "--task-name",
        type=str,
        required=True,
        help="Name of the lm-eval task to evaluate on",
    )

    parser.add_argument(
        "--threshold", "--verifier-threshold",
        type=float,
        required=True,
        help="Verifier threshold used for rejection sampling",
    )

    parser.add_argument(
        "--verifier-strategy",
        type=str,
        choices=["scoring", "logodds", "sampling", "scoring_harsh", "code"],
        default="scoring",
        help="Strategy to use for verifying responses (default: scoring)",
    )

    parser.add_argument(
        "--n-verifier-votes",
        type=int,
        default=DEFAULT_N_VERIFIER_VOTES,
        help=f"Number of verification traces to average over (default: {DEFAULT_N_VERIFIER_VOTES})"
    )

    parser.add_argument(
        "--num-fewshot",
        type=int,
        default=DEFAULT_NUM_FEWSHOT,
        help=f"Number of fewshot examples to use for the generator (default: {DEFAULT_NUM_FEWSHOT})"
    )

    parser.add_argument(
        "--chat-template",
        action="store_true",
        help="Use chat template for the generator"
    )

    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Enable thinking mode (e.g., Qwen3 <think> tokens) when supported by the tokenizer/model"
    )

    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help=f"Path to save results (default: {DEFAULT_RESULTS_DIR.as_posix()})"
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help=f"Temperature for generator and verifier LLM completions (default: {DEFAULT_TEMPERATURE})"
    )

    parser.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        help="Maximum model context length for vLLM engine (overrides default if provided)"
    )

    parser.add_argument(
        "--max-tokens",
        type=int,
        default=5000,
        help="Maximum number of new tokens to generate per completion"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed for reproducibility (default: {DEFAULT_SEED})"
    )

    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Path to the directory containing the models"
    )

    parser.add_argument(
        "--n-eval-samples", "--n-eval",
        type=int,
        default=None,
        help="Number of samples to evaluate on (default: all)"
    )

    return parser
