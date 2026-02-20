"""Base class for test-time scaling models that use generators and verifiers.
"""
import logging
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from .experiment_config import ExperimentConfig
from .generator_api import BaseGenerator
from .verifier_api import BaseVerifier

if TYPE_CHECKING:
    from lm_eval.api.task import Task
else:
    Task = Any


class TestTimeScalingModel(BaseGenerator, ABC):
    """Base class for models that use test-time scaling with generators and verifiers.

    This class provides common functionality for models that generate multiple candidate
    responses and use a verifier to select or filter them.

    Parameters
    ----------
    generator : BaseGenerator
        The generator model to use for producing candidate responses.
    verifier : BaseVerifier
        The verifier model to use for scoring candidate responses.
    """

    def __init__(self, generator: BaseGenerator, verifier: BaseVerifier):
        self.generator = generator
        self.verifier = verifier

        self._history: list[dict] = []
        self._logger = logging.getLogger(__name__)

    @classmethod
    def _create_generator_and_verifier(cls, cfg: ExperimentConfig) -> tuple[BaseGenerator, BaseVerifier]:
        """Create generator and verifier instances from a configuration object.

        This is a helper method that handles the common logic of creating generator
        and verifier instances, including the optimization of reusing the same
        model/tokenizer when they use the same model path.

        Parameters
        ----------
        cfg : ExperimentConfig
            The experiment configuration object.

        Returns
        -------
        tuple[BaseGenerator, BaseVerifier]
            A tuple containing the generator and verifier instances.
        """
        from .generator import Generator
        from .verifier import Verifier

        # Instantiate generator
        generator = Generator.from_cfg(cfg)

        # Instantiate verifier
        # > check if generator and verifier models are the same to prevent loading twice!
        if cfg.generator_name_or_path != cfg.verifier_name_or_path:
            verifier = Verifier.from_cfg(cfg)
        else:
            verifier = Verifier.from_cfg(
                cfg, model=generator.model, tokenizer=generator.tokenizer)

        return generator, verifier

    @property
    @abstractmethod
    def model_stats(self) -> dict:
        """Get statistics specific to the model type.

        Returns
        -------
        dict
            Dictionary containing model-specific statistics.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    def _add_to_history(
        self,
        input_doc: dict,
        response: str,
        verifier_score: float,
        num_generations: int,
        is_finished: bool,
    ):
        """Log information to the history.

        Parameters
        ----------
        input_doc : dict
            The input document.
        response : str
            The generated response.
        verifier_score : float
            The verifier score for the response.
        num_generations : int
            The number of generations used to produce this response.
        is_finished : bool
            Whether the generation process is finished for this input.
        """
        self._history.append({
            "input_doc": input_doc,
            "response": response,
            "verifier_score": verifier_score,
            "num_generations": num_generations,
            "is_finished": is_finished,
        })

    @property
    def final_responses_history(self) -> list[dict]:
        """Get the history of final responses.

        Returns
        -------
        list[dict]
            List of history entries where is_finished is True.
        """
        return [h for h in self._history if h["is_finished"]]

    @abstractmethod
    def generate_responses(self, input_docs: list[dict], task: Task, **kwargs) -> list[str]:
        """Generate test-time-scaled completions.

        Parameters
        ----------
        input_docs : list[dict]
            The input documents to generate responses for.
        task : Task
            The task being evaluated.
        **kwargs
            Additional keyword arguments specific to the model implementation.

        Returns
        -------
        list[str]
            List of generated test-time-scaled completions.
        """
        raise NotImplementedError("Subclasses must implement this method.")
