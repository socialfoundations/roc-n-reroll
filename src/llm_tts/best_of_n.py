"""A model that uses best-of-n sampling to generate test-time-scaled completions.
"""
from typing import TYPE_CHECKING, Any

import numpy as np
from tqdm.auto import tqdm

from .experiment_config import ExperimentConfig
from .generator_api import BaseGenerator
from .tts_api import TestTimeScalingModel
from .verifier_api import BaseVerifier

if TYPE_CHECKING:
    from lm_eval.api.task import Task
else:
    Task = Any


class BestOfNSamplingModel(TestTimeScalingModel):
    """A model that uses best-of-n sampling to generate test-time-scaled completions.

    This model generates exactly `n` candidate responses for each input and selects
    the one with the highest verifier score.

    Parameters
    ----------
    generator : BaseGenerator
        The generator model to use for producing candidate responses.
    verifier : BaseVerifier
        The verifier model to use for scoring candidate responses.
    n : int
        The number of candidate responses to generate for each input.
    """

    def __init__(
        self,
        generator: BaseGenerator,
        verifier: BaseVerifier,
        *,
        n: int,
    ):
        super().__init__(generator, verifier)
        self.n = n

    @classmethod
    def from_cfg(cls, cfg: ExperimentConfig) -> "BestOfNSamplingModel":
        """Create a BestOfNSamplingModel instance from a configuration object.

        Parameters
        ----------
        cfg : ExperimentConfig
            The experiment configuration object.

        Returns
        -------
        BestOfNSamplingModel
            A configured BestOfNSamplingModel instance.
        """
        generator, verifier = cls._create_generator_and_verifier(cfg)

        # Return model
        return cls(
            generator,
            verifier,
            n=cfg.best_of_n,
        )

    @property
    def model_stats(self) -> dict:
        """Get the best-of-n sampling statistics.

        Returns
        -------
        dict
            Dictionary containing statistics about the best-of-n sampling process.
        """
        stats = {
            "n": self.n,
            "verifier_class": self.verifier.__class__.__name__,
            "num_generations": len(self._history),
        }
        return stats

    def generate_responses(
        self,
        input_docs: list[dict],
        task: Task,
        *,
        gen_kwargs: dict = {},
        ver_kwargs: dict = {},
        show_pbar: bool = False,
    ) -> list[str]:
        """Generate test-time-scaled completions using best-of-n sampling.

        For each input document, generates exactly `n` candidate responses,
        scores them with the verifier, and returns the highest-scoring response.

        Parameters
        ----------
        input_docs : list[dict]
            The input documents to generate responses for.
        task : Task
            The task being evaluated.
        show_pbar : bool, optional
            Whether to display a progress bar if the underlying engine supports it.
        **kwargs
            Additional keyword arguments. Can include:
            - gen_kwargs : dict, keyword arguments to pass to the generator
            - ver_kwargs : dict, keyword arguments to pass to the verifier

        Returns
        -------
        list[str]
            List of generated test-time-scaled completions (one per input).
        """
        final_responses = []

        # Handle each input document sequentially
        for doc in tqdm(input_docs, desc="Generating BoN responses", disable=not show_pbar):

            # Generate n candidate responses for this input
            # NOTE: Can generate responses in parallel (batched)
            candidates = self.generator.generate_responses(
                input_docs=[doc] * self.n,
                task=task,
                show_pbar=False,
                **gen_kwargs,
            )

            # Score all candidates with the verifier
            verifier_scores = self.verifier.verify_responses(
                responses=candidates,
                questions=[doc["question"]] * len(candidates),
                task=task,
                show_pbar=False,
                **ver_kwargs,
            )

            # Select the candidate with the highest score
            best_idx = np.argmax(verifier_scores)
            selected_response = candidates[best_idx]
            selected_score = verifier_scores[best_idx]

            # Add to history
            self._add_to_history(
                input_doc=doc,
                response=selected_response,
                verifier_score=selected_score,
                num_generations=self.n,
                is_finished=True,
            )

            # Add to final responses
            final_responses.append(selected_response)

            # Log progress
            self._logger.info(
                f"Generated {self.n} candidates for input, selected response with score {selected_score:.3f}"
            )

        return final_responses
