"""Rejection sampling implementation for test-time scaling.
"""
from typing import TYPE_CHECKING, Any

import numpy as np

from .experiment_config import ExperimentConfig
from .generator_api import BaseGenerator
from .tts_api import TestTimeScalingModel
from .verifier_api import BaseVerifier

if TYPE_CHECKING:
    from lm_eval.api.task import Task
else:
    Task = Any


class RejectionSamplingModel(TestTimeScalingModel):
    """A model that uses rejection sampling to generate test-time-scaled completions.
    """

    @classmethod
    def from_cfg(cls, cfg: ExperimentConfig) -> "RejectionSamplingModel":
        """Create a RejectionSamplingModel instance from a configuration object.
        """
        generator, verifier = cls._create_generator_and_verifier(cfg)

        # Return model
        return cls(
            generator,
            verifier,
            verifier_threshold=cfg.verifier_threshold,
        )

    def __init__(
        self,
        generator: BaseGenerator,
        verifier: BaseVerifier,
        *,
        verifier_threshold: float,
    ):
        super().__init__(generator, verifier)
        self.verifier_threshold = verifier_threshold

    @property
    def model_stats(self) -> dict:
        """Get the rejection sampling statistics."""
        return {
            "verifier_threshold": self.verifier_threshold,
            "verifier_class": self.verifier.__class__.__name__,
            "total_num_generations": len(self._history),
            "num_generations_mean": np.mean([h["num_generations"] for h in self.final_responses_history]),
            "num_generations_std": np.std([h["num_generations"] for h in self.final_responses_history]),
            "num_generations_median": np.median([h["num_generations"] for h in self.final_responses_history]),
        }

    def generate_responses(
        self,
        input_docs: list[dict],
        task: Task,
        *,
        gen_kwargs: dict = {},
        ver_kwargs: dict = {},
    ) -> list[str]:
        """Generate test-time-scaled completions using rejection sampling.

        Will iteratively generate and verify responses until the verifier
        accepts a response for each input text.

        Parameters
        ----------
        input_docs : list[dict]
            The input documents to generate a response for.
        gen_kwargs : dict
            Keyword arguments to pass to the generator.
        ver_kwargs : dict
            Keyword arguments to pass to the verifier.

        Returns
        -------
        list[str]
            List of generated test-time-scaled completions.
        """

        # Initialize arrays
        final_responses: np.ndarray[str] = np.full(
            len(input_docs), None, dtype=object)
        final_scores: np.ndarray[float] = np.full(
            len(input_docs), np.nan, dtype=float)
        num_generations: np.ndarray[int] = np.zeros(len(input_docs), dtype=int)
        finished: np.ndarray[bool] = np.full(
            len(input_docs), False, dtype=bool)

        input_docs = np.array(input_docs)

        while not np.all(finished):
            # Get unanswered (unfinished) input texts
            unfinished_input_docs = input_docs[~finished]

            # Generate responses
            responses = self.generator.generate_responses(
                unfinished_input_docs,
                task=task,
                **gen_kwargs,
            )

            # Update num_generations
            num_generations[~finished] += 1

            # Verify responses
            verifier_scores = self.verifier.verify_responses(
                responses=responses,
                questions=[doc["question"] for doc in unfinished_input_docs],
                task=task,
                **ver_kwargs,
            )
            verifier_scores = np.array(verifier_scores)

            # Add responses and verifier scores to history
            is_doc_finished = verifier_scores >= self.verifier_threshold
            for i in range(len(unfinished_input_docs)):
                self._add_to_history(
                    input_doc=unfinished_input_docs[i],
                    response=responses[i],
                    verifier_score=verifier_scores[i],
                    num_generations=num_generations[~finished][i],
                    is_finished=is_doc_finished[i],
                )

            # Update final_responses
            final_responses[~finished] = responses
            final_scores[~finished] = verifier_scores

            # Update finished
            finished[~finished] = is_doc_finished

            # Log progress
            self._logger.info(
                f"Re-generating responses for {len(unfinished_input_docs)} input texts; "
                f"Found {np.sum(finished)}/{len(input_docs)} valid responses so far."
            )

        return final_responses.tolist()
