"""API for verifiers.
"""
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np
from tqdm.auto import tqdm

from .experiment_config import ExperimentConfig

if TYPE_CHECKING:
    from lm_eval.api.task import Task
else:
    Task = Any


class BaseVerifier(ABC):

    @classmethod
    @abstractmethod
    def from_cfg(cls, cfg: ExperimentConfig, **kwargs) -> "BaseVerifier":
        """Create a Verifier instance from a configuration object.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    @abstractmethod
    def verify_responses(
        self,
        responses: list[str],
        questions: list[str] | str,
        task: Task,
        *,
        show_pbar: bool = True,
        **kwargs,
    ) -> list[float]:
        """Verify the responses and output correctness scores in [0,1].

        In the scoring strategy, the verifier model is invoked once for each input-response pair,
        and its output is parsed to extract a numerical score indicating the likelihood of correctness.

        Parameters
        ----------
        responses : list[str]
            The responses to verify.
        questions : list[str] | str
            The questions to verify the responses for. If a single question is provided,
            it will be repeated for each response.
        task : Task
            The task context for verification.
        show_pbar : bool, optional
            Whether to display a progress bar if the underlying engine supports it.
        kwargs : dict
            Additional keyword arguments to pass to the verifier model's generate method.

        Returns
        -------
        list[float]
            A list of scores in [0,1] indicating the likelihood of correctness for each response.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    def verify_responses_batched(
        self,
        responses: list[str],
        questions: list[str] | str,
        task: Task,
        *,
        batch_size: int,
        show_pbar: bool = True,
    ) -> list[float]:
        """Verify responses using a verifier in batches.

        Parameters
        ----------
        responses : list[str]
            The responses to verify.
        questions : list[str] | str
            The question(s) to verify the responses on. If a single question is
            provided, it will be repeated for each response.
        task : Task
            The task to verify the responses on.
        batch_size : int
            The batch size to use for verification.

        Returns
        -------
        list[float]
            The verifier score for the responses.
        """
        # If a single question is provided, repeat it for each response
        if isinstance(questions, str):
            questions = [questions] * len(responses)
        elif len(questions) != len(responses):
            raise ValueError(
                f"Expected either a single question or a list of questions with the same length as "
                f"the number of responses. Got {len(questions)} questions and {len(responses)} responses."
            )

        # Verify responses in batches
        verifier_scores = []
        for i in tqdm(
            range(0, len(responses), batch_size),
            desc="Verifying responses",
            disable=not show_pbar,
        ):
            batch_responses = responses[i: i + batch_size]
            batch_questions = questions[i: i + batch_size]

            batch_scores = self.verify_responses(
                responses=batch_responses,
                questions=batch_questions,
                task=task,
                show_pbar=False,
            )
            verifier_scores.extend(
                batch_scores.tolist()
                if isinstance(batch_scores, np.ndarray)
                else batch_scores)

        return verifier_scores
