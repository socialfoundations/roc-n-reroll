"""Mock implementations of Generator and Verifier for testing and experimentation.

This module provides a unified MockGeneratorVerifier class that combines both generation
and verification functionality, ensuring that indices stay in sync for proper experimentation.
"""
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .experiment_config import ExperimentConfig
from .generator_api import BaseGenerator
from .verifier_api import BaseVerifier

if TYPE_CHECKING:
    from lm_eval.api.task import Task
else:
    Task = Any


class MockGeneratorVerifier(BaseGenerator, BaseVerifier):
    """A mock generator and verifier that returns precomputed generations and scores.

    This class combines both generation and verification functionality, cycling through
    precomputed generations and verification scores in sequence while keeping indices
    in sync. This is useful for testing rejection sampling logic without running actual LLMs.

    Parameters
    ----------
    generations : list[str]
        List of precomputed generation strings to return in sequence.
    verifier_scores : list[float]
        List of precomputed verification scores to return in sequence.
        Scores should be in the range [0, 1].
    test_docs : list[dict]
        List of test documents used to generate responses.
        If provided, will check if requested generations correspond to the test
        document used to generate the responses.
    verifier_labels : list[bool]
        List of precomputed verifier labels to return in sequence.
        Labels should be in the range [0, 1].
    details : dict
        Dictionary of additional details to return in sequence; e.g., generator
        name, verifier name, json file path, etc.
    """

    def __init__(
        self,
        generations: list[str],
        verifier_scores: list[float],
        *,
        test_docs: list[dict] = None,
        verifier_labels: list[float] = None,
        details: dict = {},
    ):
        self.generations: np.ndarray = np.array(generations, dtype=np.object_)
        self.verifier_scores: np.ndarray = np.array(
            verifier_scores, dtype=np.float32)

        # Optional attributes - handle None values properly
        self.test_docs: np.ndarray | None = (
            np.array(test_docs, dtype=np.object_) if test_docs is not None else None
        )
        self.verifier_labels: np.ndarray | None = (
            np.array(verifier_labels,
                     dtype=np.float32) if verifier_labels is not None else None
        )
        self.details: dict = details

        self._generation_index: int = 0
        self._score_index: int = 0
        self._logger: logging.Logger = logging.getLogger(__name__)

    def shuffle(self, seed: int) -> "MockGeneratorVerifier":
        """Shuffle the generations and verifier scores."""
        # Only allowed if generation/score indices are set to 0
        if self._generation_index != 0 or self._score_index != 0:
            raise ValueError(
                "Shuffle is only allowed if generation/score indices are set to 0. "
                "Must call reset() before shuffling.")

        # Get shuffled indices
        rng = np.random.default_rng(seed)
        indices = rng.permutation(len(self.generations))

        # Get generations/verifier scores in shuffled order
        self.generations = self.generations[indices]
        self.verifier_scores = self.verifier_scores[indices]

        # Get test docs in shuffled order (if available)
        if self.test_docs is not None:
            self.test_docs = self.test_docs[indices]

        # Get verifier labels in shuffled order (if available)
        if self.verifier_labels is not None:
            self.verifier_labels = self.verifier_labels[indices]

        self._logger.info(
            f"Shuffled generations/verifier scores/test docs/verifier labels with seed {seed}")
        return self

    @classmethod
    def from_json(cls, json_path: Path, seed: int = 42) -> "MockGeneratorVerifier":
        """Create a MockGeneratorVerifier from a JSON file."""
        # Load precomputed data
        responses, scores, labels, test_doc_or_docs, other_details = cls.load_precomputed_data(
            json_path)

        # Check if using the same test doc for all generations or different test docs
        if isinstance(test_doc_or_docs, dict):
            test_doc_or_docs = [test_doc_or_docs] * len(responses)
        assert isinstance(test_doc_or_docs, list) and len(
            test_doc_or_docs) == len(responses)

        return cls(
            generations=responses,
            verifier_scores=scores,
            test_docs=test_doc_or_docs,
            verifier_labels=labels,
            details=other_details,
        ).shuffle(seed)

    @classmethod
    def load_precomputed_data(cls, json_file_path: str) -> tuple:
        """Load precomputed generations and verifier scores from a JSON file.

        Parameters
        ----------
        json_file_path : str
            Path to the JSON file containing precomputed data.

        Returns
        -------
        tuple
            (responses, scores, test_doc, other_details) where:
            - responses: list of generated response strings
            - scores: list of verification scores
            - labels: list of verifier labels (whether generation is correct)
            - test_doc_or_docs: list of test documents with question and answer,
              or a single test document if all generations use the same test document
            - other_details: other details from the JSON file
        """
        with open(json_file_path, "r") as f:
            data = json.load(f)

        # Main attributes
        responses = data.pop("responses")
        verifier_scores = data.pop("verifier_scores")
        verifier_labels = data.pop("verifier_labels")
        test_doc_or_docs = data.pop("test_doc")

        # Any other details
        other_details = data
        other_details["json_path"] = json_file_path

        print(
            f"Loaded {len(responses)} responses and {len(verifier_scores)} scores from {json_file_path}")

        return (
            responses,
            verifier_scores,
            verifier_labels,
            test_doc_or_docs,
            other_details,
        )

    @property
    def generation_index(self) -> int:
        """Get the current generation index."""
        return self._generation_index

    @property
    def score_index(self) -> int:
        """Get the current score index."""
        return self._score_index

    @property
    def verifier_name(self) -> str:
        """Get the name of the verifier."""
        return self.details.get("verifier").get("name")

    @property
    def generator_name(self) -> str:
        """Get the name of the generator."""
        return self.details.get("generator", {}).get("name")

    @property
    def task_name(self) -> str:
        """Get the name of the task."""
        return self.details.get("task_name")

    @classmethod
    def from_cfg(cls, cfg: ExperimentConfig) -> "MockGeneratorVerifier":
        """Not implemented for mock - use direct instantiation instead."""
        raise NotImplementedError(
            "Use direct instantiation for MockGeneratorVerifier")

    def _check_equal_test_docs(self, input_docs: list[dict], expected_docs: list[dict]) -> bool:
        """Check if input_docs match the corresponding test_docs."""
        if len(input_docs) != len(expected_docs):
            return False

        for input_doc, expected_doc in zip(input_docs, expected_docs):
            # Compare provided test doc vs expected test doc
            # > Currently checks if question is the same
            if input_doc["question"] != expected_doc["question"]:
                return False

        return True

    def _check_equal_responses(self, responses: list[str], expected_responses: list[str]) -> bool:
        """Check if responses match the corresponding expected responses."""
        if len(responses) != len(expected_responses):
            return False

        for response, expected_response in zip(responses, expected_responses):
            if response != expected_response:
                return False

        return True

    def generate_responses(
        self,
        input_docs: list[dict],
        task: Task,
        *,
        check_input_docs: bool = True,
        **kwargs,
    ) -> list[str]:
        """Return the next batch of precomputed generations.

        Parameters
        ----------
        input_docs : list[dict]
            Input documents (only used to determine batch size).
        task : Task
            Task object (not used in mock).
        **kwargs
            Additional arguments (not used in mock).

        Returns
        -------
        list[str]
            Next batch of precomputed generations.

        Raises
        ------
        RuntimeError
            If there are not enough precomputed generations remaining.
        ValueError
            If input_docs don't match the corresponding test_docs for the
            generations (when check_input_docs=True).
        """
        num_requested = len(input_docs)
        if self._generation_index + num_requested > len(self.generations):
            raise RuntimeError(
                f"Not enough precomputed generations. Requested {num_requested} more, "
                f"but only {len(self.generations) - self._generation_index} remain."
            )

        # Validate that input_docs match the corresponding test_docs if available
        if check_input_docs and self.test_docs is not None:
            expected_docs = self.test_docs[self._generation_index:
                                           self._generation_index + num_requested]
            if not self._check_equal_test_docs(input_docs, expected_docs):
                raise ValueError(
                    "Input documents do not match the expected test documents for the generations.")
        elif check_input_docs and self.test_docs is None:
            raise ValueError(
                "No test documents provided to check input documents.")

        responses = self.generations[self._generation_index:
                                     self._generation_index + num_requested]
        self._generation_index += num_requested
        return responses.tolist()

    def verify_responses(
        self,
        responses: list[str],
        questions: list[str] | str,
        task: Task,
        *,
        check_responses: bool = True,
        **kwargs,
    ) -> list[float]:
        """Return the next batch of precomputed verification scores.

        Parameters
        ----------
        responses : list[str]
            Generated responses that should match previously generated responses.
        questions : list[str] | str
            Questions (not used in mock).
        task : Task
            Task object (not used in mock).
        check_responses : bool, default=True
            Whether to verify that responses match the expected precomputed generations.
        **kwargs
            Additional arguments (not used in mock).

        Returns
        -------
        list[float]
            Next batch of precomputed verification scores.

        Raises
        ------
        RuntimeError
            If there are not enough precomputed scores remaining or if responses
            don't match the expected precomputed generations (when check_responses=True).
        ValueError
            If responses don't match the expected precomputed generations
            (when check_responses=True).
        """
        num_requested = len(responses)
        if self._score_index + num_requested > len(self.verifier_scores):
            raise RuntimeError(
                f"Not enough precomputed scores. Requested {num_requested} more, "
                f"but only {len(self.verifier_scores) - self._score_index} remain."
            )

        # Check that the provided responses match the expected precomputed generations
        expected_responses = self.generations[self._score_index:self._score_index + num_requested]
        if check_responses and not self._check_equal_responses(responses, expected_responses):
            raise ValueError(
                f"Provided responses do not match the expected precomputed generations "
                f"at score_index {self._score_index}."
            )

        scores = self.verifier_scores[self._score_index:
                                      self._score_index + num_requested]
        self._score_index += num_requested
        return scores.tolist()

    def reset(self):
        """Reset sample index to start from the beginning."""
        self._generation_index = 0
        self._score_index = 0
