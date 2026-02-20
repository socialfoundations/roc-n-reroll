"""API for generators.
"""
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from tqdm.auto import tqdm

from .experiment_config import ExperimentConfig

if TYPE_CHECKING:
    from lm_eval.api.task import Task
else:
    Task = Any


class BaseGenerator(ABC):
    """An abstract base class for generators.
    """

    @classmethod
    @abstractmethod
    def from_cfg(cls, cfg: ExperimentConfig) -> "BaseGenerator":
        """Create a generator instance from a configuration object.

        Parameters
        ----------
        cfg : object
            Configuration object containing model parameters.

        Returns
        -------
        BaseGenerator
            A new instance of the BaseGenerator subclass.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    @abstractmethod
    def generate_responses(
        self,
        input_docs: list[dict],
        task: Task,
        *,
        show_pbar: bool = True,
        **kwargs,
    ) -> list[str]:
        """Generate responses for a list of input documents.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    def generate_responses_batched(
        self,
        input_docs: list[dict],
        task: Task,
        batch_size: int,
        *,
        show_pbar: bool = True,
        **kwargs,
    ) -> list[str]:
        """Generate responses for a list of input documents in batches.

        NOTE: This method should not be called when using vLLM engine, as vLLM
        will dynamically batch the requests automatically.

        Parameters
        ----------
        input_docs : list[dict]
            List of input documents.
        task : Task
            The task to generate responses for.
        batch_size : int
            The number of input documents to process in each batch.
        **kwargs
            Additional keyword arguments to pass to the generator or verifier
            models.

        Returns
        -------
        list[str]
            List of generated completions.
        """
        completions: list[str] = []

        # Manual batching loop with tqdm for progress display
        for start in tqdm(
            range(0, len(input_docs), batch_size),
            desc="Generating completions",
            disable=not show_pbar,
        ):
            end = start + batch_size
            batch = input_docs[start:end]
            completions.extend(
                self.generate_responses(
                    input_docs=batch,
                    task=task,
                    show_pbar=False,
                    **kwargs,
                )
            )

        return completions
