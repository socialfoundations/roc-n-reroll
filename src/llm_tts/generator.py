import logging
import random

import numpy as np
from lm_eval.tasks import Task
from vllm import SamplingParams

from .experiment_config import ExperimentConfig
from .generator_api import BaseGenerator
from .prompting import get_task_description_prompt
from .llm_utils import (
    cleanup_llm_response,
    load_model_tokenizer,
    check_tokenizer_supports_think_token,
)


class Generator(BaseGenerator):
    """An LLM-based generator that can be used to generate responses to a given task.

    Parameters
    ----------
    model : object
        The vLLM engine to use for generation.
    tokenizer : object
        The tokenizer to use for prompt construction.
    task_name : str
        Name of the lm-eval task this generator is used for.
    temperature : float, optional
        Softmax temperature for sampling. Default is 1.0.
    num_fewshot : int, optional
        Number of few-shot examples to include in prompts. Default is 5.
    apply_chat_template : bool, optional
        Whether to format prompts using the tokenizer's chat template. Default is True.
    seed : int, optional
        Random seed for reproducibility. Default is 42.
    max_tokens : int, optional
        Maximum number of new tokens to generate per completion. Default is 5000.
    """

    def __init__(
        self,
        model,
        tokenizer,
        *,
        task_name: str,
        temperature: float = 1.0,
        num_fewshot: int = 5,
        apply_chat_template: bool = True,
        enable_thinking: bool = False,
        seed: int = 42,
        max_tokens: int = 5000,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.task_name = task_name
        self.temperature = temperature
        self.num_fewshot = num_fewshot
        self.apply_chat_template = apply_chat_template
        self.enable_thinking = bool(enable_thinking)
        self.seed = seed
        self.max_tokens = int(max_tokens)

        # Get system prompt
        self.system_prompt = get_task_description_prompt(task_name)

        # Set random seed
        self.rng = random.Random(seed)

        self.logger = logging.getLogger(self.__class__.__name__)
        self.logger.info(
            f"Generator initialized with params: {self.generation_kwargs}")

    @classmethod
    def from_cfg(cls, cfg: ExperimentConfig) -> "Generator":
        """Create a Generator instance from a configuration object.
        """
        # Instantiate generator
        loader_kwargs = {}
        if cfg.max_model_len is not None:
            loader_kwargs["max_model_len"] = int(cfg.max_model_len)
        model, tokenizer = load_model_tokenizer(cfg.generator_name_or_path, **loader_kwargs)

        return cls(
            model, tokenizer,
            task_name=cfg.task_name,
            temperature=cfg.temperature,
            num_fewshot=cfg.num_fewshot,
            apply_chat_template=cfg.chat_template,
            enable_thinking=cfg.enable_thinking,
            seed=cfg.seed,
            max_tokens=cfg.max_tokens,
        )

    @property
    def generation_kwargs(self) -> dict:
        return {
            "temperature": self.temperature,
            "n": 1,         # num_return_sequences in HF transformers
            "max_tokens": self.max_tokens,      # Max output tokens
            "seed": self.seed,
        }

    @property
    def supports_think_token(self) -> bool:
        """Holistic check to see if the model supports thinking."""
        if hasattr(self, "_supports_think_token"):
            return self._supports_think_token

        self._supports_think_token = check_tokenizer_supports_think_token(self.tokenizer)
        return self._supports_think_token

    @property
    def use_thinking(self) -> bool:
        """Return True if thinking is both enabled by flag and supported by tokenizer."""
        return bool(self.enable_thinking and self.supports_think_token)

    def _encode_with_chat_template(
        self,
        input_doc: dict,
        task: Task,
        num_fewshot: int,
    ) -> str:
        """Encode the input document into a string WITH a chat template."""
        conversation: list[dict] = []
        if self.system_prompt:
            conversation = [
                {"role": "system", "content": self.system_prompt}
            ]
        if num_fewshot > 0:
            # Add fewshot examples
            for fewshot_example in task.fewshot_examples(num_fewshot, self.rng):
                if "question" in fewshot_example.keys():
                    q_key = "question"
                elif "problem" in fewshot_example.keys():
                    q_key = "problem"
                elif "Question" in fewshot_example.keys():
                    q_key = "Question"

                if "solution" in fewshot_example.keys():
                    a_key = "solution"
                if "answer" in fewshot_example.keys():
                    a_key = "answer"

                if "Explanation" not in fewshot_example.keys():
                    conversation.append({
                            "role": "user",
                            "content": f"Question: {fewshot_example[q_key]}",
                        })
                    conversation.append({
                        "role": "assistant",
                        "content": f"Answer: {fewshot_example[a_key]}",
                    })
                else:

                    letters = ['A', 'B', 'C', 'D']
                    choices = fewshot_example["choices"]
                    q_text = f"Question: {fewshot_example[q_key]}"
                    for letter, choice in zip(letters, choices):
                        q_text += "\n" + f"({letter}) " + choice

                    conversation.append({
                            "role": "user",
                            "content": q_text,
                        })

                    a_text = (
                        "Answer: "
                        + fewshot_example["Explanation"]
                        + "\n"
                        + "The correct answer is "
                        + fewshot_example["answer"]
                    )

                    conversation.append({
                        "role": "assistant",
                        "content": a_text,
                    })

        # Finally, add the task question as a user message
        if "question" in input_doc.keys():
            conversation.append({
                "role": "user",
                "content": f"Question: {input_doc['question']}",
            })

        elif "Question" in input_doc.keys():
            letters = ['A', 'B', 'C', 'D']
            choices = input_doc["choices"]
            q_text = f"Question: {input_doc['Question']}"
            for letter, choice in zip(letters, choices):
                q_text += "\n" + f"({letter}) " + choice

            conversation.append({
                    "role": "user",
                    "content": q_text,
                })
        elif "problem" in input_doc.keys():
            conversation.append({
                "role": "user",
                "content": f"Question: {input_doc['problem']}",
            })

        elif "prompt" in input_doc.keys():
            conversation.append({
                "role": "user",
                "content": f"Task: {input_doc['prompt']}",
            })

        # Apply prompt template.
        # > add_generation_prompt=True will add the tokens to signal the start
        # > of the assistant's turn.
        encoded_prompt = self.tokenizer.apply_chat_template(
            conversation=conversation,  # Conversation now ends with the user's message
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.use_thinking,
        )
        # Append the desired prefix for the assistant's response unless model uses THINK_TOKEN
        if not self.use_thinking:
            if not task.task_name == "humaneval":
                encoded_prompt = encoded_prompt + "Answer:"
            else:
                encoded_prompt = encoded_prompt + "Here is the correct implementation of the code exercise:\n"

        return encoded_prompt

    def _encode_without_chat_template(
        self,
        input_doc: dict,
        task: Task,
        num_fewshot: int,
    ) -> str:
        """Encode the input document into a string WITHOUT a chat template."""
        raise NotImplementedError("Currently cannot encode input document without chat template.")

    def encode_input_doc(
        self,
        input_doc: dict,
        task: Task,
        num_fewshot: int,
    ) -> str:
        """Encode the input document into a string."""
        if self.apply_chat_template:
            return self._encode_with_chat_template(input_doc, task, num_fewshot)
        else:
            return self._encode_without_chat_template(input_doc, task, num_fewshot)

    def generate_responses(
        self,
        input_docs: list[dict],
        task: Task,
        *,
        n: int = 1,
        show_pbar: bool = True,
        **kwargs,
    ) -> list[str]:
        """Generate LLM completion responses to the input texts.

        Parameters
        ----------
        input_docs : list[dict]
            A list of input documents to generate responses for.
        task : Task
            The task to generate responses for.
        show_pbar : bool
            Whether to show a progress bar.
        n : int, optional
            Number of samples to generate per input document (default: 1). When
            `n > 1`, prompts are re-encoded for each sample (so few-shot
            examples are reshuffled per sample), and this method returns a flat
            list containing all samples in prompt order with `n` samples per
            input document.
        **kwargs
            Additional keyword arguments to be passed to the underlying
            generator model's `generate` method (e.g., `max_tokens`,
            `temperature`, `do_sample`).

        Returns
        -------
        list[str]
            A list of generated response strings, corresponding to each input
            document.
        """
        if len(input_docs) == 0:
            return np.array([], dtype=str)

        # Ensure input_texts is a list for the tokenizer, as it might be a numpy array
        input_docs_list: list[dict] = list(input_docs)

        # Encode input documents into prompts, re-encoding per sample when n > 1.
        requested_n = int(n)
        if requested_n > 1:
            input_docs_texts: list[str] = []
            for doc in input_docs_list:
                for _ in range(requested_n):
                    input_docs_texts.append(
                        self.encode_input_doc(doc, task, self.num_fewshot)
                    )
            sampling_n = 1
        else:
            input_docs_texts = [
                self.encode_input_doc(doc, task, self.num_fewshot)
                for doc in input_docs_list
            ]
            sampling_n = requested_n

        # Update generation kwargs with any additional kwargs
        generation_kwargs = self.generation_kwargs.copy()
        generation_kwargs.update(kwargs)
        generation_kwargs["n"] = int(sampling_n)

        # Map kwargs to vLLM sampling params
        sampling_params = SamplingParams(**generation_kwargs)

        # Generate responses with vLLM
        outputs = self.model.generate(
            input_docs_texts,
            sampling_params,
            use_tqdm=show_pbar,
        )

        # Extract generated texts
        sampled_n = int(generation_kwargs.get("n", 1))
        if sampled_n == 1:
            # First completion per prompt
            responses = [
                out.outputs[0].text if len(out.outputs) > 0 else ""
                for out in outputs
            ]
        else:
            # Flatten all n completions per prompt, preserving prompt order
            responses = []
            for out in outputs:
                for candidate in out.outputs[:sampled_n]:
                    responses.append(candidate.text if candidate is not None else "")

        # Clean-up responses (trailing whitespace, "assistant" role prefix, etc.)
        cleaned_responses = [
            cleanup_llm_response(resp)
            for resp in responses
        ]

        return cleaned_responses
