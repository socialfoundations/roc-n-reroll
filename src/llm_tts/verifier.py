"""Verifiers for test-time scaling experiments.
"""
import logging
import re
from typing import Literal

import numpy as np
from lm_eval.api.task import Task
from vllm import SamplingParams

from .experiment_config import ExperimentConfig
from .llm_utils import (
    cleanup_llm_response,
    load_model_tokenizer,
    check_tokenizer_supports_think_token,
)
from .prompting import (
    LOGODDS_VERIFIER_PROMPT,
    SCORING_VERIFIER_ANSWER_REGEX,
    SCORING_VERIFIER_PROMPT,
    SCORING_VERIFIER_PROMPT_CODE,
    SCORING_VERIFIER_PROMPT_HARSH,
    YES_NO_CORRECTNESS_QUESTION,
)
from .verifier_api import BaseVerifier


class Verifier(BaseVerifier):
    """An LLM-based verifier that can be used to verify the correctness of responses.

    Parameters
    ----------
    model : Any
        The model to use for verification (vLLM engine).
    tokenizer : Any
        The tokenizer to use for verification.
    verifier_task_description : str
        Instructional system prompt describing the verification task.
    verifier_answer_regex : str
        Regex used to extract a numeric score from the verifier output (if applicable).
    apply_chat_template : bool, optional
        Whether to format prompts using the tokenizer's chat template. Default is True.
    temperature : float, optional
        Softmax temperature for sampling (where used). Default is 1.0.
    seed : int, optional
        Random seed used to vary sampling across votes. Default is 42.
    max_tokens : int, optional
        Maximum number of new tokens to generate per verifier completion. Default is 5000.
    """

    def __init__(
        self,
        model,
        tokenizer,
        *,
        verifier_task_description: str,
        verifier_answer_regex: str,
        apply_chat_template: bool = True,
        enable_thinking: bool = False,
        temperature: float = 1.0,
        seed: int = 42,
        max_tokens: int = 5000,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.verifier_task_description = verifier_task_description
        self.verifier_answer_regex = verifier_answer_regex
        self.apply_chat_template = apply_chat_template
        self.enable_thinking = bool(enable_thinking)
        self.temperature = temperature
        self.seed = seed
        self.max_tokens = int(max_tokens)

        self.logger = logging.getLogger(self.__class__.__name__)
        self.logger.info(
            f"Verifier initialized with params: {self.generation_kwargs}")

        # ----------------------------------------------------------------------------
        # History buffer to keep track of all LLM generations produced by the verifier.
        # Each concrete subclass should log entries via the protected
        # `_add_to_history` helper so that external callers (e.g. experiment scripts)
        # can easily persist these for offline analysis.
        # ----------------------------------------------------------------------------
        self._history: list[dict] = []

    # ------------------------------------------------------------------
    # Public helpers for interacting with the history buffer.
    # ------------------------------------------------------------------
    def _add_to_history(self, entry: dict):
        """Append a single dict entry to the internal history list.

        Parameters
        ----------
        entry : dict
            Free-form information to log. Recommended keys include:
                - "prompt"            : The full prompt string given to the verifier.
                - "generation"        : Raw model generation string.
                - "clean_generation"  : Post-processed generation (e.g. after cleanup).
                - "score"             : Parsed score assigned to the candidate answer.
                - "vote"              : Verifier vote index (for multi-vote strategies).
                - "response_index"    : Index of the candidate answer within the current
                                          batch (if applicable).
        """
        try:
            self._history.append(entry)
        except Exception as exc:
            # Catch-all to avoid breaking the main evaluation loop if logging fails.
            self.logger.exception("Failed to log verifier history entry: %s", exc)

    @property
    def history(self) -> list[dict]:
        """Return the complete history buffer (read-only)."""
        return self._history

    @classmethod
    def from_cfg(cls, cfg: ExperimentConfig, *, model=None, tokenizer=None) -> "Verifier":
        """Create a Verifier instance from a configuration object.
        """
        # Load model and tokenizer
        if model is None or tokenizer is None:
            loader_kwargs = {}
            if cfg.max_model_len is not None:
                loader_kwargs["max_model_len"] = int(cfg.max_model_len)
            model, tokenizer = load_model_tokenizer(cfg.verifier_name_or_path, **loader_kwargs)

        verifier_kwargs = {
            "model": model,
            "tokenizer": tokenizer,
            "apply_chat_template": cfg.chat_template,
            "enable_thinking": cfg.enable_thinking,
            "temperature": cfg.temperature,
            "seed": cfg.seed,
            "max_tokens": cfg.max_tokens,
        }
        # Check verifier strategy
        if cfg.verifier_strategy == "scoring":
            verifier = ScoringVerifier(
                **verifier_kwargs, n_verifier_votes=cfg.n_verifier_votes, mode="soft")
        elif cfg.verifier_strategy == "scoring_harsh":
            verifier = ScoringVerifier(
                **verifier_kwargs, n_verifier_votes=cfg.n_verifier_votes, mode="harsh")
        elif cfg.verifier_strategy == "logodds":
            verifier = LogOddsVerifier(**verifier_kwargs)
        elif cfg.verifier_strategy == "code":
            verifier = ScoringVerifier(
                **verifier_kwargs, n_verifier_votes=cfg.n_verifier_votes, mode="code")
        else:
            raise ValueError(
                f"Invalid verifier strategy: {cfg.verifier_strategy}")

        return verifier

    @property
    def generation_kwargs(self) -> dict:
        """Additional keyword arguments to pass to the verifier model's generate method."""
        return {
            "temperature": self.temperature,
            "n": 1,         # num_return_sequences in HF transformers
            "max_tokens": self.max_tokens,  # Max output tokens
            "seed": self.seed,
        }


class ScoringVerifier(Verifier):
    """A verifier that uses a scoring strategy to verify the correctness of responses.

    That is, for each input-response pair, the verifier model is invoked once and its output is parsed
    to extract a numerical score indicating the likelihood of correctness.
    """

    def __init__(
        self,
        model,
        tokenizer,
        *,
        n_verifier_votes: int = 1,
        apply_chat_template: bool = True,
        enable_thinking: bool = False,
        temperature: float = 1.0,
        seed: int = 42,
        max_tokens: int = 5000,
        mode: Literal["soft", "harsh"] = "soft",
        is_vllm: bool = True
    ):
        if mode == "harsh":
            prompt = SCORING_VERIFIER_PROMPT_HARSH
        elif mode == "soft":
            prompt = SCORING_VERIFIER_PROMPT
        elif mode == "code":
            prompt = SCORING_VERIFIER_PROMPT_CODE
        else:
            raise ValueError(
                f"Invalid scoring mode: {mode}. Must be 'soft' or 'harsh'.")

        super().__init__(
            model,
            tokenizer,
            verifier_task_description=prompt,
            verifier_answer_regex=SCORING_VERIFIER_ANSWER_REGEX,
            apply_chat_template=apply_chat_template,
            enable_thinking=enable_thinking,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
        )
        self.n_verifier_votes = n_verifier_votes
        self.is_vllm = is_vllm

    @property
    def supports_think_token(self) -> bool:
        """Holistic check to see if the model supports thinking."""
        if hasattr(self, "_supports_think_token"):
            return self._supports_think_token

        self._supports_think_token = check_tokenizer_supports_think_token(self.tokenizer)
        return self._supports_think_token

    def _prepare_prompt(
        self,
        input_doc: dict,
        response: str,
        task: Task,
    ) -> str:
        """Prepare a verifier prompt for a given input-response pair."""
        if self.apply_chat_template:
            return self._prepare_prompt_with_chat_template(input_doc, response, task)
        else:
            return self._prepare_prompt_without_chat_template(input_doc, response, task)

    def _prepare_prompt_with_chat_template(
        self,
        input_doc: dict,
        response: str,
        task: Task,
    ) -> str:
        """Prepare a verifier prompt for a given input-response pair using the chat template."""
        user_prompt = f"""\
# Question
{input_doc['question']}

# Generated Response
{response}
"""
        assistant_prompt = """\
# Verification Step-by-Step
"""

        # Core conversation object
        conversation: list[dict] = [
            {
                "role": "system",
                "content": self.verifier_task_description,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ]

        if self.enable_thinking and self.supports_think_token:
            prepared_prompt = self.tokenizer.apply_chat_template(
                conversation,
                add_generation_prompt=True,
                tokenize=False,
                enable_thinking=True,
            )

        else:
            conversation.append({
                "role": "assistant",
                "content": assistant_prompt,
            })

            prepared_prompt = self.tokenizer.apply_chat_template(
                conversation,
                add_generation_prompt=False,
                continue_final_message=True,
                tokenize=False,
                enable_thinking=False,
            )

        return prepared_prompt

    def _prepare_prompt_without_chat_template(
        self,
        input_doc: dict,
        response: str,
        task: Task,
    ) -> str:
        """Prepare a verifier prompt for a given input-response pair without the chat template."""
        return f"""\
{self.verifier_task_description}

# Question
{input_doc['question']}

# Generated Response
{response}

# Verification Step-by-Step
"""

    def _extract_score_from_text(self, text: str) -> float:
        """Extract a score from the text."""
        score: float = None

        # Use provided regex to extract the score from the text
        match = re.search(self.verifier_answer_regex, text)
        if match:
            score = float(match.group(1)) / 10

        # Otherwise, attempt to find the score as the last number in the last line of the text
        else:
            # Remove markdown styling
            text = re.sub(r"([*]{2})", "", text)
            text = text.replace("[", "").replace("]", "")

            # Holistic regex matching to recover a score from the last line of the text
            last_line_regex = r"([-]?\d+[.]?\d*|[.]\d+)\s*(?:]\s?])?$"
            matches = re.findall(last_line_regex, text, flags=re.MULTILINE)
            if matches:
                try:
                    score = float(matches[-1]) / 10
                except (TypeError, ValueError):
                    pass

        # If no score is found, return 0.0
        if score is None:
            self.logger.warning(f"No score found in text: {text}")
            return 0.0

        return float(np.clip(score, 0, 1))

    def verify_responses(
        self,
        responses: np.ndarray[str] | list[str],
        questions: np.ndarray[str] | list[str] | str,
        task: Task,
        *,
        show_pbar: bool = True,
        **kwargs,
    ) -> list[float]:
        """Verify the responses and output correctness scores in [0,1] using the scoring strategy.
        """
        if len(responses) == 0:
            return np.array([], dtype=float)

        # If a single question is provided, repeat it for each response
        if isinstance(questions, str):
            questions = [questions] * len(responses)
        elif isinstance(questions, list) and len(questions) == 1:
            questions = questions * len(responses)

        if len(questions) != len(responses):
            raise ValueError(
                f"Expected either a single question or a list of questions with the same length as "
                f"the number of responses. Got {len(questions)} questions and {len(responses)} responses."
            )

        # Prepare verifier prompts for each input-response pair
        verification_prompts = [
            self._prepare_prompt(dict(question=question), response, task)
            for response, question in zip(responses, questions)
        ]

        scores = []
        for vote in range(self.n_verifier_votes):
            # Generate verifier outputs
            generation_kwargs = self.generation_kwargs.copy()
            generation_kwargs.update(kwargs)
            generation_kwargs["seed"] = (
                generation_kwargs.get("seed", self.seed) + vote
            )
            if self.is_vllm:
                sampling_params = SamplingParams(**generation_kwargs)
                outputs = self.model.generate(
                    verification_prompts,
                    sampling_params,
                    use_tqdm=show_pbar,
                )
                decoded_texts = [
                    out.outputs[0].text if len(out.outputs) > 0 else ""
                    for out in outputs
                ]
            else:
                # TODO: Find a nicer way to set the seeds consistently...
                generation_kwargs["max_length"] = generation_kwargs["max_tokens"]
                del generation_kwargs["n"]
                del generation_kwargs["seed"]
                del generation_kwargs["max_tokens"]
                outputs = self.model.generate(
                    **self.tokenizer(
                        verification_prompts,
                        return_tensors="pt",
                        padding="longest",
                    ).to(self.model.device),
                    **generation_kwargs,
                )
                decoded_texts = self.tokenizer.batch_decode(outputs)
            # Decode the response texts in batch

            scores_vote = []
            for resp_idx, gen_text in enumerate(decoded_texts):
                cleaned_text = cleanup_llm_response(gen_text)
                score = self._extract_score_from_text(cleaned_text)
                scores_vote.append(score)

                # -----------------------------------------
                # Log history for this (vote, response) pair
                # -----------------------------------------
                self._add_to_history({
                    "vote": vote,
                    "prompt": verification_prompts[resp_idx],
                    "raw_generation": gen_text,
                    "clean_generation": cleaned_text,
                    "parsed_score": score,
                    "response_index": resp_idx,
                })
            scores.append(scores_vote)

        return np.array(scores, dtype=float).mean(0).tolist()


class LogOddsVerifier(Verifier):
    """A verifier that uses next-token log-odds between 'Yes' and 'No'.

    For each input-response pair, we construct a chat-style prompt where the
    system message instructs to answer only with 'Yes' or 'No'. The user message
    contains the question, the candidate answer, and the clarification question
    "Is this answer correct?". We then compute the ratio between the probability
    of generating the token "Yes" and the probability of generating the token
    "No" as the next token at the start of the assistant's reply.
    """

    def __init__(
        self,
        model,
        tokenizer,
        *,
        apply_chat_template: bool = True,
        temperature: float = 1.0,
        max_tokens: int = 1,
        seed: int = 42,
    ):
        """Initialize the LogOddsVerifier.

        Parameters
        ----------
        model : AutoModelForCausalLM
            The underlying verifier model used to score next-token probabilities.
        tokenizer : AutoTokenizer
            The tokenizer paired with the model; used both for prompt construction and
            resolving candidate token ids for the answers.
        apply_chat_template : bool, optional
            Whether to use the tokenizer's chat template for prompt formatting (default: True).
        temperature : float, optional
            Temperature is not used directly for the forward pass (no sampling), but retained
            for interface parity with other verifiers (default: 1.0).
        seed : int, optional
            Random seed placeholder for parity; not used by the forward pass (default: 42).

        Notes
        -----
        This verifier does not generate free-form text nor chain-of-thought. It relies on a
        single forward pass and inspects the next-token logits at the start of the assistant's
        reply to compute a ratio between 'Yes' and 'No'.
        """
        super().__init__(
            model,
            tokenizer,
            verifier_task_description=LOGODDS_VERIFIER_PROMPT,
            verifier_answer_regex=None,
            apply_chat_template=apply_chat_template,
            enable_thinking=False,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
        )

        # Cache for token ids
        self._yes_token_ids: list[int] | None = None
        self._no_token_ids: list[int] | None = None
        self._single_token_id_cache: dict[str, int | None] = {}

    def _prepare_prompt(
        self,
        input_doc: dict,
        response: str,
        task: Task,
    ) -> str:
        """Prepare a verifier prompt for a given input-response pair.

        Depending on configuration, this either constructs a chat-formatted prompt
        or a plain text prompt. In both cases, the final returned string ends at the
        position where the model is expected to produce the next token ('Yes' or 'No').
        """
        if self.apply_chat_template:
            return self._prepare_prompt_with_chat_template(input_doc, response, task)
        else:
            return self._prepare_prompt_without_chat_template(input_doc, response, task)

    def _prepare_prompt_with_chat_template(
        self,
        input_doc: dict,
        response: str,
        task: Task,
    ) -> str:
        """Prepare a verifier prompt for a given input-response pair using the chat template.

        The conversation is structured as:
        - system: task instructions (constrains the model to answer with Yes/No only)
        - user: includes the question, the candidate answer, and the clarification
          question "Is this answer correct?"

        The chat template is applied with add_generation_prompt=True so the returned
        string ends right before the assistant's first token. The next token probability
        at this position is used to score 'Yes' versus 'No'.
        """
        user_prompt = f"""\
# Question
{input_doc['question']}

# Candidate Answer
{response}

{YES_NO_CORRECTNESS_QUESTION}
"""

        conversation: list[dict] = [
            {
                "role": "system",
                "content": self.verifier_task_description,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ]

        prepared_prompt = self.tokenizer.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,  # Disable thinking for LOGODDS verifier
        )
        return prepared_prompt

    def _prepare_prompt_without_chat_template(
        self,
        input_doc: dict,
        response: str,
        task: Task,
    ) -> str:
        """Prepare a verifier prompt for a given input-response pair without the chat template.

        The returned string contains a system-like preamble followed by the question,
        the candidate answer, and the clarification question. The model is expected
        to produce the answer token ('Yes' or 'No') immediately after this string.
        """
        return f"""\
{self.verifier_task_description}

# Question
{input_doc['question']}

# Candidate Answer
{response}

{YES_NO_CORRECTNESS_QUESTION}
"""

    def _find_single_token_id(self, text: str) -> int | None:
        """Return the single token id for the given text, or None if it splits.

        Results are memoized per input text for the lifetime of this verifier instance.

        Parameters
        ----------
        text : str
            Candidate text to check for single-token encoding.

        Returns
        -------
        int | None
            Token id if the text encodes to exactly one token under the current tokenizer;
            otherwise None.
        """
        # Return cached result if available
        cached = self._single_token_id_cache.get(text, None)
        if cached is not None or text in self._single_token_id_cache:
            return cached

        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        token_id: int | None = token_ids[0] if len(token_ids) == 1 else None
        self._single_token_id_cache[text] = token_id
        return token_id

    def _resolve_yes_no_token_id_candidates(self) -> tuple[list[int], list[int]]:
        """Resolve candidate token ids for 'Yes' and 'No' forms.

        This collects multiple variants that may be tokenized as a single token by the
        current tokenizer, including forms with/without leading whitespace and different
        casing (e.g., " Yes", "Yes", " yes", "YES"). Only variants that encode as a
        single token are retained. Results are cached after the first resolution.

        Returns
        -------
        tuple[list[int], list[int]]
            A pair of lists containing candidate token ids for 'Yes' and 'No', respectively.

        Raises
        ------
        ValueError
            If no single-token encodings can be found for either 'Yes' or 'No'.
        """
        if self._yes_token_ids is not None and self._no_token_ids is not None:
            return self._yes_token_ids, self._no_token_ids

        yes_candidates = [" Yes", "Yes", " yes", "YES"]
        no_candidates = [" No", "No", " no", "NO"]

        yes_ids = []
        no_ids = []
        for cand in yes_candidates:
            tid = self._find_single_token_id(cand)
            if tid is not None:
                yes_ids.append(tid)
        for cand in no_candidates:
            tid = self._find_single_token_id(cand)
            if tid is not None:
                no_ids.append(tid)

        # Deduplicate while preserving order
        def dedup(seq: list[int]) -> list[int]:
            seen = set()
            out = []
            for x in seq:
                if x not in seen:
                    seen.add(x)
                    out.append(x)
            return out

        yes_ids = dedup(yes_ids)
        no_ids = dedup(no_ids)

        if len(yes_ids) == 0 or len(no_ids) == 0:
            raise ValueError(
                "Could not find single-token encodings for 'Yes' and/or 'No' variants with the current tokenizer."
            )

        self._yes_token_ids = yes_ids
        self._no_token_ids = no_ids
        return yes_ids, no_ids

    def _max_logprob_for_token_ids(self, logprob_dict, candidate_ids: list[int]) -> float:      # noqa: C901
        """Return the maximum logprob among entries matching candidate token ids.

        Supports vLLM's TokenLogprob objects or dict-like entries.
        """
        max_lp = -float("inf")
        if isinstance(logprob_dict, dict):
            entries = logprob_dict.values()
        else:
            entries = list(logprob_dict)  # fallback iterable
        # Also prepare candidate token strings for matching when only strings are available
        candidate_tokens = set(self.tokenizer.decode(
            [tid]) for tid in candidate_ids)
        for entry in entries:
            # Try attribute access (vLLM TokenLogprob)
            try:
                token_id = getattr(entry, "token_id", None)
                token_str = getattr(entry, "decoded_token",
                                    None) or getattr(entry, "token", None)
                lp = getattr(entry, "logprob", None)
                if lp is None:
                    lp = getattr(entry, "log_prob", None)
                if (token_id in candidate_ids) or (token_str in candidate_tokens):
                    if lp is not None and float(lp) > max_lp:
                        max_lp = float(lp)
                continue
            except Exception:
                pass
            # Try dict access
            if isinstance(entry, dict):
                token_id = entry.get("token_id")
                token_str = entry.get("decoded_token") or entry.get("token")
                lp = entry.get("logprob") or entry.get("log_prob")
                if (token_id in candidate_ids) or (token_str in candidate_tokens):
                    if lp is not None and float(lp) > max_lp:
                        max_lp = float(lp)
        return max_lp

    def verify_responses(
        self,
        responses: np.ndarray[str] | list[str],
        questions: np.ndarray[str] | list[str] | str,
        task: Task,
        *,
        show_pbar: bool = True,
        **kwargs,
    ) -> list[float]:
        """Verify responses using next-token probability ratio P(Yes)/(P(Yes)+P(No)).

        For each (question, candidate answer) pair, constructs the prompt and runs a
        single-token generation with vLLM while requesting top-k logprobs. The score is:

            score = 1 / (1 + exp(logit_no - logit_yes))

        where logit_* are approximated by the returned logprobs for the first generated token.
        """
        if len(responses) == 0:
            return np.array([], dtype=float)

        # If a single question is provided, repeat it for each response
        if isinstance(questions, str):
            questions = [questions] * len(responses)
        elif isinstance(questions, list) and len(questions) == 1:
            questions = questions * len(responses)

        if len(questions) != len(responses):
            raise ValueError(
                f"Expected either a single question or a list of questions with the same length as "
                f"the number of responses. Got {len(questions)} questions and {len(responses)} responses."
            )

        yes_ids, no_ids = self._resolve_yes_no_token_id_candidates()

        # Prepare prompts
        verification_prompts = [
            self._prepare_prompt(dict(question=question), response, task)
            for response, question in zip(responses, questions)
        ]

        # Generate one token with logprobs for each prompt

        # vLLM currently limits the number of requested log-probs per token to 20 as of v0.4.0
        MAX_VLLM_LOGPROBS = 20  # Hard upper-bound enforced by vLLM.

        # We want at least the number of candidate tokens plus some slack, but we
        # cannot exceed the vLLM limit.
        desired_k = len(yes_ids) + len(no_ids) + 10
        logprobs_k = min(MAX_VLLM_LOGPROBS, max(
            5, desired_k))  # ensure >=5 and <=20
        sampling_params = SamplingParams(
            max_tokens=1,
            logprobs=logprobs_k,
            temperature=max(1e-5, float(self.temperature)),
            n=1,
            seed=self.seed,
        )
        outputs = self.model.generate(
            verification_prompts,
            sampling_params,
            use_tqdm=show_pbar,
        )

        scores = []
        for resp_idx, (out, prompt) in enumerate(zip(outputs, verification_prompts)):
            prompt_preview = (prompt[:200].replace("\n", " ") if isinstance(prompt, str) else "")

            # Default raw generation text (may be empty)
            raw_generation = out.outputs[0].text if (len(out.outputs) > 0 and hasattr(out.outputs[0], "text")) else ""

            # -----------------------------------------
            # Handle edge-cases leading to neutral score
            # -----------------------------------------
            neutral_score = 0.5

            if len(out.outputs) == 0:
                self.logger.warning(
                    "No generation outputs for verifier request; falling back to neutral score 0.5. prompt_preview=%r",
                    prompt_preview,
                )
                score_val = neutral_score
            else:
                # No logprobs returned for first generated step
                step_logprobs = out.outputs[0].logprobs
                if not step_logprobs or len(step_logprobs) == 0:
                    self.logger.warning(
                        "No logprobs returned for first generated step (k=%d); falling back to 0.5. "
                        "Consider increasing requested logprobs or adjusting the prompt. prompt_preview=%r",
                        logprobs_k,
                        prompt_preview,
                    )
                    score_val = neutral_score
                else:
                    # Top logprobs at the first generated step
                    logprob_dict = step_logprobs[0]

                    # Compute maximum logprobs for the candidate token sets
                    lp_yes = self._max_logprob_for_token_ids(logprob_dict, yes_ids)
                    lp_no = self._max_logprob_for_token_ids(logprob_dict, no_ids)

                    # Fallback to neutral if candidates not in top-k
                    if not np.isfinite(lp_yes) or not np.isfinite(lp_no):
                        self.logger.warning(
                            "'Yes'/'No' candidate tokens not found in top-k logprobs (k=%d). "
                            "Using neutral score 0.5. yes_candidates=%d, no_candidates=%d, prompt_preview=%r",
                            logprobs_k,
                            len(yes_ids),
                            len(no_ids),
                            prompt_preview,
                        )
                        score_val = neutral_score
                    else:
                        # Convert logprob difference to normalized probability
                        diff = float(lp_yes - lp_no)
                        score_val = float(1.0 / (1.0 + np.exp(-diff)))

            scores.append(score_val)

            # Single unified history entry
            self._add_to_history({
                "prompt": prompt,
                "raw_generation": raw_generation,
                "parsed_score": score_val,
                "response_index": resp_idx,
            })

        return scores
