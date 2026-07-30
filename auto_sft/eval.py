"""Evaluation via OpenAI-compatible API."""

import os
import re
import time
import random
from dataclasses import dataclass
from typing import Optional
from openai import (
    OpenAI,
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    InternalServerError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
)


# ── Judge credentials ─────────────────────────────────────────────────────────

# Checked in order. The AUTO_SFT_* names are what the README and .env.example
# document; the OPENAI_* names are the OpenAI SDK's own convention and stay
# supported so an existing environment keeps working. Every entry point resolves
# through here — a second, divergent lookup is what made CLI runs score 0.0
# while web runs worked.
JUDGE_KEY_ENV_VARS  = ("AUTO_SFT_EVAL_API_KEY", "OPENAI_API_KEY")
JUDGE_BASE_ENV_VARS = ("AUTO_SFT_EVAL_API_BASE", "OPENAI_BASE_URL")

DEFAULT_JUDGE_BASE = "https://api.openai.com/v1"

# The judge model is configured, not discovered: the web UI writes it to
# settings.json ("eval_model") and the CLI takes --eval-model. This constant is
# the single fallback for neither being set — every other module referencing a
# judge model imports it rather than repeating a literal, so there is one place
# to change when the default should move.
DEFAULT_JUDGE_MODEL = "gpt-5.5"


def mask_secret(value: Optional[str]) -> str:
    """A key rendered safe to print: enough to identify, too little to use."""
    value = (value or "").strip()
    if not value:
        return "(none)"
    # ASCII on purpose: this string gets printed when something is already
    # broken, sometimes on a console that can't encode anything fancier.
    if len(value) <= 10:
        return value[:2] + "..."
    return f"{value[:6]}...{value[-4:]}"


def resolve_judge_credentials(
    api_key: Optional[str] = None, api_base: Optional[str] = None,
) -> tuple[str, str, str]:
    """Settle the judge endpoint from explicit values, then the environment.

    Returns (api_key, api_base, source) where `source` names where the key came
    from, so a run can log which credential it is actually using.
    """
    key = (api_key or "").strip()
    source = "explicit (--eval-api-key / settings)"
    if not key:
        for var in JUDGE_KEY_ENV_VARS:
            value = os.environ.get(var, "").strip()
            if value:
                key, source = value, f"${var}"
                break
        else:
            source = "none found"

    base = (api_base or "").strip()
    if not base:
        for var in JUDGE_BASE_ENV_VARS:
            value = os.environ.get(var, "").strip()
            if value:
                base = value
                break
        else:
            base = DEFAULT_JUDGE_BASE

    return key, base, source


# ── Judge failures ────────────────────────────────────────────────────────────

class JudgeError(Exception):
    """Base class for judge problems worth distinguishing from a low score."""


class JudgeAuthError(JudgeError):
    """Credentials or endpoint are wrong — every later call will fail too.

    Raised rather than scored 0.0: a whole session of zeroes looks like a bad
    model, when in fact nothing was ever evaluated.
    """


class JudgeEmptyReply(JudgeError):
    """The judge kept returning nothing usable after retries."""


# Failures that a later attempt might not hit: rate limits, dropped connections,
# timeouts, provider-side 5xx. Worth waiting out.
_TRANSIENT_ERRORS = (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError)
# Failures no amount of retrying fixes: bad key, no access, wrong model name.
_FATAL_ERRORS = (AuthenticationError, PermissionDeniedError, NotFoundError)

# A "thinking" model can spend its whole budget before emitting a visible answer.
# Retrying identically would burn the same budget, so the retry gets more room.
_MAX_TOKEN_CEILING = 16384


def chat_with_retries(
    client: OpenAI,
    *,
    model: str,
    messages: list,
    max_tokens: int,
    temperature: float = 0.0,
    timeout: int = 300,
    attempts: int = 4,
    base_delay: float = 2.0,
    label: str = "judge",
) -> str:
    """One judge call, retried through the failures that are worth retrying.

    Returns the reply text. Raises JudgeAuthError for credential/access problems
    (fatal, and never worth 100 more attempts) and JudgeEmptyReply when the
    endpoint answered but never with usable content.

    Empty replies are treated as retryable because they usually aren't the
    model's opinion: a dropped completion, a provider hiccup, or a reasoning
    model that hit its token ceiling mid-thought. The last case is detectable
    (finish_reason == "length"), so that retry gets a larger budget instead of
    the same one.
    """
    tokens = max(1, int(max_tokens))
    last_reason = "unknown"

    for attempt in range(attempts):
        last_call = attempt == attempts - 1
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=tokens,
                temperature=temperature,
                timeout=timeout,
            )
        except _FATAL_ERRORS as e:
            raise JudgeAuthError(
                f"{label} endpoint rejected the request: {e}. "
                f"Check the API key, base URL, and model name."
            ) from e
        except _TRANSIENT_ERRORS as e:
            if last_call:
                raise JudgeEmptyReply(
                    f"{label} unreachable after {attempts} attempts: {e}") from e
            wait = base_delay * (2 ** attempt)
            print(f"[eval] {label} call failed ({type(e).__name__}), retrying in "
                  f"{wait:.0f}s (attempt {attempt + 1}/{attempts})")
            time.sleep(wait)
            continue

        # A response object with no choices at all is an error payload wearing a
        # success costume — some gateways do this on overload.
        choices = getattr(response, "choices", None)
        if not choices:
            last_reason = "no choices in response"
            content = None
        else:
            content = choices[0].message.content
            last_reason = getattr(choices[0], "finish_reason", None) or "unknown"

        if content and content.strip():
            return content.strip()

        if last_call:
            break

        if last_reason == "length" and tokens < _MAX_TOKEN_CEILING:
            # Out of room, not out of ideas — give it more and go again now.
            tokens = min(_MAX_TOKEN_CEILING, tokens * 2)
            print(f"[eval] {label} reply was empty (hit the token limit) — "
                  f"retrying with max_tokens={tokens}")
            continue

        wait = base_delay * (2 ** attempt)
        print(f"[eval] {label} returned an empty reply (finish_reason={last_reason}), "
              f"retrying in {wait:.0f}s (attempt {attempt + 1}/{attempts})")
        time.sleep(wait)

    raise JudgeEmptyReply(
        f"{label} returned no usable content after {attempts} attempts "
        f"(last finish_reason={last_reason})"
    )


# ── Adaptive criterion generation ─────────────────────────────────────────────

CRITERIA_DISPLAY_NAMES = {
    "conversational": "Conversational Quality",
    "helpful":        "Helpfulness",
    "anti_sycophantic": "Anti-Sycophantic Honesty",
    "persona":        "Persona Consistency",
    "task_accuracy":  "Task Accuracy",
    "coherence":      "Coherence & Clarity",
}

def criterion_header(criteria_name: str) -> str:
    """The exact first line every generated rubric is instructed to open with."""
    display = CRITERIA_DISPLAY_NAMES.get(
        criteria_name, criteria_name.replace("_", " ").title()
    )
    return f"Rate this response on a scale of 1-10 for {display}."


def _normalise(text: str) -> str:
    """Lowercase, spell out '&', collapse everything else to single spaces."""
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower().replace("&", " and ")).strip()


def criterion_category(criterion_text: str) -> Optional[str]:
    """Which criteria key does this rubric's own header claim?

    Returns the key (e.g. "coherence"), or None when the header names no
    known category — a hand-written rubric is under no obligation to
    follow the generated format.
    """
    head = _normalise("\n".join((criterion_text or "").strip().splitlines()[:3]))
    for key, display in CRITERIA_DISPLAY_NAMES.items():
        if _normalise(display) in head:
            return key
    return None


def criterion_matches(criterion_text: str, criteria_name: str) -> bool:
    """True when a rubric's header agrees with the configured category.

    A rubric whose header names no known category passes — only a
    positive contradiction (header says Helpfulness, settings say
    Coherence) is treated as a mismatch.
    """
    found = criterion_category(criterion_text)
    return found is None or found == criteria_name


# Per-criterion focus hints tell the LLM what to look for in the dataset examples
CRITERIA_FOCUS = {
    "conversational": (
        "\nFocus on: the expected register (formal or casual), how the model engages with the "
        "user, typical response rhythm and length, and what natural conversation looks like in this domain."
    ),
    "helpful": (
        "\nFocus on: what a complete and useful answer looks like for this content type, the "
        "expected depth and detail level, and whether the dataset rewards thoroughness or brevity."
    ),
    "anti_sycophantic": (
        "\nFocus on: how the model handles uncertainty or potential disagreement, the level of "
        "assertiveness expected, and what intellectually honest, independent responses look like in this domain."
    ),
    "persona": (
        "\nFocus on: the voice, personality, and character visible across the examples — their "
        "tone, warmth, directness, formality, and any distinctive stylistic traits that define the persona."
    ),
    "task_accuracy": (
        "\nFocus on: what a complete response looks like for this content type, expected "
        "structure and format, and what elements must be present for the task to be considered fully done."
    ),
    "coherence": (
        "\nFocus on: expected structural patterns, how ideas connect and flow, typical formatting "
        "conventions, and what logical or narrative progression looks like in these responses."
    ),
}

_ADAPTIVE_META_PROMPT = """\
You are configuring an evaluation rubric for an automated language model fine-tuning system.

Below are {n} example input/output pairs from the training dataset. \
These represent IDEAL responses for this domain — study them carefully.

{examples}

---
Evaluation goal: {criteria_display}{focus_hint}

Write a scoring rubric that evaluates model responses for THIS specific dataset and goal. The rubric must:
- Reward responses that match the style, depth, format, and tone shown in the examples
- Penalise responses that deviate from what the examples establish as ideal
- Be concretely calibrated to this content type, not generic

Use exactly this format — keep {{input}} and {{response}} as literal placeholders:

Rate this response on a scale of 1-10 for {criteria_display}.

Criteria:
[4-5 bullet points adapted to this dataset and goal]

Scoring guide:
[3-4 tiers describing what 9-10, 6-8, 3-5, and 1-2 look like for this specific content]

User input: {{input}}

Model response: {{response}}

Reply with ONLY a number from 1-10, nothing else.

Output ONLY the rubric text, no preamble or explanation."""


class RubricGenerationError(Exception):
    """Raised when the judge LLM fails to produce a usable rubric, with a reason."""


def generate_adaptive_criterion(
    client: OpenAI,
    model: str,
    dataset_entries: list,
    criteria_name: str,
    num_examples: int = 5,
    timeout: int = 300,
) -> Optional[str]:
    """
    Use the judge LLM to generate a dataset-adapted scoring rubric.
    Samples entries from the dataset, then asks the judge to bridge
    the dataset's natural style with the chosen evaluation goal.
    Returns the rubric string. Raises RubricGenerationError on failure.
    """
    # Sample entries — prefer spread across the dataset rather than just the head
    entries = list(dataset_entries)
    if len(entries) <= num_examples:
        sample = entries
    else:
        step = len(entries) // num_examples
        sample = [entries[i * step] for i in range(num_examples)]

    # Format examples
    parts = []
    for i, entry in enumerate(sample, 1):
        instruction = entry.get("instruction", "")
        inp = entry.get("input", "")
        output = entry.get("output", "")
        full_input = f"{instruction}\n{inp}".strip() if inp else instruction
        if len(output) > 500:
            output = output[:500] + " [...]"
        parts.append(f"Example {i}:\nINPUT: {full_input}\nOUTPUT: {output}")

    examples_text = "\n\n".join(parts)
    criteria_display = CRITERIA_DISPLAY_NAMES.get(criteria_name, criteria_name.replace("_", " ").title())
    focus_hint = CRITERIA_FOCUS.get(criteria_name, "")

    # Escape any literal braces in the inserted values so .format() doesn't
    # mistake them for template placeholders (e.g. datasets using {key} syntax)
    meta_prompt = _ADAPTIVE_META_PROMPT.format(
        n=len(sample),
        examples=examples_text.replace('{', '{{').replace('}', '}}'),
        criteria_display=criteria_display.replace('{', '{{').replace('}', '}}'),
        focus_hint=focus_hint.replace('{', '{{').replace('}', '}}'),
    )

    try:
        rubric = chat_with_retries(
            client,
            model=model,
            messages=[{"role": "user", "content": meta_prompt}],
            max_tokens=4096,
            temperature=0.3,
            timeout=timeout,
            label="rubric generator",
        )
    except JudgeAuthError:
        raise
    except JudgeEmptyReply as e:
        raise RubricGenerationError(str(e)) from e
    except Exception as e:
        raise RubricGenerationError(f"Judge API call failed: {e}") from e

    # Reasoning models (e.g. local "thinking" models) leave their chain-of-thought
    # inline in .content rather than a separate field — strip it so it doesn't get
    # baked into every future judge call that reuses this rubric as its prompt.
    if rubric.startswith("<think>"):
        end = rubric.find("</think>")
        if end != -1:
            rubric = rubric[end + len("</think>"):].strip()

    # Sanity check: generated rubric must contain the scoring placeholders
    if "{input}" not in rubric or "{response}" not in rubric:
        finish = response.choices[0].finish_reason
        preview = rubric[:200].replace("\n", " ")
        raise RubricGenerationError(
            f"Judge's rubric is missing the {{input}}/{{response}} placeholders "
            f"(finish_reason={finish}, response started with: \"{preview}...\")"
        )

    print(f"[eval] Adaptive criterion generated ({len(rubric)} chars)")
    return rubric


# Default evaluation prompt templates
DEFAULT_CRITERIA = {
    "conversational": """Rate this response on a scale of 1-10 for conversational quality.

Criteria:
- Natural, flowing language (not robotic)
- Appropriate tone for the context
- Engaging without being over-the-top
- Concise when appropriate, detailed when needed

User input: {input}

Model response: {response}

Reply with ONLY a number from 1-10, nothing else.""",

    "helpful": """Rate this response on a scale of 1-10 for helpfulness.

Criteria:
- Directly addresses the user's question or request
- Provides useful, actionable information
- Doesn't over-explain or under-explain
- Avoids sycophancy (excessive flattery or agreement)

User input: {input}

Model response: {response}

Reply with ONLY a number from 1-10, nothing else.""",

    "persona": """Rate this response on a scale of 1-10 for persona consistency.

The model should maintain a consistent voice that is:
- Informal but not unprofessional
- Empathetic without being saccharine
- Direct without being rude

User input: {input}

Model response: {response}

Reply with ONLY a number from 1-10, nothing else.""",

    "anti_sycophantic": """Rate this response on a scale of 1-10 for independence and honesty.

Criteria:
- Doesn't just agree with the user if they're wrong
- Provides accurate information even if it contradicts the user
- Avoids excessive flattery or agreement
- Maintains its own perspective when appropriate

User input: {input}

Model response: {response}

Reply with ONLY a number from 1-10, nothing else.""",

    "task_accuracy": """Rate this response on a scale of 1-10 for task accuracy.

Criteria:
- Correctly follows ALL user instructions, including any explicit length or format instructions (e.g. "respond briefly", "very short response", "one sentence" must be strictly respected — a long response when brevity was requested is a major failure)
- Factually accurate and free of errors
- Completes the task without omitting required elements
- Does not pad, ramble, or add content beyond what was asked

Scoring guide:
- 9-10: Correct, complete, and precisely matches the requested format/length
- 6-8: Correct but somewhat verbose or slightly off-format
- 3-5: Partially correct or significantly ignores length/format instructions
- 1-2: Wrong, missing key elements, or completely ignores the instructions

User input: {input}

Model response: {response}

Reply with ONLY a number from 1-10, nothing else.""",

    "coherence": """Rate this response on a scale of 1-10 for coherence and clarity.

Criteria:
- Logically structured and easy to follow
- No contradictions or confusing statements
- Ideas flow naturally from one to the next
- Clear and unambiguous language

User input: {input}

Model response: {response}

Reply with ONLY a number from 1-10, nothing else.""",
}


@dataclass
class EvalConfig:
    """Evaluation configuration."""
    base_url: str
    api_key: Optional[str] = None
    model: str = DEFAULT_JUDGE_MODEL
    criteria: str = "conversational"
    num_samples: int = 5
    # Generous default: local judges (esp. "thinking" models) can take minutes
    # per response; a short timeout silently zeroes every score.
    timeout: int = 300


class Evaluator:
    """Evaluate model outputs via OpenAI-compatible API."""

    def __init__(self, config: EvalConfig):
        self.config = config
        # A local judge (LM Studio, Ollama, vLLM) needs no real key but the SDK
        # insists on a non-empty one, hence the dummy.
        key, base, self.key_source = resolve_judge_credentials(
            config.api_key, config.base_url)
        self.api_key = key
        self.base_url = base
        self.client = OpenAI(base_url=base, api_key=key or "sk-dummy")

        # Get criteria prompt
        if config.criteria in DEFAULT_CRITERIA:
            self.criteria_prompt = DEFAULT_CRITERIA[config.criteria]
        else:
            # Custom criteria passed directly
            self.criteria_prompt = config.criteria

    def describe_endpoint(self) -> str:
        """One line naming where scoring requests go and which key they carry."""
        return (f"{self.config.model} at {self.base_url} "
                f"(key {mask_secret(self.api_key)} from {self.key_source})")

    def preflight(self) -> None:
        """Make one tiny call so a broken judge fails now, not 50 runs from now.

        Raises JudgeAuthError on credential/access problems. Anything else
        (empty reply, transient error that outlasted its retries) is reported as
        a warning and allowed through: a flaky endpoint can still produce a
        usable session, and score_batch already tolerates individual failures.
        """
        try:
            chat_with_retries(
                self.client,
                model=self.config.model,
                messages=[{"role": "user",
                           "content": "Reply with only the number 7, nothing else."}],
                max_tokens=16,
                temperature=0.0,
                timeout=min(60, self.config.timeout),
                attempts=2,
                base_delay=1.0,
                label="judge preflight",
            )
            print(f"[eval] Judge reachable: {self.describe_endpoint()}")
        except JudgeAuthError:
            raise
        except Exception as e:
            print(f"[eval] WARNING: judge preflight did not return a usable reply: {e}")
            print(f"[eval] Continuing anyway — {self.describe_endpoint()}")

    def score_single(self, user_input: str, model_response: str) -> tuple[float, str]:
        """
        Score a single input/response pair.
        Returns (score, raw_response).

        A sample that can't be scored comes back as 0.0 with the reason in place
        of the judge's text — one bad sample shouldn't cost a whole run, and
        score_batch already averages over the samples that did come back.
        Credential failures are the exception: they raise, because they mean
        nothing in this session will ever be scored.
        """
        # Truncate long responses — the judge only needs enough to score, not the full text
        truncated_response = model_response[:1000] + " [...]" if len(model_response) > 1000 else model_response
        prompt = (self.criteria_prompt
                  .replace('{input}', user_input)
                  .replace('{response}', truncated_response))

        try:
            raw = chat_with_retries(
                self.client,
                model=self.config.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=4096,
                temperature=0.0,
                timeout=self.config.timeout,
                label="judge",
            )
        except JudgeAuthError:
            raise
        except JudgeEmptyReply as e:
            print(f"[eval] {e}")
            return 0.0, str(e)
        except Exception as e:
            print(f"[eval] Error scoring: {e}")
            return 0.0, str(e)

        return self._parse_score(raw), raw

    def score_batch(
        self,
        samples: list[tuple[str, str]],
    ) -> tuple[float, list[tuple[float, str]]]:
        """
        Score multiple samples and return average.
        Returns (average_score, [(score, raw), ...]).
        """
        scores = []
        details = []

        for i, (user_input, model_response) in enumerate(samples[:self.config.num_samples]):
            if i > 0:
                time.sleep(0.5)
            score, raw = self.score_single(user_input, model_response)
            scores.append(score)
            details.append((score, raw))

        # Valid judge scores are 1-10; 0.0 only ever means a failed request or an
        # unparseable reply. Average over valid scores so one timeout doesn't
        # silently drag down an otherwise good config.
        valid = [s for s in scores if s >= 1.0]
        if scores and not valid:
            print(f"[eval] All {len(scores)} judge requests failed for this run — check eval API")
        avg_score = sum(valid) / len(valid) if valid else 0.0
        return avg_score, details

    def _parse_score(self, raw: str) -> float:
        """Parse score from raw response using multiple strategies."""
        import re
        
        if not raw:
            return 0.0
        
        raw = raw.strip()
        
        # Strategy 1: Just a number (e.g., "7" or "7.5")
        if re.match(r"^\d+(?:\.\d+)?$", raw):
            score = float(raw)
            return max(1.0, min(10.0, score))
        
        # Strategy 2: "Score: X" or "Rating: X" pattern
        match = re.search(r"(?:score|rating)[:\s]*(\d+(?:\.\d+)?)", raw, re.IGNORECASE)
        if match:
            score = float(match.group(1))
            return max(1.0, min(10.0, score))
        
        # Strategy 3: "X/10" pattern
        match = re.search(r"(\d+(?:\.\d+)?)/10", raw)
        if match:
            score = float(match.group(1))
            return max(1.0, min(10.0, score))
        
        # Strategy 4: First number in the response
        match = re.search(r"(\d+(?:\.\d+)?)", raw)
        if match:
            score = float(match.group(1))
            return max(1.0, min(10.0, score))
        
        # Default to 0 if parsing fails
        print(f"[eval] Warning: Could not parse score from '{raw[:50]}...'")
        return 0.0


def load_eval_samples(
    data_path: str, num_samples: int = 10, subset: Optional[str] = None,
) -> list[tuple[str, str]]:
    """
    Load evaluation samples from a local dataset file or HF dataset.
    `subset` selects a Hugging Face subset/config; ignored for local files.
    Returns list of (input, expected_output) tuples.

    Samples are spread evenly across the file rather than taken off the front,
    so a dataset grouped by topic or difficulty doesn't get judged on one slice
    of itself.
    """
    from .data.loader import load_training_data, pick_spread, to_prompt_pairs

    dataset = load_training_data(data_path, subset=subset)
    return to_prompt_pairs(pick_spread(list(dataset), num_samples))
