"""Judge calls through the Gemini Batch API (``--batch-judge``, ai-private#160).

A batch job costs half the standard price and is meant to finish within 24
hours (often much sooner); a job still waiting after 48 hours expires with no
results. The default stays synchronous.

Checked against Google's Batch API guide and API reference on 2026-12-16:

* inline requests suit a total under 20 MB; larger needs an uploaded file,
  which this module does not do;
* "The responses will be in the same order as the input requests", so answers
  are matched by position. Each request also carries a key; when the API sends
  one back, it must agree;
* creating a job is not idempotent: sending the same list twice is two jobs and
  two bills. The job's name is therefore saved to a file as soon as it exists,
  and ``--batch-resume <file>`` picks that job up after an interrupted wait.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, TypeVar, Union

# A batch request costs half the model's standard price (pricing page read 2026-12-16).
BATCH_PRICE_FACTOR = 0.5

MAX_INLINE_BYTES = 20_000_000
POLL_SECONDS = 30
#: Failed status checks in a row before giving up. The job itself keeps running.
MAX_POLL_FAILURES = 10

_WITH_RESULTS = {"JOB_STATE_SUCCEEDED", "JOB_STATE_PARTIALLY_SUCCEEDED"}
_TERMINAL = _WITH_RESULTS | {"JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"}

T = TypeVar("T")


class BatchJudgeError(RuntimeError):
    """The job as a whole gave no usable answers."""


class BatchRequestError(RuntimeError):
    """One request in the job has no answer; the others may be fine."""


Answer = Union[str, BatchRequestError]


def prompt_key(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:32]


def judge_cost_usd(model: str, input_tokens: int, output_tokens: int, factor: float = 1.0) -> Optional[float]:
    """What a judge's calls cost at that model's own price (ai-private#116).

    The prices are the service's (``plugins/langfuse_plugin.py``). ``None`` for a
    model with no price row: unknown, never another model's rate. An estimate,
    printed as such, never a gate. Thinking tokens bill as output.
    """
    from plugins.langfuse_plugin import _calculate_cost

    cost = _calculate_cost(input_tokens, output_tokens, model)
    return None if cost is None else round(cost * factor, 4)


def cost_text(cost: Optional[float], model: Optional[str]) -> str:
    return f"${cost}" if cost is not None else f"unknown (no price for {model})"


def quota_spent_message(exc: BaseException, outputs_file: str) -> Optional[str]:
    """One line for a judge refused with 429 RESOURCE_EXHAUSTED; None for any other error.

    The outputs were saved before the judge was asked anything, so nothing that
    was paid for is lost and the scoring can run again later.
    """
    if getattr(exc, "code", None) != 429 or getattr(exc, "status", None) != "RESOURCE_EXHAUSTED":
        return None
    return (
        f"The judge's quota is spent (429 RESOURCE_EXHAUSTED). The outputs are saved at {outputs_file}. "
        f"Score them later with: --outputs {outputs_file} --judge-model <model>"
    )


class BatchJudge:
    """Answers a list of judge prompts with one batch job.

    ``client`` and ``sleep`` are injectable, so tests never reach the API.
    """

    def __init__(
        self,
        model_name: str,
        job_file: Path,
        *,
        client: Any = None,
        api_key: Optional[str] = None,
        resume: Optional[str] = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if client is None:  # pragma: no cover - live only
            from google import genai

            client = genai.Client(api_key=api_key)
        self.client = client
        self.model_name = model_name
        self.job_file = Path(job_file)
        self.resume = resume
        self._sleep = sleep
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def cost_usd(self) -> Optional[float]:
        return judge_cost_usd(self.model_name, self.input_tokens, self.output_tokens, BATCH_PRICE_FACTOR)

    def answer(self, prompts: Sequence[str], json_mode: bool = False) -> Dict[str, Answer]:
        """``{prompt: answer text}``; a request that failed maps to its error."""
        unique = list(dict.fromkeys(prompts))
        if not unique:
            return {}
        job = self._wait(self._resumed_job(unique) if self.resume else self._submit(unique, json_mode))
        return self._read(job, unique)

    def score(self, run: Callable[[Callable[[str], str]], T]) -> T:
        """Run a scoring pass that calls a judge one prompt at a time, as one batch.

        ``run`` is called twice: first with a judge that only writes down each
        prompt, then with one that hands out the batch's answers. It fits a
        scorer whose prompts do not depend on an earlier judge answer; one that
        does asks for a prompt the batch never saw, and that raises.
        """
        prompts: List[str] = []

        def record(prompt: str) -> str:
            prompts.append(prompt)
            return "{}"

        run(record)
        answers = self.answer(prompts, json_mode=True)

        def replay(prompt: str) -> str:
            if prompt not in answers:
                raise BatchJudgeError("the scorer asked for a prompt that was not in the batch")
            found = answers[prompt]
            if isinstance(found, BatchRequestError):
                raise found
            return found

        return run(replay)

    # -- the job ------------------------------------------------------------

    def _submit(self, prompts: List[str], json_mode: bool) -> Any:
        size = sum(len(p.encode("utf-8")) for p in prompts)
        if size >= MAX_INLINE_BYTES:
            raise BatchJudgeError(
                f"{len(prompts)} judge prompts are {size / 1e6:.1f} MB; one inline batch holds under "
                f"{MAX_INLINE_BYTES / 1e6:.0f} MB. Score fewer cases, or drop --batch-judge"
            )
        config: Dict[str, Any] = {"temperature": 0.0}
        if json_mode:
            config["response_mime_type"] = "application/json"
        record = {"job": None, "model": self.model_name, "keys": [prompt_key(p) for p in prompts]}
        # Written before paying too: an unwritable folder must fail first.
        self.job_file.parent.mkdir(parents=True, exist_ok=True)
        self.job_file.write_text(json.dumps(record, indent=2))
        job = self.client.batches.create(
            model=self.model_name,
            src=[
                {
                    "contents": [{"role": "user", "parts": [{"text": p}]}],
                    "config": config,
                    "metadata": {"key": prompt_key(p)},
                }
                for p in prompts
            ],
            config={"display_name": self.job_file.stem},
        )
        self.job_file.write_text(json.dumps({**record, "job": job.name}, indent=2))
        print(f"Batch judge: {len(prompts)} requests sent as {job.name}. "
              f"If this run stops, score the same outputs with --batch-resume {self.job_file}")
        return job

    def _resumed_job(self, prompts: List[str]) -> Any:
        saved = json.loads(Path(self.resume).read_text())
        if saved.get("model") != self.model_name or saved.get("keys") != [prompt_key(p) for p in prompts]:
            raise BatchJudgeError(
                f"{self.resume} is a job for other judge prompts or another judge model. "
                "Resume with the same outputs file, cases and judge it was started with"
            )
        if not saved.get("job"):
            raise BatchJudgeError(f"{self.resume} names no job: the run stopped before one was created")
        print(f"Batch judge: picking up {saved['job']}")
        return self.client.batches.get(name=saved["job"])

    def _wait(self, job: Any) -> Any:
        failures = 0
        while _state(job) not in _TERMINAL:
            self._sleep(POLL_SECONDS)
            try:
                job = self.client.batches.get(name=job.name)
                failures = 0
            except Exception as exc:
                failures += 1
                if failures >= MAX_POLL_FAILURES:
                    raise BatchJudgeError(
                        f"could not read the state of {job.name} ({type(exc).__name__}: {exc}); "
                        f"the job may still be running, pick it up with --batch-resume"
                    ) from exc
        if _state(job) not in _WITH_RESULTS:
            raise BatchJudgeError(f"{job.name} ended as {_state(job)}: {getattr(job, 'error', None) or 'no reason given'}")
        return job

    def _read(self, job: Any, prompts: List[str]) -> Dict[str, Answer]:
        rows = (job.dest.inlined_responses if job.dest else None) or []
        if len(rows) != len(prompts):
            raise BatchJudgeError(f"{job.name} returned {len(rows)} answers for {len(prompts)} requests")
        answers: Dict[str, Answer] = {}
        for prompt, row in zip(prompts, rows):
            key = (row.metadata or {}).get("key")
            if key is not None and key != prompt_key(prompt):
                raise BatchJudgeError(f"{job.name} returned its answers out of order")
            self.calls += 1
            usage = row.response.usage_metadata if row.response else None
            if usage:
                self.input_tokens += usage.prompt_token_count or 0
                self.output_tokens += (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)
            text = row.response.text if row.response else None
            if text:
                answers[prompt] = text
            else:
                reason = row.error.message if row.error else "empty answer"
                answers[prompt] = BatchRequestError(f"batch judge request failed: {reason}")
        return answers


def _state(job: Any) -> str:
    return getattr(job.state, "name", None) or str(job.state)


def add_batch_args(parser) -> None:
    parser.add_argument(
        "--batch-judge", action="store_true",
        help="Send the judge calls as one Gemini Batch job: half the price, but the run waits for the job "
             "(usually well under 24 hours). Default: one call at a time",
    )
    parser.add_argument(
        "--batch-resume", metavar="JOB_FILE",
        help="Pick up a batch job an earlier run sent (its batch_judge_<stamp>.json) instead of paying for a "
             "new one. Score the same --outputs file. Implies --batch-judge",
    )
