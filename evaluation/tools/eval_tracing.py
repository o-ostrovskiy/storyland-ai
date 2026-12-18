"""Where an eval run's Langfuse traces go, and ``--no-trace`` (ai-private#160).

The Langfuse SDK reads two variables when a client is created, so setting them
before the first client covers every client an eval opens: the runner's own, the
ADK plugin's (also inside ``WorkflowExecutor``) and the judge's ``@observe``.

* ``LANGFUSE_TRACING_ENVIRONMENT``: ``eval`` unless it is already set (in the
  shell or in ``.env``), so a local eval never lands in ``default``. A case that
  is linked to a dataset keeps ``sdk-experiment`` on its root span, which is part
  of the experiment shape (``experiment_run.py``); the spans under it carry
  ``eval``.
* ``LANGFUSE_TRACING_ENABLED=false``: set by ``--no-trace``. No trace, score or
  dataset link is sent. Reading a dataset still works, so a runner whose cases
  live in Langfuse needs its credentials either way. The local results file is
  written as usual.
"""

import os

EVAL_ENVIRONMENT = "eval"


def add_trace_args(parser) -> None:
    parser.add_argument(
        "--no-trace", action="store_true",
        help="Send no traces or scores to Langfuse (the run is not linked to its dataset); "
             "the local results file is still written",
    )


def configure_tracing(no_trace: bool = False) -> None:
    """Call once, before anything creates a Langfuse client."""
    from dotenv import load_dotenv

    load_dotenv()  # first, so a value in .env wins over the default below
    if not os.environ.get("LANGFUSE_TRACING_ENVIRONMENT"):
        os.environ["LANGFUSE_TRACING_ENVIRONMENT"] = EVAL_ENVIRONMENT
    if no_trace:
        os.environ["LANGFUSE_TRACING_ENABLED"] = "false"


def tracing_enabled() -> bool:
    """The SDK's own reading of the switch."""
    return os.environ.get("LANGFUSE_TRACING_ENABLED", "true").lower() != "false"
