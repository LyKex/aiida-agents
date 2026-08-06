"""Structured, machine-readable trace of every agent run (JSONL).

Distinct from ``_logging``'s trace, which is prose for a human reading a log
file (``→ TOOL CALLED: ...``): it carries no token counts and has no stable
shape. This one is for a program -- a benchmark harness, a cost report, an
eval -- and writes one JSON object per agent run to the file named by
``AIIDA_AGENTS_TRACE_FILE``. With the setting unset (the default) nothing is
written and nothing is computed.

Each record holds:

* ``provider`` / ``model``: the model that actually ran, read off the agent's
  model object rather than from settings, so a ``--model`` override or a
  mid-session ``/agent`` switch is recorded as what happened;
* ``agent``: which specialist ran the turn (``analysis``, ``execution``,
  ``codegen``), since ``auto`` routing means that is a per-run fact;
* ``messages``: ``result.all_messages_json()`` verbatim -- pydantic-ai's own
  serialization of every request, response, tool call and tool return, parsed
  back into JSON so the record is one object rather than an embedded string;
* ``usage``: the run's ``RunUsage`` broken out into the billable categories.

Appended, never rewritten: a run is a fact, and a file of them is a history.

Two kinds of record share the file, told apart by ``kind``:

* ``run`` -- one model run, written by :func:`record_run`;
* ``approval`` -- what an approved write actually produced, written by
  :func:`record_approvals`. An approval-gated tool has not run yet when its run
  ends (that is the whole point of the gate), so the submission's pk exists only
  after the decision. Without this second record the trace would say what the
  agent proposed and never what came of it.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aiida_agents._settings import LoggingSettings

if TYPE_CHECKING:
    from pydantic_ai import Agent
    from pydantic_ai.messages import ModelMessage

logger = logging.getLogger(__name__)

#: The ``RunUsage`` attributes recorded, in the order they appear in a record.
#:
#: ``cost`` is the provider's own reported price for the run and only exists
#: from pydantic-ai 2.0; on an older one the key is still written (as null), so
#: a consumer reads one schema regardless of which version produced the file.
_USAGE_FIELDS: tuple[str, ...] = (
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "requests",
    "tool_calls",
    "cost",
)


def _usage_record(usage: Any) -> dict[str, Any]:
    """The billable categories of one run's usage, as plain JSON values.

    ``cost`` is a ``Decimal``, which ``json`` cannot serialize; it becomes a
    float here rather than a string so a consumer can sum a column of them
    without parsing.
    """
    record: dict[str, Any] = {}
    for name in _USAGE_FIELDS:
        value = getattr(usage, name, None)
        record[name] = float(value) if isinstance(value, Decimal) else value
    return record


def _model_identity(model: Any) -> tuple[str | None, str | None]:
    """``(provider, model_name)`` for a bound model.

    ``Agent.model`` is a built ``Model`` for every agent this package
    constructs (``agents._models.get_model``), and ``Model.system`` is the
    provider's own name -- ``openrouter``, not the ``openai`` SDK it is reached
    through. pydantic-ai also allows the ``"<provider>:<model>"`` shorthand and
    ``None``, so both are handled rather than assumed away.
    """
    from pydantic_ai.models import Model

    if isinstance(model, Model):
        return model.system, model.model_name
    if isinstance(model, str):
        provider, separator, name = model.partition(":")
        return (provider, name) if separator else (None, model)
    return None, None


def _append(path: Path, record: dict[str, Any]) -> None:
    """Append one record as a line of JSON, creating the parent directory.

    A trace that cannot be written is reported and the run continues. The write
    happens *after* the model call, so raising here would discard an answer that
    has already been paid for -- worse than the missing trace line, and the
    warning still says so.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
    except OSError:
        logger.warning(
            "Could not append to the trace file %s; the run itself is unaffected.",
            path,
            exc_info=True,
        )


def record_run(agent: Agent, result: Any) -> None:
    """Append one agent run to ``AIIDA_AGENTS_TRACE_FILE``, if it is set.

    Called from :func:`aiida_agents.cli.agent.ask`, which is the single path
    both ``ask`` and ``chat`` run their turns through, and from the approval
    flow's correction re-run, whose tokens are billed like any other.

    ``result`` is a pydantic-ai ``AgentRunResult``; ``usage`` is read as a
    property, not called. It is a method only up to pydantic-ai 1.x, where
    calling it is already deprecated, and a plain property from 2.0 on, where
    calling it raises.
    """
    trace_file = LoggingSettings().trace_file
    if trace_file is None:
        return
    _append(
        trace_file,
        _record(agent, "run", _usage_record(result.usage))
        | {"messages": json.loads(result.all_messages_json())},
    )


def record_approvals(agent: Agent, messages: list[ModelMessage]) -> None:
    """Append what an approved write produced, if the trace is on.

    :func:`record_run` writes when the model call returns, which for an
    approval-gated tool is *before* it has run: that record holds the proposed
    call and no result. The outcome -- a submission's pk, an imported
    structure's node -- exists only after the decision, and it is what anything
    downstream has to follow to find the work. So the spliced history is
    appended as its own record, ``kind='approval'``.

    No model request happens here, so the usage is zero rather than absent: one
    schema for every line, and summing a column of them still totals the run.
    """
    from pydantic_ai.messages import ModelMessagesTypeAdapter
    from pydantic_ai.usage import RunUsage

    trace_file = LoggingSettings().trace_file
    if trace_file is None:
        return
    _append(
        trace_file,
        _record(agent, "approval", _usage_record(RunUsage()))
        | {"messages": json.loads(ModelMessagesTypeAdapter.dump_json(messages))},
    )


def _record(agent: Agent, kind: str, usage: dict[str, Any]) -> dict[str, Any]:
    """The fields every record carries, whatever produced it."""
    provider, model = _model_identity(agent.model)
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "kind": kind,
        "provider": provider,
        "model": model,
        "agent": agent.name,
        "usage": usage,
    }
