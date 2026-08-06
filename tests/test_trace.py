"""Tests for the structured JSONL run trace (``aiida_agents._trace``).

The trace is what a program reads: a benchmark harness normalizes its token
counts, a cost report sums them. So the tests pin the *contract* -- that the
file is only written when ``AIIDA_AGENTS_TRACE_FILE`` is set, that one run is
one line, that every usage category is present under a stable name even when
the installed pydantic-ai has no value for it, and that the messages are real
JSON rather than an embedded string. They run a real agent against
``TestModel`` (no provider, no network) so the record is produced by the same
path a session takes, not assembled by the test.
"""

from __future__ import annotations

import asyncio
import json
import logging
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel

from aiida_agents._trace import (
    _USAGE_FIELDS,
    _model_identity,
    _usage_record,
    record_run,
)
from aiida_agents.cli.agent import ask


def _run(agent: Agent, question: str = "hi") -> Any:
    """One agent turn through the CLI's own ``ask``, which writes the trace."""
    return asyncio.run(ask(agent, question))


def _records(trace_file: Path) -> list[dict[str, Any]]:
    """The JSONL file parsed back, one dict per line."""
    return [
        json.loads(line)
        for line in trace_file.read_text(encoding="utf-8").splitlines()
        if line
    ]


@pytest.fixture
def trace_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point ``AIIDA_AGENTS_TRACE_FILE`` at a path inside a not-yet-created dir.

    Nested deliberately: the trace must create its parent directory, the same
    way file logging does, so naming a fresh directory enables the trace instead
    of crashing after the model has already been paid for.
    """
    path = tmp_path / "traces" / "run.jsonl"
    monkeypatch.setenv("AIIDA_AGENTS_TRACE_FILE", str(path))
    return path


def test_no_trace_file_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unset is the default and must cost nothing: no file, anywhere."""
    monkeypatch.delenv("AIIDA_AGENTS_TRACE_FILE", raising=False)

    _run(Agent(TestModel()))

    assert list(tmp_path.iterdir()) == []


def test_one_run_appends_one_record(trace_file: Path) -> None:
    """A run is a line; the file is a history, so a second run appends."""
    agent = Agent(TestModel())

    _run(agent, "first")
    _run(agent, "second")

    assert len(_records(trace_file)) == 2


def test_record_names_the_model_that_actually_ran(trace_file: Path) -> None:
    """Provider and model come off the agent's model object, not from settings,
    so a ``--model`` override is recorded as what happened rather than as what
    the environment said.
    """
    _run(Agent(TestModel()))

    record = _records(trace_file)[0]
    assert record["provider"] == "test"
    assert record["model"] == "test"


def test_record_names_the_specialist_that_ran(trace_file: Path) -> None:
    """Which specialist answered is a per-run fact under ``auto`` routing, so it
    belongs in the record rather than being inferred from the tool names.
    """
    agent = Agent(TestModel(), name="execution")

    _run(agent)

    assert _records(trace_file)[0]["agent"] == "execution"


def test_every_specialist_is_named_by_get_agent() -> None:
    """``get_agent`` is where the name comes from: without it pydantic-ai infers
    one from the local variable, which is ``agent`` in all three builders.
    """
    from aiida_agents.agents import get_agent

    assert [get_agent(name).name for name in ("analysis", "execution", "codegen")] == [
        "analysis",
        "execution",
        "codegen",
    ]


def test_record_carries_usage_under_every_category(trace_file: Path) -> None:
    """All the billable categories are present, under stable names."""
    _run(Agent(TestModel()))

    usage = _records(trace_file)[0]["usage"]
    assert set(usage) == set(_USAGE_FIELDS)
    assert usage["requests"] == 1
    assert isinstance(usage["input_tokens"], int)
    assert isinstance(usage["output_tokens"], int)


def test_record_carries_the_messages_as_json_not_a_string(trace_file: Path) -> None:
    """``all_messages_json()`` is parsed back in, so the record is one JSON
    object a consumer can walk -- not a string it has to json.loads twice.
    """
    _run(Agent(TestModel()), "what is 6 times 7")

    messages = _records(trace_file)[0]["messages"]
    assert isinstance(messages, list)
    assert any(
        part.get("content") == "what is 6 times 7"
        for message in messages
        for part in message["parts"]
    )


def test_tool_calls_and_returns_are_in_the_record(trace_file: Path) -> None:
    """The point of taking pydantic-ai's own serialization: a tool call and its
    return are both in the trace, with the tool's name and arguments.
    """
    agent = Agent(TestModel())

    @agent.tool_plain
    def count_nodes(kind: str) -> int:
        """Count nodes of a kind."""
        return 7

    _run(agent, "count the nodes")

    kinds = {
        part["part_kind"]
        for message in _records(trace_file)[0]["messages"]
        for part in message["parts"]
    }
    assert {"tool-call", "tool-return"} <= kinds


def test_a_second_run_can_be_traced_after_the_setting_is_turned_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The setting is read per run, not cached at import: turning it on mid-
    process starts tracing, and only the runs after it are recorded.
    """
    agent = Agent(TestModel())
    monkeypatch.delenv("AIIDA_AGENTS_TRACE_FILE", raising=False)
    _run(agent, "untraced")

    path = tmp_path / "late.jsonl"
    monkeypatch.setenv("AIIDA_AGENTS_TRACE_FILE", str(path))
    _run(agent, "traced")

    assert len(_records(path)) == 1


def test_an_unwritable_trace_file_warns_but_keeps_the_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The write happens after the model call, so failing it must not throw away
    a reply already paid for. It is reported, not raised.
    """
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("", encoding="utf-8")
    monkeypatch.setenv("AIIDA_AGENTS_TRACE_FILE", str(blocker / "run.jsonl"))

    with caplog.at_level(logging.WARNING, logger="aiida_agents._trace"):
        result = _run(Agent(TestModel()))

    assert result.output  # the run still returned its answer
    assert "Could not append to the trace file" in caplog.text


class TestUsageRecord:
    """``cost`` only exists from pydantic-ai 2.0, and is a ``Decimal`` there."""

    def test_missing_attributes_are_recorded_as_null(self) -> None:
        """A usage object without ``cost`` still yields the key, so a consumer
        reads one schema whichever pydantic-ai produced the file.
        """

        class _NoCost:
            input_tokens = 10
            output_tokens = 4

        record = _usage_record(_NoCost())

        assert set(record) == set(_USAGE_FIELDS)
        assert record["input_tokens"] == 10
        assert record["cost"] is None

    def test_a_decimal_cost_becomes_a_float(self) -> None:
        """``json`` cannot serialize a ``Decimal``; a float keeps the column
        summable without parsing.
        """

        class _WithCost:
            cost = Decimal("0.0123")

        record = _usage_record(_WithCost())

        assert record["cost"] == pytest.approx(0.0123)
        assert isinstance(record["cost"], float)


class TestModelIdentity:
    """``Agent.model`` may be a built model, pydantic-ai's ``provider:model``
    shorthand, or nothing at all.
    """

    def test_a_built_model_reports_its_provider(self) -> None:
        assert _model_identity(TestModel()) == ("test", "test")

    def test_the_shorthand_is_split_on_the_colon(self) -> None:
        assert _model_identity("openai:gpt-4o") == ("openai", "gpt-4o")

    def test_a_bare_name_has_no_provider(self) -> None:
        assert _model_identity("gpt-4o") == (None, "gpt-4o")

    def test_no_model_is_not_an_error(self) -> None:
        assert _model_identity(None) == (None, None)


def test_record_run_is_a_no_op_without_the_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Called directly (not through ``ask``) it is still gated on the setting."""
    monkeypatch.delenv("AIIDA_AGENTS_TRACE_FILE", raising=False)
    agent = Agent(TestModel())
    result = asyncio.run(agent.run("hi"))

    record_run(agent, result)

    assert list(tmp_path.iterdir()) == []


class TestApprovalRecord:
    """An approval-gated tool has not run when its model run ends -- that is the
    gate. So the run's record holds the proposed call and no result, and what
    the write actually produced (a submission's pk) is appended separately.
    """

    @staticmethod
    def _spliced() -> list[Any]:
        from pydantic_ai.messages import ModelRequest, ToolReturnPart

        return [
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name="submit_workflow",
                        content={"workflow": "PwBaseWorkChain", "pk": 42},
                        tool_call_id="c1",
                    )
                ]
            )
        ]

    def test_the_outcome_is_appended_as_its_own_record(self, trace_file: Path) -> None:
        from aiida_agents._trace import record_approvals

        record_approvals(Agent(TestModel(), name="execution"), self._spliced())

        record = _records(trace_file)[0]
        assert record["kind"] == "approval"
        assert record["agent"] == "execution"

    def test_the_submitted_pk_is_recoverable_from_it(self, trace_file: Path) -> None:
        """What the record exists for: nothing downstream can find the work
        without the pk, and the pk is only in the approved tool's return.
        """
        from aiida_agents._trace import record_approvals

        record_approvals(Agent(TestModel()), self._spliced())

        returns = [
            part
            for message in _records(trace_file)[0]["messages"]
            for part in message["parts"]
            if part["part_kind"] == "tool-return"
        ]
        assert [(r["tool_name"], r["content"]["pk"]) for r in returns] == [
            ("submit_workflow", 42)
        ]

    def test_it_reports_no_usage_rather_than_none(self, trace_file: Path) -> None:
        """No model request happens, but the schema stays one shape so a
        consumer can sum a column without special-casing the record kind.
        """
        from aiida_agents._trace import record_approvals

        record_approvals(Agent(TestModel()), self._spliced())

        usage = _records(trace_file)[0]["usage"]
        assert set(usage) == set(_USAGE_FIELDS)
        assert usage["input_tokens"] == 0
        assert usage["requests"] == 0

    def test_a_model_run_is_tagged_as_such(self, trace_file: Path) -> None:
        """The two kinds share the file, so both carry ``kind``."""
        _run(Agent(TestModel()))

        assert _records(trace_file)[0]["kind"] == "run"

    def test_nothing_is_written_without_the_setting(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from aiida_agents._trace import record_approvals

        monkeypatch.delenv("AIIDA_AGENTS_TRACE_FILE", raising=False)

        record_approvals(Agent(TestModel()), self._spliced())

        assert list(tmp_path.iterdir()) == []
