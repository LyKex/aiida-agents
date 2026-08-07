"""Regression tests for the HITL enforcement on submit_workflow.

These tests prove the agent half of the structural guarantee from ADR-08
(docs/adr/08-human-in-the-loop-before-writes.md): on the agent path there is
no way to submit to AiiDA without passing through human confirmation. The
other half -- that the standalone MCP server never exposes the write tool at
all -- is covered in tests/mcp/test_server.py.

Two invariants are tested:
1. submit_workflow is registered with requires_approval=True — the agent
   framework will never execute it inline; it always pauses for approval.
2. submit_workflow inputs are resolved and validated before the user is
   asked: invalid submissions are denied straight back to the model, only
   valid ones reach the confirmation prompt (via _triage_submissions).
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from aiida import orm
from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai.tools import DeferredToolRequests, ToolDenied

from aiida_agents.agents import get_agent
from aiida_agents.agents._errors import RetryOnToolError
from aiida_agents.agents.analysis import _READ_TOOLS
from aiida_agents.cli.hitl import _handle_deferred, _triage_submissions

# Derived from the single source of truth in analysis.get_agent, so this tracks
# the registered read tools instead of duplicating their names by hand.
READ_TOOL_NAMES = frozenset(tool.__name__ for tool in _READ_TOOLS)


class TestSubmitWorkflowRequiresApproval:
    def test_every_execution_write_tool_is_approval_gated(self) -> None:
        """The Execution agent's write tools are approval-gated, and nothing else is.

        Approval-capable tools live in the agent's function toolset (populated
        by ``tool_plain``); read tools sit in a separate plain toolset with no
        approval mechanism. Asserting the whole set, not just membership, means
        a further write tool added without ``requires_approval`` fails here too.
        """
        function_toolset = get_agent("execution")._function_toolset
        # Both tools that touch the database: the submission itself, and the
        # structure import that writes a StructureData from a file on disk.
        assert set(function_toolset.tools) == {
            "execute_workflow_spec",
            "execute_workflow_batch",
            "import_structure",
        }
        for name in (
            "execute_workflow_spec",
            "execute_workflow_batch",
            "import_structure",
        ):
            assert function_toolset.tools[name].requires_approval is True

    def test_analysis_agent_holds_no_write_tool(self) -> None:
        """The Analysis agent is read-only: submission is the Execution agent's.

        Nothing is registered via ``tool_plain`` at all, so no write tool can
        reach the database from this agent, gated or otherwise.
        """
        assert set(get_agent("analysis")._function_toolset.tools) == set()

    def test_read_tools_match_the_registered_set(self, without_plugins: None) -> None:
        """The read toolset is exactly ``_READ_TOOLS``, and no write tool leaks
        into it, an ungated write tool here would bypass approval.
        """
        agent = get_agent()
        retry = next(ts for ts in agent.toolsets if isinstance(ts, RetryOnToolError))
        read_toolset = retry.wrapped
        assert isinstance(read_toolset, FunctionToolset)
        assert set(read_toolset.tools) == READ_TOOL_NAMES
        assert "submit_workflow" not in read_toolset.tools
        assert "execute_workflow_spec" not in read_toolset.tools


MULTIPLY_ADD = "core.arithmetic.multiply_add"

# A minimal 2-atom silicon CIF, enough for ASE to parse into a structure.
_SILICON_CIF = """data_silicon
_cell_length_a 3.8
_cell_length_b 3.8
_cell_length_c 3.8
_cell_angle_alpha 90.0
_cell_angle_beta 90.0
_cell_angle_gamma 90.0
_symmetry_space_group_name_H-M 'P 1'
loop_
_atom_site_label
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Si1 0.0 0.0 0.0
Si2 0.5 0.5 0.5
"""


class TestSubmissionArgs:
    """Both write tools reduce to the same ``(entry_point, inputs)`` pair, but
    ``execute_workflow_spec`` nests them under ``validated_spec`` while
    ``submit_workflow`` carries them at the top level.
    """

    def test_submit_workflow_reads_top_level_args(self) -> None:
        from aiida_agents.cli.hitl import _submission_args

        call = ToolCallPart(
            tool_name="submit_workflow",
            args={"entry_point": MULTIPLY_ADD, "inputs": {"x": 1}},
            tool_call_id="c1",
        )
        assert _submission_args(call) == (MULTIPLY_ADD, {"x": 1})

    def test_execute_workflow_spec_reads_nested_spec(self) -> None:
        from aiida_agents.cli.hitl import _submission_args

        call = ToolCallPart(
            tool_name="execute_workflow_spec",
            args={
                "validated_spec": {
                    "workflow_type": "aiida.workflows:PwRelaxWorkChain",
                    "inputs": {"structure": 1},
                }
            },
            tool_call_id="c1",
        )
        assert _submission_args(call) == (
            "aiida.workflows:PwRelaxWorkChain",
            {"structure": 1},
        )

    def test_execute_workflow_spec_missing_spec_yields_empty(self) -> None:
        """A malformed payload yields empty values, which _prepare_submission
        then rejects with an actionable message (rather than raising here).
        """
        from aiida_agents.cli.hitl import _submission_args

        call = ToolCallPart(
            tool_name="execute_workflow_spec", args={}, tool_call_id="c1"
        )
        assert _submission_args(call) == ("", {})


class TestTriageSubmissions:
    """Inputs are resolved and validated before the user is asked: invalid
    submissions are denied straight back to the model, valid ones are queued
    for confirmation. This is the decision the deferred path used to skip.
    """

    @staticmethod
    def _pending(*calls: ToolCallPart) -> DeferredToolRequests:
        return DeferredToolRequests(approvals=list(calls))

    def test_invalid_submission_is_denied_without_prompting(self) -> None:
        call = ToolCallPart(
            tool_name="submit_workflow",
            args={"entry_point": MULTIPLY_ADD, "inputs": {"x": 1, "y": 2}},
            tool_call_id="c1",
        )
        auto, previews = _triage_submissions(self._pending(call))

        assert previews == []  # the user is never bothered with invalid inputs
        assert set(auto) == {"c1"}
        assert isinstance(auto["c1"], ToolDenied)
        assert "submit_workflow again" in auto["c1"].message

    def test_valid_submission_is_queued_for_the_user(
        self, arithmetic_add_code: orm.InstalledCode
    ) -> None:
        call = ToolCallPart(
            tool_name="submit_workflow",
            args={
                "entry_point": MULTIPLY_ADD,
                "inputs": {
                    "x": 2,
                    "y": 3,
                    "z": 4,
                    "code": {"pk": arithmetic_add_code.pk},
                },
            },
            tool_call_id="c1",
        )
        auto, previews = _triage_submissions(self._pending(call))

        assert auto == {}
        assert len(previews) == 1
        preview_call, process_class, resolved, _batch = previews[0]
        assert preview_call.tool_call_id == "c1"
        from aiida.plugins import WorkflowFactory

        assert process_class is WorkflowFactory(MULTIPLY_ADD)
        assert resolved is not None
        assert isinstance(resolved["x"], orm.Int) and resolved["x"].value == 2

    def test_non_submit_approval_falls_through_to_the_user(self) -> None:
        """Any other approval-gated tool is shown to the user with raw args."""
        call = ToolCallPart(tool_name="other_tool", args={}, tool_call_id="c2")
        auto, previews = _triage_submissions(self._pending(call))

        assert auto == {}
        from aiida_agents.cli.hitl import _Preview

        assert previews == [_Preview(call, None, None)]

    def test_invalid_execute_workflow_spec_is_denied_naming_its_tool(self) -> None:
        """The execution agent's write tool goes through the same triage: an
        invalid one is denied without prompting, and the denial names the tool
        the model must retry (execute_workflow_spec, not submit_workflow).
        """
        call = ToolCallPart(
            tool_name="execute_workflow_spec",
            args={
                "validated_spec": {
                    "workflow_type": MULTIPLY_ADD,
                    "inputs": {"x": 1, "y": 2},  # missing z / code
                }
            },
            tool_call_id="c1",
        )
        auto, previews = _triage_submissions(self._pending(call))

        assert previews == []
        assert isinstance(auto["c1"], ToolDenied)
        assert "execute_workflow_spec again" in auto["c1"].message

    def test_valid_execute_workflow_spec_is_queued_for_the_user(
        self, arithmetic_add_code: orm.InstalledCode
    ) -> None:
        """A valid execute_workflow_spec resolves through its nested spec and
        reaches the confirmation prompt, exactly like submit_workflow.
        """
        call = ToolCallPart(
            tool_name="execute_workflow_spec",
            args={
                "validated_spec": {
                    "workflow_type": MULTIPLY_ADD,
                    "inputs": {
                        "x": 2,
                        "y": 3,
                        "z": 4,
                        "code": {"pk": arithmetic_add_code.pk},
                    },
                }
            },
            tool_call_id="c1",
        )
        auto, previews = _triage_submissions(self._pending(call))

        assert auto == {}
        assert len(previews) == 1
        _, process_class, resolved, _batch = previews[0]
        from aiida.plugins import WorkflowFactory

        assert process_class is WorkflowFactory(MULTIPLY_ADD)
        assert resolved is not None
        assert isinstance(resolved["x"], orm.Int) and resolved["x"].value == 2


def _approval_agent(*fns: Callable[..., Any]) -> Agent:
    """A real agent with ``fns`` registered as approval-gated write tools."""
    agent: Agent = Agent(TestModel(), output_type=(str, DeferredToolRequests))
    for fn in fns:
        agent.tool_plain(requires_approval=True)(fn)
    return agent


def test_run_approvals_records_one_outcome_per_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each approval gets exactly one outcome, keyed by its tool-call id: an
    auto-denied input carries its denial, a tool the agent has no function for is
    skipped, a raising submission records its error, and a successful one records
    the run result.
    """
    from aiida_agents.cli.hitl import _Preview, _run_approvals

    def _fake_run_submission(
        entry_point: str, process_class: object, resolved: object
    ) -> dict[str, object]:
        if entry_point == "boom":
            raise RuntimeError("submit exploded")
        return {"workflow": entry_point, "pk": 7, "state": "created"}

    monkeypatch.setattr(
        "aiida_agents.tools.execution.submit._run_submission", _fake_run_submission
    )

    ok = ToolCallPart(
        tool_name="submit_workflow",
        args={"entry_point": "core.arithmetic.add"},
        tool_call_id="ok",
    )
    err = ToolCallPart(
        tool_name="submit_workflow", args={"entry_point": "boom"}, tool_call_id="err"
    )
    other = ToolCallPart(tool_name="other", args={}, tool_call_id="skip")
    previews = [
        _Preview(ok, object(), {"x": 1}),
        _Preview(err, object(), {"x": 1}),
        _Preview(other, None, None),  # the agent has no such tool -> unrunnable
    ]

    outcomes = _run_approvals(
        _approval_agent(), previews, {"denied": ToolDenied("bad inputs")}
    )

    assert outcomes == {
        "denied": {"rejected": "bad inputs"},
        "ok": {"workflow": "core.arithmetic.add", "pk": 7, "state": "created"},
        "err": {"error": "submit exploded"},
        "skip": {"skipped": "other"},
    }


class TestNonSubmitWriteToolsRun:
    """A write tool that isn't a submission must actually run once approved.

    Regression: the approval flow only knew how to execute ``submit_workflow``,
    so any other approval-gated tool (a plugin's write tool) was previewed, the
    user approved it, and it was then silently dropped as "not an executable
    submission" -- the worst outcome, since the user believes they approved
    something that never ran.
    """

    def test_approved_plugin_write_tool_is_executed(self) -> None:
        from aiida_agents.cli.hitl import _Preview, _run_approvals

        ran: list[int] = []

        def plugin_write(x: int) -> str:
            """A plugin's write tool."""
            ran.append(x)
            return f"wrote {x}"

        call = ToolCallPart(tool_name="plugin_write", args={"x": 7}, tool_call_id="c1")
        outcomes = _run_approvals(
            _approval_agent(plugin_write), [_Preview(call, None, None)], {}
        )

        assert ran == [7]  # it really ran, with the model's arguments
        assert outcomes == {"c1": "wrote 7"}

    def test_raising_plugin_write_tool_records_its_error(self) -> None:
        """A failing plugin tool is reported back to the model, not fatal."""
        from aiida_agents.cli.hitl import _Preview, _run_approvals

        def plugin_write() -> str:
            """A plugin's write tool."""
            raise RuntimeError("plugin exploded")

        call = ToolCallPart(tool_name="plugin_write", args={}, tool_call_id="c1")
        outcomes = _run_approvals(
            _approval_agent(plugin_write), [_Preview(call, None, None)], {}
        )

        assert outcomes == {"c1": {"error": "plugin exploded"}}

    def test_async_write_tool_is_awaited_not_left_as_a_coroutine(self) -> None:
        """An async write tool runs to completion, rather than the approval flow
        storing its un-awaited coroutine as the "result".

        ``AgentTool.fn`` is any callable and pydantic-ai supports coroutines, so
        a plugin may well contribute an async write tool. Calling it without
        awaiting reproduces the very bug this module fixes: approved by the
        user, never actually run.
        """
        from aiida_agents.cli.hitl import _Preview, _run_approvals

        ran: list[int] = []

        async def plugin_write_async(x: int) -> str:
            """A plugin's async write tool."""
            ran.append(x)
            return f"wrote {x}"

        call = ToolCallPart(
            tool_name="plugin_write_async", args={"x": 9}, tool_call_id="c1"
        )
        outcomes = _run_approvals(
            _approval_agent(plugin_write_async), [_Preview(call, None, None)], {}
        )

        assert ran == [9]
        assert outcomes == {"c1": "wrote 9"}


class TestImportStructureRunsOnApproval:
    """The concrete case that made this bug reachable in shipped code.

    ``import_structure`` is an approval-gated write tool that is *not* a
    submission, so before this fix it was previewed, approved, and then dropped
    with ``{"skipped": "import_structure"}`` -- the user was told nothing, and
    no structure was ever created.
    """

    def test_approved_import_structure_actually_imports(self, tmp_path: Path) -> None:
        from aiida_agents.cli.hitl import _Preview, _run_approvals, _triage_submissions

        pytest.importorskip("ase", reason="needs ASE to parse the structure file")

        path = tmp_path / "si.cif"
        path.write_text(_SILICON_CIF)

        call = ToolCallPart(
            tool_name="import_structure",
            args={"filepath": str(path)},
            tool_call_id="c1",
        )
        # Triage leaves a non-submission unenriched: this is exactly the shape
        # that used to fall through to "not an executable submission".
        auto, previews = _triage_submissions(DeferredToolRequests(approvals=[call]))

        assert previews == [_Preview(call, None, None)]

        outcomes = _run_approvals(get_agent("execution"), previews, auto)

        result = outcomes["c1"]
        assert "skipped" not in result, "the approved import was silently dropped"
        # It really wrote a node, not just reported success.
        loaded = orm.load_node(result["pk"])
        assert isinstance(loaded, orm.StructureData)
        assert loaded.is_stored


def test_splice_outcomes_appends_one_tool_return_per_approval() -> None:
    """Every approval's outcome returns as its own ToolReturnPart, so the next
    turn has no unanswered tool call for pydantic-ai to reject.
    """
    from aiida_agents.cli.hitl import _splice_outcomes

    prior = ModelRequest(parts=[])
    call_a = ToolCallPart(tool_name="submit_workflow", args={}, tool_call_id="a")
    call_b = ToolCallPart(tool_name="submit_workflow", args={}, tool_call_id="b")
    pending = DeferredToolRequests(approvals=[call_a, call_b])

    class _Result:
        def all_messages(self) -> list[ModelMessage]:
            return [prior]

    spliced = _splice_outcomes(
        _Result(), pending, {"a": {"pk": 1}, "b": {"skipped": "x"}}
    )

    assert spliced[0] is prior
    added = spliced[1]
    assert isinstance(added, ModelRequest)
    returns = [part for part in added.parts if isinstance(part, ToolReturnPart)]
    assert len(returns) == len(added.parts)  # every part is a tool return
    assert [(part.tool_call_id, part.content) for part in returns] == [
        ("a", {"pk": 1}),
        ("b", {"skipped": "x"}),
    ]


class TestConfirmAndRun:
    @pytest.mark.parametrize("mode", ["declined", "ctrl-c-abort"])
    def test_cancel_runs_nothing(
        self, monkeypatch: pytest.MonkeyPatch, mode: str
    ) -> None:
        """Declining, or Ctrl-C/Ctrl-D at the prompt (click.Abort), returns the
        pre-turn history unchanged and never runs a submission.
        """
        import rich_click

        from aiida_agents.cli import hitl

        def _confirm(*args: object, **kwargs: object) -> bool:
            if mode == "ctrl-c-abort":
                raise rich_click.Abort
            return False

        submitted: list[int] = []

        def _record(previews: object, auto: object) -> dict[str, object]:
            submitted.append(1)
            return {}

        monkeypatch.setattr(hitl, "_print_previews", lambda previews: None)
        monkeypatch.setattr(rich_click, "confirm", _confirm)
        monkeypatch.setattr(hitl, "_run_approvals", _record)

        history: list[ModelMessage] = []
        out = hitl._confirm_and_run(
            _approval_agent(), None, DeferredToolRequests(approvals=[]), {}, [], history
        )

        assert out is history
        assert submitted == []

    def test_proceed_runs_then_splices(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """On approval the outcomes are computed then spliced into history."""
        import rich_click

        from aiida_agents.cli import hitl

        spliced: list[ModelMessage] = [ModelRequest(parts=[])]
        monkeypatch.setattr(hitl, "_print_previews", lambda previews: None)
        monkeypatch.setattr(rich_click, "confirm", lambda *a, **k: True)
        monkeypatch.setattr(
            hitl, "_run_approvals", lambda agent, previews, auto: {"id": {"pk": 1}}
        )
        monkeypatch.setattr(
            hitl, "_splice_outcomes", lambda result, pending, outcomes: spliced
        )

        out = hitl._confirm_and_run(
            _approval_agent(), None, DeferredToolRequests(approvals=[]), {}, [], []
        )

        assert out is spliced


def test_print_previews_shows_resolved_submission_and_raw_fallback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A resolved submission shows its entry point and formatted inputs; any other
    approval-gated tool falls back to its raw args.
    """
    from aiida_agents.cli import hitl
    from aiida_agents.cli.hitl import _Preview

    monkeypatch.setattr(
        "aiida_agents.tools.execution.submit._format_resolved_inputs",
        lambda resolved: "INPUTS",
    )

    submit = ToolCallPart(
        tool_name="submit_workflow",
        args={"entry_point": "core.arithmetic.add"},
        tool_call_id="s",
    )
    other = ToolCallPart(tool_name="other", args={"k": "v"}, tool_call_id="o")
    hitl._print_previews(
        [_Preview(submit, object(), {"x": 1}), _Preview(other, None, None)]
    )

    out = capsys.readouterr().out
    assert "core.arithmetic.add" in out
    assert "INPUTS" in out
    assert "other" in out
    assert "{'k': 'v'}" in out  # raw args shown for the non-submit tool


class _DeferredResult:
    """The shape ``_handle_deferred`` reads off an ``AgentRunResult``.

    Only ``output`` (the pending approvals) and ``all_messages()`` (what the
    outcomes are spliced onto) are touched, so a stand-in keeps these tests off
    a real provider while still exercising the real approval flow.
    """

    def __init__(self, pending: DeferredToolRequests) -> None:
        self.output = pending

    def all_messages(self) -> list[ModelMessage]:
        return []


class TestHeadlessApproval:
    """``assume_yes`` answers the confirmation prompt in advance and changes
    nothing else. It is what ``ask --yes`` drives, so a headless run must reach
    the database through the same triage, execution and splice as the REPL --
    not through a second implementation that could drift from it.
    """

    @staticmethod
    def _write_tool(ran: list[int]) -> Callable[[int], str]:
        def plugin_write(x: int) -> str:
            """A plugin's write tool."""
            ran.append(x)
            return f"wrote {x}"

        return plugin_write

    def test_the_approved_tool_runs_without_a_prompt(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No terminal is consulted: ``click.confirm`` is never called."""

        def _no_prompt(*args: object, **kwargs: object) -> bool:
            raise AssertionError("a headless run must not prompt")

        monkeypatch.setattr("aiida_agents.cli.hitl.click.confirm", _no_prompt)
        ran: list[int] = []
        call = ToolCallPart(tool_name="plugin_write", args={"x": 3}, tool_call_id="c1")

        _handle_deferred(
            _approval_agent(self._write_tool(ran)),
            _DeferredResult(DeferredToolRequests(approvals=[call])),
            [],
            assume_yes=True,
        )

        assert ran == [3]

    def test_the_outcome_is_spliced_back_into_history(self) -> None:
        """Same splice as the REPL's: the tool return the model never saw is
        appended, so the submission stays in context and no tool call is left
        unanswered.
        """
        ran: list[int] = []
        call = ToolCallPart(tool_name="plugin_write", args={"x": 5}, tool_call_id="c1")

        history = _handle_deferred(
            _approval_agent(self._write_tool(ran)),
            _DeferredResult(DeferredToolRequests(approvals=[call])),
            [],
            assume_yes=True,
        )

        returns = [
            part
            for message in history
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        ]
        assert [(p.tool_name, p.tool_call_id, p.content) for p in returns] == [
            ("plugin_write", "c1", "wrote 5")
        ]

    def test_an_invalid_submission_is_still_refused_to_the_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``--yes`` approves; it does not validate. An unresolvable submission
        never reaches the database -- it is denied back to the agent to correct,
        exactly as in a REPL session.
        """
        rerun_with: list[dict[str, Any]] = []

        def _fake_rerun(
            agent: Agent,
            result: Any,
            pending: DeferredToolRequests,
            auto: dict[str, Any],
        ) -> Any:
            rerun_with.append(auto)
            return _DeferredResult(DeferredToolRequests(approvals=[]))

        monkeypatch.setattr("aiida_agents.cli.hitl._rerun_with_denials", _fake_rerun)
        call = ToolCallPart(
            tool_name="submit_workflow",
            args={"entry_point": MULTIPLY_ADD, "inputs": {"x": 1, "y": 2}},
            tool_call_id="c1",
        )

        _handle_deferred(
            _approval_agent(),
            _DeferredResult(DeferredToolRequests(approvals=[call])),
            [],
            assume_yes=True,
        )

        assert [isinstance(auto["c1"], ToolDenied) for auto in rerun_with] == [True]

    def test_without_it_the_prompt_still_decides(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The default is unchanged: the user is asked, and a "no" runs nothing."""
        monkeypatch.setattr(
            "aiida_agents.cli.hitl.click.confirm", lambda *a, **k: False
        )
        ran: list[int] = []
        call = ToolCallPart(tool_name="plugin_write", args={"x": 3}, tool_call_id="c1")

        history = _handle_deferred(
            _approval_agent(self._write_tool(ran)),
            _DeferredResult(DeferredToolRequests(approvals=[call])),
            [],
        )

        assert ran == []
        assert history == []


class TestApproveUntilAnswered:
    """A headless run has to be carried through to an answer.

    Regression from the first graded benchmark run: `ask --yes` approved the
    agent's first write -- an `import_structure` -- and then exited, because
    `_handle_deferred` ends the turn where the REPL's human would type the next
    one. The reply was the agent's opening sentence, nothing was submitted, and
    the whole run lasted under a minute. Any task whose first write is not its
    last could never finish.
    """

    @staticmethod
    def _scripted_agent(script: list[ModelResponse], ran: list[str]) -> Agent:
        """An agent that plays ``script`` one response per model request.

        A real ``FunctionModel`` and real approval-gated tools, so the tools are
        actually deferred, actually run through ``_run_approvals``, and their
        returns actually reach the next model request -- the whole point being
        that the model gets to see what its write produced.
        """
        from pydantic_ai.models.function import AgentInfo, FunctionModel

        turns = iter(script)

        def _play(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return next(turns)

        agent: Agent = Agent(
            FunctionModel(_play), output_type=(str, DeferredToolRequests)
        )

        @agent.tool_plain(requires_approval=True)
        def import_structure(filepath: str) -> str:
            """Import a structure."""
            ran.append(f"import:{filepath}")
            return "pk=1"

        @agent.tool_plain(requires_approval=True)
        def add_to_group(pk: int, label: str) -> str:
            """Put a node in a group."""
            ran.append(f"group:{pk}:{label}")
            return "group_pk=2"

        return agent

    @staticmethod
    def _call(name: str, args: dict[str, Any], call_id: str) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart(name, args, tool_call_id=call_id)])

    @staticmethod
    def _text(text: str) -> ModelResponse:
        return ModelResponse(parts=[TextPart(text)])

    def test_two_writes_in_sequence_both_run(self) -> None:
        """The second write only exists because the first one's result came
        back: this is the round the old code never reached.
        """
        from aiida_agents.cli.hitl import approve_until_answered

        ran: list[str] = []
        agent = self._scripted_agent(
            [
                self._call("import_structure", {"filepath": "si.cif"}, "c1"),
                self._call("add_to_group", {"pk": 1, "label": "bench"}, "c2"),
                self._text("Imported pk=1 and added it to group bench."),
            ],
            ran,
        )
        first = asyncio.run(agent.run("import si.cif then group it"))

        result, answered = approve_until_answered(agent, first)

        assert ran == ["import:si.cif", "group:1:bench"]
        assert answered is True
        assert result.output == "Imported pk=1 and added it to group bench."

    def test_the_agent_sees_what_its_write_produced(self) -> None:
        """The outcome is spliced into the history the next request is built
        from, so the model can act on the pk it just created rather than
        guessing one.
        """
        from aiida_agents.cli.hitl import approve_until_answered

        ran: list[str] = []
        agent = self._scripted_agent(
            [
                self._call("import_structure", {"filepath": "si.cif"}, "c1"),
                self._text("done"),
            ],
            ran,
        )
        first = asyncio.run(agent.run("import si.cif"))

        result, _ = approve_until_answered(agent, first)

        returns = [
            part
            for message in result.all_messages()
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        ]
        assert ("import_structure", "pk=1") in [
            (part.tool_name, part.content) for part in returns
        ]

    def test_a_model_that_only_proposes_writes_hits_the_budget(self) -> None:
        """Nobody is watching a headless run, and every round costs tokens, so
        a model that never stops proposing is stopped -- and the caller is told
        that it was stopped, not that it finished.
        """
        from itertools import count

        from aiida_agents.cli.hitl import _MAX_HEADLESS_TURNS, approve_until_answered

        ran: list[str] = []
        ids = count()
        agent = self._scripted_agent(
            [
                self._call("import_structure", {"filepath": "si.cif"}, f"c{next(ids)}")
                for _ in range(_MAX_HEADLESS_TURNS + 5)
            ],
            ran,
        )
        first = asyncio.run(agent.run("keep importing"))

        result, answered = approve_until_answered(agent, first)

        assert answered is False
        assert isinstance(result.output, DeferredToolRequests)
        assert len(ran) == _MAX_HEADLESS_TURNS

    def test_an_answer_on_the_first_turn_is_returned_untouched(self) -> None:
        """Nothing to approve, nothing to resume: the common read-only run must
        not pay for this loop.
        """
        from aiida_agents.cli.hitl import approve_until_answered

        agent = self._scripted_agent([self._text("42")], [])
        first = asyncio.run(agent.run("what is 6 times 7"))

        result, answered = approve_until_answered(agent, first)

        assert (result.output, answered) == ("42", True)


class TestWritesSurviveAToolCallOnAnotherThread:
    """An approved write must not depend on which thread ran the tools before it.

    AiiDA's storage hands out a SQLAlchemy ``scoped_session`` -- one per thread
    -- but caches the profile's default user on the backend, shared by all of
    them. ``Node.__init__`` resolves that user, so a read tool that merely
    *constructs* a node (``build_workflow_inputs``, and any
    ``get_builder_from_protocol`` behind it) binds it to whichever thread it ran
    on. pydantic-ai runs sync tools on a worker thread, so every later write
    then failed::

        Object '<DbUser at 0x...>' is already attached to session '1' (this is '2')

    A graded run hit this four approval rounds in a row and died when a tool
    exhausted its retries. It had passed testing because the write happened to
    come first, which binds the user to the main thread and is harmless.
    """

    @staticmethod
    def _cached_user_session() -> object:
        """Which session AiiDA's cached default user is currently attached to.

        Private attributes on purpose: this is the precondition that makes the
        test mean anything, and asserting it is what stops the test from
        passing on a profile where the hazard was never set up. The previous
        pseudo-family test was vacuous in exactly that way.
        """
        from aiida.manage import get_manager
        from sqlalchemy.orm import object_session

        # ``Any``: the SQLAlchemy model behind a user, and the backend's
        # per-thread session, are implementation detail that aiida-core's typed
        # front-end deliberately does not expose.
        storage: Any = get_manager().get_profile_storage()
        cached: Any = storage._default_user
        if cached is None:
            return None
        return object_session(cached.backend_entity.bare_model)

    @staticmethod
    def _main_thread_session() -> object:
        from aiida.manage import get_manager

        storage: Any = get_manager().get_profile_storage()
        return storage.get_session()

    def test_a_write_survives_a_default_user_bound_on_a_worker_thread(self) -> None:
        from concurrent.futures import ThreadPoolExecutor

        from aiida.manage import get_manager

        from aiida_agents.cli.hitl import _handle_deferred

        stored: list[int] = []

        def store_marker(text: str) -> int:
            """A write tool: stores a node."""
            node = orm.Dict(dict={"marker": text}).store()
            assert node.pk is not None
            stored.append(node.pk)
            return int(node.pk)

        agent = _approval_agent(store_marker)
        call = ToolCallPart(
            tool_name="store_marker", args={"text": "hi"}, tool_call_id="c1"
        )

        # Drop the cached user so the *worker* is the thread that resolves it,
        # which is the production ordering: read tools run before the write.
        get_manager().get_profile_storage().reset_default_user()

        # The pool stays open across the write. pydantic-ai's worker thread is
        # alive for the whole agent run and scoped_session keeps that thread's
        # session while it lives; letting the pool shut down first releases the
        # session and hides the bug.
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(lambda: orm.Dict(dict={"built": True})).result()

            # The hazard is really set up: the cached user belongs to a session
            # that is not this thread's.
            bound = self._cached_user_session()
            assert bound is not None
            assert bound is not self._main_thread_session()

            _handle_deferred(
                agent,
                _DeferredResult(DeferredToolRequests(approvals=[call])),
                [],
                assume_yes=True,
            )

        assert len(stored) == 1
        assert orm.load_node(stored[0]).get_dict() == {"marker": "hi"}
