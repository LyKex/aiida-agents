"""Tests for cli/commands.py: the root group and the core model-facing commands."""

from __future__ import annotations

import pytest
from click.testing import CliRunner

from aiida_agents.cli import cli


def test_cli_exposes_expected_commands() -> None:
    """The top-level group lists every subcommand we ship."""
    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    for command in ("ask", "chat", "check", "config", "doctor", "mcp", "rag", "warm"):
        assert command in result.output


@pytest.mark.parametrize(
    "args",
    [
        pytest.param(["-h"], id="root"),
        pytest.param(["config", "-h"], id="group"),
        pytest.param(["ask", "-h"], id="command"),
        pytest.param(["rag", "build", "-h"], id="nested-subcommand"),
    ],
)
def test_dash_h_is_a_help_alias(args: list[str]) -> None:
    """`-h` actually renders help (not just exits 0) at the group and every level."""
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0
    assert "Show this message and exit" in result.output


@pytest.mark.parametrize(
    "command, expected_calls",
    [
        pytest.param("check", ["reachable"], id="check-probes-never-generates"),
        pytest.param("warm", ["generate"], id="warm-generates"),
    ],
)
def test_check_and_warm_use_distinct_probes(
    monkeypatch: pytest.MonkeyPatch, command: str, expected_calls: list[str]
) -> None:
    """`check` probes reachability and never generates; `warm` runs the generation
    probe that loads the model. Pins the deliberate split (a check stays cheap and
    side-effect-free): both probes are stubbed, so the recorded calls prove which
    one each command drives.
    """
    calls: list[str] = []
    monkeypatch.setattr(
        "aiida_agents.cli.commands._check_reachable",
        lambda settings: calls.append("reachable"),
    )
    monkeypatch.setattr(
        "aiida_agents.cli.commands._probe_model",
        lambda settings: calls.append("generate"),
    )
    result = CliRunner().invoke(cli, [command])
    assert result.exit_code == 0
    assert calls == expected_calls


def test_version_option_prints_version() -> None:
    """`--version` reports the installed package version and exits cleanly."""
    from importlib.metadata import version

    result = CliRunner().invoke(cli, ["--version"])
    assert result.exit_code == 0
    assert version("aiida-agents") in result.output


def test_check_reports_invalid_setting_value_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bad setting *value* is a clean CLI error, not a raw pydantic traceback.

    Regression: `check`/`warm`/`doctor` build settings outside their try, so an
    invalid `AIIDA_AGENTS_*` value used to surface as an uncaught
    `ValidationError`; now `_resolve_settings_or_fail` converts it.
    """
    from pydantic import ValidationError

    monkeypatch.setenv("AIIDA_AGENTS_PROVIDER", "bogus")
    result = CliRunner().invoke(cli, ["check"])
    assert result.exit_code == 1
    assert "Invalid configuration" in result.output
    assert "provider" in result.output
    assert not isinstance(result.exception, ValidationError)


def test_provider_flag_rejects_unknown_choice() -> None:
    """`--provider` is a `click.Choice` derived from the provider `Literal`, so a
    bad value is a clean 'invalid choice' usage error listing the real providers
    (complements the env-var path above, which pydantic validates).
    """
    result = CliRunner().invoke(cli, ["--provider", "bogus", "check"])
    assert result.exit_code == 2  # Click usage error, before any work
    assert "bogus" in result.output
    assert "ollama" in result.output  # the derived choices are listed


@pytest.mark.parametrize(
    "command, probe",
    [
        pytest.param("check", "_check_reachable", id="check"),
        pytest.param("warm", "_probe_model", id="warm"),
    ],
)
def test_probe_failure_is_diagnosed_and_exits(
    monkeypatch: pytest.MonkeyPatch, command: str, probe: str
) -> None:
    """A probe failure routes through `_diagnose_probe_failure` and exits 1,
    never a raw traceback.
    """
    from aiida_agents.cli import commands

    def _boom(settings: object) -> None:
        raise RuntimeError("endpoint down")

    diagnosed: list[str] = []
    monkeypatch.setattr(f"aiida_agents.cli.commands.{probe}", _boom)
    monkeypatch.setattr(
        commands,
        "_diagnose_probe_failure",
        lambda settings, exc: diagnosed.append(str(exc)),
    )

    result = CliRunner().invoke(cli, [command])

    assert result.exit_code == 1
    assert diagnosed == ["endpoint down"]


class _FakeResult:
    def __init__(self, output: object) -> None:
        self.output = output

    def new_messages(self) -> list[object]:
        return []

    def all_messages(self) -> list[object]:
        """No tool calls -- the grounding check reads these on every reply.

        Empty rather than absent: a fake that omits it would make the check
        raise, and making the check tolerate a missing method would let it skip
        silently in production too.
        """
        return []


def test_ask_prints_the_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    """A one-shot `ask` prints the agent's reply and exits cleanly."""
    from aiida_agents.cli import commands

    async def _fake_ask(
        agent: object, question: str, message_history: object = None
    ) -> _FakeResult:
        return _FakeResult("42 is the answer")

    monkeypatch.setattr(
        commands, "_build_agent", lambda settings, profile, agent_type: object()
    )
    monkeypatch.setattr(commands, "ask", _fake_ask)

    result = CliRunner().invoke(cli, ["ask", "what is 6 times 7"])

    assert result.exit_code == 0
    assert "42 is the answer" in result.output


@pytest.mark.parametrize(
    "argv, expected_agent",
    [
        pytest.param(["ask", "hi"], "analysis", id="default-is-analysis"),
        pytest.param(
            ["--agent", "execution", "ask", "hi"], "execution", id="long-flag"
        ),
        pytest.param(["-a", "execution", "ask", "hi"], "execution", id="short-flag"),
        pytest.param(
            ["--agent", "EXECUTION", "ask", "hi"], "execution", id="case-fold"
        ),
    ],
)
def test_agent_flag_selects_the_agent(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], expected_agent: str
) -> None:
    """`--agent`/`-a` picks which agent `_build_agent` builds (default analysis),
    case-insensitively. Pins the flag→agent_type wiring since it flips a default.
    """
    from aiida_agents.cli import commands

    captured: dict[str, str] = {}

    def _fake_build(settings: object, profile: object, agent_type: str) -> object:
        captured["agent_type"] = agent_type
        return object()

    async def _fake_ask(
        agent: object, question: str, message_history: object = None
    ) -> _FakeResult:
        return _FakeResult("ok")

    monkeypatch.setattr(commands, "_build_agent", _fake_build)
    monkeypatch.setattr(commands, "ask", _fake_ask)

    result = CliRunner().invoke(cli, argv)

    assert result.exit_code == 0
    assert captured["agent_type"] == expected_agent


def test_agent_flag_rejects_unknown_choice() -> None:
    """`--agent` is a `click.Choice`, so a bad value is a clean usage error
    listing the real agents (mirrors the `--provider` guard).
    """
    result = CliRunner().invoke(cli, ["--agent", "bogus", "ask", "hi"])
    assert result.exit_code == 2  # Click usage error, before any work
    assert "bogus" in result.output
    assert "execution" in result.output  # the derived choices are listed


def test_ask_rejects_a_deferred_write(monkeypatch: pytest.MonkeyPatch) -> None:
    """A write proposed in one-shot mode can't be approved interactively, so `ask`
    explains and exits 2 rather than silently dropping it.
    """
    from pydantic_ai.tools import DeferredToolRequests

    from aiida_agents.cli import commands

    async def _fake_ask(
        agent: object, question: str, message_history: object = None
    ) -> _FakeResult:
        return _FakeResult(DeferredToolRequests(approvals=[]))

    monkeypatch.setattr(
        commands, "_build_agent", lambda settings, profile, agent_type: object()
    )
    monkeypatch.setattr(commands, "ask", _fake_ask)

    result = CliRunner().invoke(cli, ["ask", "please submit a workflow"])

    assert result.exit_code == 2
    assert "interactive approval" in result.output


class TestAskYes:
    """`ask --yes` is what makes a headless run able to write.

    Without it a proposed write stops the run (exit 2, tested above), so a
    script, a benchmark, or CI can read a profile but never submit. The flag
    hands the *decision* to the caller and nothing else: it is the REPL's own
    approval flow that runs, so triage, auto-denial and the splice back into
    history are not reimplemented here and cannot drift.
    """

    @staticmethod
    def _spy(
        monkeypatch: pytest.MonkeyPatch, answered: bool = True
    ) -> dict[str, object]:
        """Run `ask` against a deferred write, recording how it was handled."""
        from pydantic_ai.tools import DeferredToolRequests

        from aiida_agents.cli import commands

        seen: dict[str, object] = {}

        async def _fake_ask(
            agent: object, question: str, message_history: object = None
        ) -> _FakeResult:
            return _FakeResult(DeferredToolRequests(approvals=[]))

        def _fake_approve(agent: object, result: object) -> tuple[object, bool]:
            seen["approved"] = True
            final = "submitted pk=42" if answered else DeferredToolRequests()
            return _FakeResult(final), answered

        monkeypatch.setattr(
            commands, "_build_agent", lambda settings, profile, agent_type: object()
        )
        monkeypatch.setattr(commands, "ask", _fake_ask)
        monkeypatch.setattr(commands, "approve_until_answered", _fake_approve)
        return seen

    def test_the_flag_is_advertised(self) -> None:
        """A caller (a runner, a script) checks `--yes` is supported before
        relying on it, so it has to be visible in `--help`.
        """
        result = CliRunner().invoke(cli, ["ask", "-h"])

        assert result.exit_code == 0
        assert "--yes" in result.output
        assert "--non-interactive" in result.output

    @pytest.mark.parametrize(
        "flag",
        [
            pytest.param("--yes", id="yes"),
            pytest.param("--non-interactive", id="non-interactive"),
        ],
    )
    def test_the_run_is_carried_through_and_the_answer_printed(
        self, monkeypatch: pytest.MonkeyPatch, flag: str
    ) -> None:
        """Both spellings are the same flag, and both end in an *answer*.

        Regression from the first graded run: `ask --yes` approved the agent's
        first write and then exited, so the reply was the agent's opening
        sentence and nothing was ever submitted. The run has to be carried
        through to a final reply, which is what gets printed.
        """
        seen = self._spy(monkeypatch)

        result = CliRunner().invoke(cli, ["ask", "run an scf", flag])

        assert result.exit_code == 0
        assert seen["approved"] is True
        assert "submitted pk=42" in result.output

    def test_a_spent_turn_budget_says_so(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """ "The agent stopped" and "we stopped the agent" are different facts,
        and only one of them is about the agent. The output has to distinguish
        them, or a graded run reads as an agent that gave up.
        """
        self._spy(monkeypatch, answered=False)

        result = CliRunner().invoke(cli, ["ask", "run an scf", "--yes"])

        assert result.exit_code == 0
        assert "turn budget ran out" in result.output

    def test_a_step_that_ends_in_a_write_feeds_the_next_one(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A plan step whose turn ended in an approval used to stop the plan.

        It had nothing to hand on, because the approval *was* the end of the
        turn. Now the step is carried through to an answer like any other, so
        the plan continues and the next specialist is told what the write
        produced.
        """
        from pydantic_ai.tools import DeferredToolRequests

        from aiida_agents.agents.planner import Step
        from aiida_agents.cli import commands

        prompts: list[str] = []
        outputs = iter([DeferredToolRequests(approvals=[]), "and then I analysed it"])

        async def _fake_ask(
            agent: object, question: str, message_history: object = None
        ) -> _FakeResult:
            prompts.append(question)
            return _FakeResult(next(outputs))

        monkeypatch.setattr(
            commands,
            "_resolve_plan",
            lambda agent_type, question, settings: [
                Step("execution", "import and submit"),
                Step("analysis", "report what came of it"),
            ],
        )
        monkeypatch.setattr(
            commands, "_build_agent", lambda settings, profile, agent_type: object()
        )
        monkeypatch.setattr(commands, "ask", _fake_ask)
        monkeypatch.setattr(
            commands,
            "approve_until_answered",
            lambda agent, result: (_FakeResult("imported pk=7"), True),
        )

        result = CliRunner().invoke(cli, ["ask", "run an scf", "--yes"])

        assert result.exit_code == 0
        assert len(prompts) == 2  # the plan was not cut short
        assert "imported pk=7" in prompts[1]  # and step 2 was told what happened

    def test_without_the_flag_nothing_is_approved(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The default is untouched: the approval flow is never entered, and the
        run still stops with the exit code and message it has today.
        """
        seen = self._spy(monkeypatch)

        result = CliRunner().invoke(cli, ["ask", "submit a workflow"])

        assert result.exit_code == 2
        assert "approved" not in seen
        assert "interactive approval" in result.output


def test_ask_reports_a_provider_failure_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A provider error is a clean CLI message, not a raw traceback.

    Regression from end-to-end testing: `chat` already caught this at its own
    boundary, but `ask` ran the agent unguarded, so a free-tier router
    returning malformed tool-call JSON (ModelHTTPError) reached the user as a
    Python traceback.
    """
    from aiida_agents.cli import commands

    async def _boom(
        agent: object, question: str, message_history: object = None
    ) -> object:
        raise RuntimeError("upstream returned malformed tool-call JSON")

    monkeypatch.setattr(
        commands, "_build_agent", lambda settings, profile, agent_type: object()
    )
    monkeypatch.setattr(commands, "ask", _boom)

    result = CliRunner().invoke(cli, ["ask", "anything"])

    assert result.exit_code == 1
    assert "Agent run failed" in result.output
    assert "malformed tool-call JSON" in result.output
    # Converted, not leaked as an uncaught traceback.
    assert not isinstance(result.exception, RuntimeError)


class TestChatStartup:
    """What `chat` builds before the REPL takes over.

    Regression from end-to-end testing: `chat` eagerly built one agent from
    ``--agent`` before starting the loop, which made the documented default
    entry point -- plain `aiida-agents chat`, whose ``--agent`` is ``auto`` --
    crash on startup, because "auto" is a routing decision and not an agent
    ``_build_agent`` can build. Every user of the default hit it immediately.
    """

    @staticmethod
    def _spy(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
        """Run `chat` without a terminal, recording what it built and passed."""
        from aiida_agents.cli import commands

        seen: dict[str, object] = {}

        def _build(settings: object, profile: object, agent_type: str) -> object:
            seen["built"] = agent_type
            return f"agent:{agent_type}"

        def _repl(agent: object, settings: object, **kwargs: object) -> None:
            seen["agent"] = agent
            seen["agent_type"] = kwargs.get("agent_type")

        monkeypatch.setattr(commands, "_build_agent", _build)
        monkeypatch.setattr(commands, "_run_repl", _repl)
        return seen

    def test_auto_builds_no_agent_up_front(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The crash itself: nothing may ask _build_agent for "auto"."""
        seen = self._spy(monkeypatch)

        result = CliRunner().invoke(cli, ["chat"])

        assert result.exit_code == 0
        assert "built" not in seen

    def test_auto_hands_the_repl_no_agent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The REPL routes each question and builds that specialist on first use."""
        seen = self._spy(monkeypatch)

        CliRunner().invoke(cli, ["chat"])

        assert seen["agent"] is None
        assert seen["agent_type"] == "auto"

    def test_a_named_specialist_is_still_built_before_the_loop(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Fixing auto must not cost `-a analysis` its startup failure."""
        seen = self._spy(monkeypatch)

        CliRunner().invoke(cli, ["-a", "analysis", "chat"])

        assert seen["built"] == "analysis"
        assert seen["agent"] == "agent:analysis"


class TestSandboxCommands:
    """The `sandbox` group: set up the read-only profile, and verify it."""

    def test_the_group_is_registered(self) -> None:
        result = CliRunner().invoke(cli, ["--help"])

        assert "sandbox" in result.output

    def test_init_refuses_a_non_postgres_profile(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """There is no role to restrict, so pretending to help would mislead."""
        from aiida_agents.cli import sandbox as sandbox_cli

        class _Profile:
            name = "sqlite-profile"
            storage_config: dict[str, str] = {}

        class _Config:
            def get_profile(self, _name: object) -> _Profile:
                return _Profile()

        monkeypatch.setattr("aiida.manage.configuration.get_config", lambda: _Config())
        monkeypatch.setattr(sandbox_cli, "secrets", __import__("secrets"))

        result = CliRunner().invoke(cli, ["sandbox", "init"])

        assert result.exit_code != 0
        assert "PostgreSQL" in result.output

    def test_check_exits_nonzero_when_a_profile_can_write(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A writable profile must fail the command, not merely be mentioned."""
        from aiida_agents.sandbox.setup import ReadOnlyCheck

        monkeypatch.setattr(
            "aiida_agents.sandbox.setup.verify_read_only",
            lambda profile, timeout=60.0: ReadOnlyCheck(False, "role CAN insert"),
        )

        result = CliRunner().invoke(cli, ["sandbox", "check"])

        assert result.exit_code == 1
        assert "CAN insert" in result.output

    def test_check_passes_a_read_only_profile(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from aiida_agents.sandbox.setup import ReadOnlyCheck

        monkeypatch.setattr(
            "aiida_agents.sandbox.setup.verify_read_only",
            lambda profile, timeout=60.0: ReadOnlyCheck(True, "cannot insert"),
        )

        result = CliRunner().invoke(cli, ["sandbox", "check"])

        assert result.exit_code == 0
