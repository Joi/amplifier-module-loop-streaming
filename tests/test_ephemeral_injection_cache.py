"""
Ephemeral injection prompt-cache contract (kata amplifier-bundle-joi#9v3w).

Ephemeral hook injections must be appended as SEPARATE trailing messages
tagged metadata={"ephemeral": True} so providers can keep prompt-cache
breakpoints on the last REAL history message. In particular they must NEVER
string-concatenate into the last tool-result message: mutating the bytes of a
real history message busts the provider prompt cache at that message on the
next request.

Covers:
  E1 - _ephemeral_message helper builds a tagged message (role default system)
  E2 - provider:request ephemeral injection arrives as separate tagged message
  E3 - injection is never persisted to context history
  E4 - append_to_last_tool_result no longer mutates the tool-result message
  E5 - pending (tool:post-style) injections arrive as separate tagged messages
"""

from __future__ import annotations

import pytest


class MockHookResult:
    """Minimal hook result - pass through, no deny, no injection."""

    action = "pass"
    reason = None
    ephemeral = False
    context_injection = None
    context_injection_role = "user"
    append_to_last_tool_result = False
    data = None


class InjectingHookResult:
    """Hook result carrying an ephemeral context injection."""

    action = "inject_context"
    reason = None
    ephemeral = True
    data = None

    def __init__(
        self,
        content: str,
        role: str = "system",
        append_to_last_tool_result: bool = False,
    ) -> None:
        self.context_injection = content
        self.context_injection_role = role
        self.append_to_last_tool_result = append_to_last_tool_result


class MockHooks:
    """Emits a configurable result for chosen events, pass-through otherwise."""

    def __init__(self, results_by_event: dict | None = None) -> None:
        self.emitted: list[tuple[str, dict]] = []
        self._results_by_event = results_by_event or {}

    async def emit(self, event_name: str, payload: dict | None = None):
        self.emitted.append((event_name, payload or {}))
        return self._results_by_event.get(event_name, MockHookResult())


class MockContext:
    def __init__(self, seed: list[dict] | None = None) -> None:
        self._messages: list[dict] = list(seed or [])

    async def add_message(self, msg: dict) -> None:
        self._messages.append(msg)

    async def get_messages_for_request(self, provider=None) -> list[dict]:
        return list(self._messages)


class MockCancellation:
    is_cancelled = False
    is_immediate = False
    state = "running"

    def register_tool_start(self, tool_call_id: str, display_name: str) -> None:
        pass

    def register_tool_complete(self, tool_call_id: str) -> None:
        pass

    async def trigger_callbacks(self) -> None:
        pass


class MockCoordinator:
    def __init__(self) -> None:
        self.cancellation = MockCancellation()
        self.session_state: dict = {}
        self._capabilities: dict = {}
        self._mounts: dict = {}

    def register_contributor(self, name: str, source: str, fn) -> None:
        pass

    async def mount(self, name: str, obj) -> None:
        self._mounts[name] = obj

    def register_capability(self, name: str, value) -> None:
        self._capabilities[name] = value

    def get_capability(self, name: str):
        return self._capabilities.get(name)

    async def process_hook_result(self, result, *args, **kwargs):
        return result


class MockResponse:
    """Minimal non-streaming provider response."""

    def __init__(self, text: str = "") -> None:
        self.text = text
        self.content = None
        self.content_blocks = None
        self.usage = None
        self.metadata = None


class CapturingProvider:
    """Non-streaming provider that records every ChatRequest it receives."""

    def __init__(self) -> None:
        self.requests: list = []

    async def complete(self, chat_request, **kwargs):
        self.requests.append(chat_request)
        return MockResponse(text="done")

    def parse_tool_calls(self, response):
        return []


# ---------------------------------------------------------------------------
# E1 - helper
# ---------------------------------------------------------------------------


class TestEphemeralMessageHelper:
    def test_builds_tagged_message(self) -> None:
        from amplifier_module_loop_streaming import _ephemeral_message

        msg = _ephemeral_message("user", "hello")
        assert msg == {
            "role": "user",
            "content": "hello",
            "metadata": {"ephemeral": True},
        }

    def test_empty_role_defaults_to_system(self) -> None:
        from amplifier_module_loop_streaming import _ephemeral_message

        assert _ephemeral_message("", "x")["role"] == "system"


# ---------------------------------------------------------------------------
# E2 + E3 - provider:request injection: separate tagged message, not persisted
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestProviderRequestInjection:
    async def test_injection_is_separate_tagged_message(self) -> None:
        from amplifier_module_loop_streaming import StreamingOrchestrator

        orch = StreamingOrchestrator({})
        ctx = MockContext()
        hooks = MockHooks(
            {
                "provider:request": InjectingHookResult(
                    "<system-reminder>status</system-reminder>", role="user"
                )
            }
        )
        provider = CapturingProvider()

        await orch.execute(
            prompt="do work",
            context=ctx,
            providers={"main": provider},
            tools={},
            hooks=hooks,  # type: ignore[arg-type]
            coordinator=MockCoordinator(),  # type: ignore[arg-type]
        )

        assert provider.requests, "provider was never called"
        messages = provider.requests[0].messages
        last = messages[-1]
        assert last.role == "user"
        assert last.content == "<system-reminder>status</system-reminder>"
        assert last.metadata == {"ephemeral": True}
        # All non-injected messages are untagged
        for m in messages[:-1]:
            assert not (m.metadata or {}).get("ephemeral")

    async def test_injection_never_persisted_to_history(self) -> None:
        from amplifier_module_loop_streaming import StreamingOrchestrator

        orch = StreamingOrchestrator({})
        ctx = MockContext()
        hooks = MockHooks(
            {"provider:request": InjectingHookResult("ephemeral status", role="user")}
        )

        await orch.execute(
            prompt="do work",
            context=ctx,
            providers={"main": CapturingProvider()},
            tools={},
            hooks=hooks,  # type: ignore[arg-type]
            coordinator=MockCoordinator(),  # type: ignore[arg-type]
        )

        for msg in ctx._messages:
            assert "ephemeral status" not in str(msg.get("content", ""))
            assert not (msg.get("metadata") or {}).get("ephemeral")


# ---------------------------------------------------------------------------
# E4 - append_to_last_tool_result must not mutate the tool-result message
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestNoToolResultMutation:
    async def test_tool_result_bytes_unchanged(self) -> None:
        from amplifier_module_loop_streaming import StreamingOrchestrator

        tool_content = "TOOL OUTPUT (must stay byte-identical)"
        seed = [
            {"role": "user", "content": "run the tool"},
            {"role": "tool", "content": tool_content, "tool_call_id": "tc-1"},
        ]
        orch = StreamingOrchestrator({})
        ctx = MockContext(seed=seed)
        hooks = MockHooks(
            {
                "provider:request": InjectingHookResult(
                    "todo reminder", role="system", append_to_last_tool_result=True
                )
            }
        )
        provider = CapturingProvider()

        await orch.execute(
            prompt="continue",
            context=ctx,
            providers={"main": provider},
            tools={},
            hooks=hooks,  # type: ignore[arg-type]
            coordinator=MockCoordinator(),  # type: ignore[arg-type]
        )

        messages = provider.requests[0].messages
        tool_msgs = [m for m in messages if m.role == "tool"]
        assert len(tool_msgs) == 1
        # The tool result must NOT have the injection concatenated in
        assert tool_msgs[0].content == tool_content
        # The injection rides as a separate tagged trailing message
        last = messages[-1]
        assert last.content == "todo reminder"
        assert last.metadata == {"ephemeral": True}


# ---------------------------------------------------------------------------
# E5 - pending injections (tool:post path) become separate tagged messages
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestPendingInjections:
    async def test_pending_applied_as_tagged_messages(self) -> None:
        from amplifier_module_loop_streaming import StreamingOrchestrator

        orch = StreamingOrchestrator({})
        # Simulate stored tool:post injections (one wanted tool-result concat)
        orch._pending_ephemeral_injections = [
            {
                "role": "system",
                "content": "lint feedback",
                "append_to_last_tool_result": True,
            },
            {"role": "user", "content": "progress note"},
        ]
        ctx = MockContext(
            seed=[{"role": "tool", "content": "output", "tool_call_id": "tc-1"}]
        )
        provider = CapturingProvider()

        await orch.execute(
            prompt="go",
            context=ctx,
            providers={"main": provider},
            tools={},
            hooks=MockHooks(),  # type: ignore[arg-type]
            coordinator=MockCoordinator(),  # type: ignore[arg-type]
        )

        messages = provider.requests[0].messages
        tagged = [m for m in messages if (m.metadata or {}).get("ephemeral")]
        assert [m.content for m in tagged] == ["lint feedback", "progress note"]
        assert [m.role for m in tagged] == ["system", "user"]
        # tool result untouched
        tool_msgs = [m for m in messages if m.role == "tool"]
        assert tool_msgs[0].content == "output"
        # pendings cleared after application
        assert orch._pending_ephemeral_injections == []
