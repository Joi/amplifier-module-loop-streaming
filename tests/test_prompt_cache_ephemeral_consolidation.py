"""Unit tests for ephemeral-injection consolidation (prompt-cache fix).

FORK NOTE: kata issue amplifier-bundle-joi#9v3w.

Upstream applied per-request ephemeral hook injections (skills-visibility,
status-context, todo, routing, mcp, etc.) in two ways that busted Anthropic
prompt caching every request:

  1. Concatenating injection text into the *stored* last tool-result
     message's content -- mutating the exact message the provider places
     its cache breakpoint on.
  2. Appending each injection as its own new trailing message -- leaving
     multiple volatile messages after stable stored history.

The companion provider fix (modules/provider-anthropic) marks the last TWO
messages with cache_control; it only works robustly if exactly ONE volatile
ephemeral message sits after stable stored history.

These tests cover:
  1. Multiple pending ephemeral injections (queued from prompt:submit /
     tool:post) plus the current iteration's provider:request injection
     are joined into exactly ONE trailing message sent to the provider.
  2. Stored messages -- including a trailing tool-result message -- are
     never mutated (byte-identical before and after injection is applied).
  3. A single injection still produces exactly one trailing message.
  4. Zero injections append no trailing message at all.

These tests drive the orchestrator's real execute() path (non-streaming,
single round, no tool calls) rather than unit-testing the inlined
consolidation logic directly, since that logic lives inside the
_execute_stream async generator and is not separately extracted. This
mirrors the mock pattern already used in tests/test_steering.py.
"""

from __future__ import annotations

import copy

import pytest

# ---------------------------------------------------------------------------
# Shared stubs -- mirrors tests/test_steering.py's minimal mock pattern
# ---------------------------------------------------------------------------


class MockHookResult:
    """Minimal pass-through hook result -- no deny, no injection."""

    action = "pass"
    reason = None
    ephemeral = False
    context_injection = None
    context_injection_role = "system"
    append_to_last_tool_result = False
    data = None


class InjectingHookResult:
    """Hook result carrying one ephemeral context injection."""

    action = "inject_context"
    reason = None
    data = None

    def __init__(
        self,
        content: str,
        role: str = "system",
        append_to_last_tool_result: bool = False,
    ) -> None:
        self.ephemeral = True
        self.context_injection = content
        self.context_injection_role = role
        self.append_to_last_tool_result = append_to_last_tool_result


class MockHooks:
    """Records emitted events. Returns a caller-supplied result for
    provider:request (defaults to pass-through); pass-through everywhere
    else (prompt:submit, tool:post, execution:start, orchestrator:*)."""

    def __init__(self, provider_request_result=None) -> None:
        self.emitted: list[tuple[str, dict]] = []
        self._provider_request_result = provider_request_result or MockHookResult()

    async def emit(self, event_name: str, payload: dict | None = None):
        self.emitted.append((event_name, payload or {}))
        if event_name == "provider:request":
            return self._provider_request_result
        return MockHookResult()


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
        self._capabilities: dict = {}
        self._mounts: dict = {}

    def register_contributor(self, name, source, fn):
        pass

    async def mount(self, name, obj):
        self._mounts[name] = obj

    def register_capability(self, name, value):
        self._capabilities[name] = value

    def get_capability(self, name):
        return self._capabilities.get(name)

    async def process_hook_result(self, result, *args, **kwargs):
        return result


class MockContext:
    """Returns a fixed, pre-seeded stored message list on every call."""

    def __init__(self, stored_messages: list[dict]) -> None:
        self._stored_messages = stored_messages
        self.added: list[dict] = []

    async def add_message(self, msg: dict) -> None:
        self.added.append(msg)

    async def get_messages_for_request(self, provider=None) -> list[dict]:
        # Real ContextManager hands back a list; the message dicts inside
        # are the same stored objects, so in-place mutation of one (as
        # upstream's concat path did) is still detectable by the caller.
        return list(self._stored_messages)


class MockResponse:
    """Minimal non-streaming provider response, no tool calls."""

    def __init__(self, text: str = "") -> None:
        self.text = text
        self.content = None
        self.content_blocks = None
        self.usage = None
        self.metadata = None


class NonStreamingProvider:
    """Records every ChatRequest passed to complete() and ends the loop
    immediately (parse_tool_calls always returns [])."""

    def __init__(self) -> None:
        self.requests: list = []

    async def complete(self, chat_request, **kwargs):
        self.requests.append(chat_request)
        return MockResponse(text="done")

    def parse_tool_calls(self, response):
        return []


PROVIDER_TOOL_RESULT_CONTENT = "original tool output, must not be touched"


def _stored_messages() -> list[dict]:
    """Realistic stored history ending in a tool-result message -- the
    exact shape that triggered upstream's concat-into-tool-result path."""
    return [
        {"role": "user", "content": "do the thing"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "tc-1", "name": "mock_tool"}],
        },
        {
            "role": "tool",
            "content": PROVIDER_TOOL_RESULT_CONTENT,
            "tool_call_id": "tc-1",
        },
    ]


@pytest.mark.asyncio
class TestEphemeralInjectionConsolidation:
    async def test_multiple_injections_consolidate_to_one_trailing_message(
        self,
    ) -> None:
        """provider:request injection + 2 pending injections -> ONE message."""
        from amplifier_module_loop_streaming import StreamingOrchestrator

        orch = StreamingOrchestrator({})
        # Simulate injections already queued from prompt:submit / a prior
        # iteration's tool:post hooks.
        orch._pending_ephemeral_injections = [
            {
                "role": "system",
                "content": "skills-visibility text",
                "append_to_last_tool_result": True,
            },
            {
                "role": "system",
                "content": "todo reminder text",
                "append_to_last_tool_result": True,
            },
        ]

        stored = _stored_messages()
        ctx = MockContext(stored)
        hooks = MockHooks(
            provider_request_result=InjectingHookResult(
                "status-context text", append_to_last_tool_result=True
            )
        )
        coordinator = MockCoordinator()
        provider = NonStreamingProvider()

        await orch.execute(
            prompt="do work",
            context=ctx,
            providers={"main": provider},
            tools={},
            hooks=hooks,  # type: ignore[arg-type]
            coordinator=coordinator,  # type: ignore[arg-type]
        )

        assert len(provider.requests) == 1
        sent_messages = provider.requests[0].messages
        # Stored history (3) + exactly ONE consolidated ephemeral message.
        assert len(sent_messages) == len(stored) + 1

        trailing = sent_messages[-1]
        assert trailing.content == (
            "status-context text\n\nskills-visibility text\n\ntodo reminder text"
        )
        assert trailing.role == "system"

        # And the pending queue must be drained after use.
        assert orch._pending_ephemeral_injections == []

    async def test_stored_messages_byte_identical_before_and_after(self) -> None:
        """Stored messages, including the trailing tool-result message, are
        never mutated -- no more concat-into-tool-result."""
        from amplifier_module_loop_streaming import StreamingOrchestrator

        orch = StreamingOrchestrator({})
        orch._pending_ephemeral_injections = [
            {
                "role": "system",
                "content": "pending injection",
                "append_to_last_tool_result": True,
            },
        ]

        stored = _stored_messages()
        stored_snapshot = copy.deepcopy(stored)
        ctx = MockContext(stored)
        hooks = MockHooks(
            provider_request_result=InjectingHookResult(
                "current injection", append_to_last_tool_result=True
            )
        )
        coordinator = MockCoordinator()
        provider = NonStreamingProvider()

        await orch.execute(
            prompt="do work",
            context=ctx,
            providers={"main": provider},
            tools={},
            hooks=hooks,  # type: ignore[arg-type]
            coordinator=coordinator,  # type: ignore[arg-type]
        )

        # The original stored dicts must be unchanged -- byte identical.
        assert stored == stored_snapshot

        sent_messages = provider.requests[0].messages
        stored_sent = sent_messages[: len(stored)]
        for original, sent in zip(stored_snapshot, stored_sent):
            assert sent.role == original["role"]
            assert sent.content == original["content"]

        # Specifically: the trailing tool-result message content is
        # untouched -- no injection text was concatenated into it.
        tool_message = stored_sent[-1]
        assert tool_message.role == "tool"
        assert tool_message.content == PROVIDER_TOOL_RESULT_CONTENT

    async def test_single_injection_still_produces_one_trailing_message(
        self,
    ) -> None:
        from amplifier_module_loop_streaming import StreamingOrchestrator

        orch = StreamingOrchestrator({})
        stored = _stored_messages()
        ctx = MockContext(stored)
        hooks = MockHooks(provider_request_result=InjectingHookResult("only injection"))
        coordinator = MockCoordinator()
        provider = NonStreamingProvider()

        await orch.execute(
            prompt="do work",
            context=ctx,
            providers={"main": provider},
            tools={},
            hooks=hooks,  # type: ignore[arg-type]
            coordinator=coordinator,  # type: ignore[arg-type]
        )

        sent_messages = provider.requests[0].messages
        assert len(sent_messages) == len(stored) + 1
        assert sent_messages[-1].content == "only injection"

    async def test_zero_injections_appends_no_trailing_message(self) -> None:
        from amplifier_module_loop_streaming import StreamingOrchestrator

        orch = StreamingOrchestrator({})
        stored = _stored_messages()
        ctx = MockContext(stored)
        hooks = MockHooks()  # pass-through everywhere, no injection
        coordinator = MockCoordinator()
        provider = NonStreamingProvider()

        await orch.execute(
            prompt="do work",
            context=ctx,
            providers={"main": provider},
            tools={},
            hooks=hooks,  # type: ignore[arg-type]
            coordinator=coordinator,  # type: ignore[arg-type]
        )

        sent_messages = provider.requests[0].messages
        assert len(sent_messages) == len(stored)
