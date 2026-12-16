"""Regression tests for base64 media conservative bounds, background failure backoff,
and growing-prefix native refusal reuse in settled maintenance.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from amplifier_core import ChatRequest, Message
from amplifier_core.message_models import ImageBlock, TextBlock
from amplifier_module_context_managed.boundary import BoundaryContextManager
from amplifier_module_context_managed.errors import CompactionError
from amplifier_module_context_managed.request_context import conservative_tokens


def test_conservative_tokens_strips_base64_image_payloads_with_bounded_allowance():
    """Regression for 2.47M fake-token crash when a carried user turn has PNG screenshots."""
    huge_png_1 = "A" * 1_208_894
    huge_png_2 = "B" * 1_230_946
    request = ChatRequest(
        messages=[
            Message(role="system", content="You are a concise assistant."),
            Message(
                role="user",
                content=[
                    TextBlock(text="Please inspect these two screenshots."),
                    ImageBlock(
                        source={
                            "type": "base64",
                            "media_type": "image/png",
                            "data": huge_png_1,
                        }
                    ),
                    ImageBlock(
                        source={
                            "type": "base64",
                            "media_type": "image/png",
                            "data": huge_png_2,
                        }
                    ),
                ],
            ),
            Message(role="assistant", content="I see the layout issue."),
        ]
    )
    tokens = conservative_tokens(request)
    # 2 images * 2048 allowance + small JSON overhead must stay well under 10,000,
    # never 2,440,000+.
    assert 4096 <= tokens < 10_000


def test_conservative_tokens_preserves_tool_arguments_and_sibling_fields():
    """Media stripping must NOT touch arbitrary dicts in tool arguments or drop sibling keys."""
    from amplifier_core.message_models import ToolCallBlock

    large_payload = "T" * 10_000
    request = ChatRequest(
        messages=[
            Message(
                role="assistant",
                content=[
                    ToolCallBlock(
                        id="call_1",
                        name="write_json",
                        input={
                            "type": "image_url",
                            "image_url": "https://example.com/a.png",
                            "text": large_payload,
                        },
                    )
                ],
            )
        ]
    )
    tokens = conservative_tokens(request)
    # Tool argument text must still be counted conservatively (never stripped!).
    assert tokens >= 10_000


def test_conservative_tokens_strips_images_nested_inside_tool_result_content():
    """Images nested inside tool_result content lists must also use bounded allowance."""
    from amplifier_module_context_managed.request_context import _strip_media_payloads

    dumped = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "call_1",
                        "content": [
                            {"type": "text", "text": "screenshot captured"},
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": "P" * 1_000_000,
                                },
                            },
                        ],
                    }
                ],
            }
        ]
    }
    sanitized, count = _strip_media_payloads(dumped)
    assert count == 1
    assert len(str(sanitized)) < 1000

    # ToolResultBlock in Amplifier carries payload in `output` as well as `content`
    dumped_output = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_call_id": "call_2",
                        "output": [
                            {"type": "text", "text": "screenshot captured"},
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": "Q" * 1_000_000,
                                },
                            },
                        ],
                    }
                ],
            }
        ]
    }
    sanitized_out, count_out = _strip_media_payloads(dumped_output)
    assert count_out == 1
    assert len(str(sanitized_out)) < 1000


@pytest.mark.asyncio
async def test_hard_fit_allows_estimate_provider_with_large_base64_screenshots():
    """End-to-end RequestContext hard_fit with 2.44MB PNGs and estimate-only provider."""
    ctx = BoundaryContextManager(
        config={
            "max_tokens": 98_304,
            "foreground_continuation": True,
            "compaction_schedule": "after_turn",
        }
    )
    huge_b64 = "C" * 1_200_000
    await ctx.set_messages(
        [
            {"role": "system", "content": "Helpful assistant."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Look at these two screenshots."},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": huge_b64,
                        },
                    },
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": huge_b64,
                        },
                    },
                ],
            },
            {"role": "assistant", "content": "Checked."},
            {"role": "user", "content": "Continue."},
        ]
    )

    class EstimateProvider:
        name = "chat-completions"
        default_model = "Qwen4-35B-A3B"

        def get_info(self):
            return SimpleNamespace(
                defaults={"context_window": 131_072, "max_output_tokens": 32_768}
            )

        def request_budget(self, request, *, context_estimate, **kwargs):
            return {
                "estimated_input_tokens": 2500,
                "input_limit_tokens": 98_304,
                "max_output_tokens": 32_768,
                "context_token_budget": context_estimate,
                "context_window_tokens": 131_072,
            }

    view = await ctx.get_messages_for_request_retaining(
        retain_contents=[], provider=EstimateProvider(), hard_fit=True
    )
    assert len(view) >= 3


@pytest.mark.asyncio
async def test_settled_maintenance_engages_exponential_backoff_on_repeated_failures():
    """Regression for 117x Anthropic HTTP 400 retry storms in settled_maintenance."""
    ctx = BoundaryContextManager(
        config={
            "foreground_continuation": True,
            "compaction_schedule": "after_turn",
            "summarize_trigger": 0.01,
        }
    )
    rows = [{"role": "system", "content": "System"}]
    for i in range(12):
        rows.append({"role": "user", "content": f"Turn {i} " + ("x" * 200)})
        rows.append({"role": "assistant", "content": f"Reply {i} " + ("y" * 200)})
    await ctx.set_messages(rows)

    count_calls = 0

    class BrokenNativeProvider:
        name = "anthropic"
        default_model = "claude-fable-5-2"

        def get_info(self):
            return SimpleNamespace(
                defaults={"context_window": 200_000, "max_output_tokens": 8192}
            )

        def supports_native_compaction(self, *, model=None):
            return True

        def validate_compacted_context(self, message, *, model=None):
            return True

        async def request_budget(self, request, *, context_estimate, **kwargs):
            nonlocal count_calls
            count_calls += 1
            # Simulate Anthropic /count_tokens returning 400 -> None (unavailable)
            return None

        compact_context = AsyncMock()

    provider = BrokenNativeProvider()

    async def count_view(view):
        return {
            "dispatch": ChatRequest(messages=[Message(**r) for r in view]),
            "budget_decision": {
                "estimated_input_tokens": 50_000,
                "input_limit_tokens": 200_000,
                "measurement": {
                    "kind": "provider_count",
                    "source": "anthropic.messages.count_tokens",
                    "input_tokens": 50_000,
                },
            },
        }

    # Failure #1: allowed (records fail_count=1, step=0 so single-retry tests still work)
    ctx._maintenance_requested = True
    assert ctx.schedule_settled_compaction(
        provider=provider, count_view=count_view, retain_contents=[]
    )
    await asyncio.gather(ctx._maintenance_task, return_exceptions=True)
    assert count_calls == 1

    # Advance revision -> Failure #2: runs and engages backoff (step=4 revisions)
    await ctx.add_message({"role": "user", "content": "Next 1"})
    ctx._maintenance_requested = True
    assert ctx.schedule_settled_compaction(
        provider=provider, count_view=count_view, retain_contents=[]
    )
    await asyncio.gather(ctx._maintenance_task, return_exceptions=True)
    assert count_calls == 2

    # Next 3 revisions must be suppressed by failure_backoff with 0 extra count probes!
    for i in range(3):
        await ctx.add_message({"role": "user", "content": f"Suppressed {i}"})
        ctx._maintenance_requested = True
        admitted = ctx.schedule_settled_compaction(
            provider=provider, count_view=count_view, retain_contents=[]
        )
        assert admitted is False
    assert count_calls == 2
    assert ctx._maintenance_failure_backoff["code"] == "native_measurement_unavailable"

    # Switching model clears backoff immediately
    provider.default_model = "claude-sonnet-5-5"
    await ctx.add_message({"role": "user", "content": "Switched model"})
    ctx._maintenance_requested = True
    assert ctx.schedule_settled_compaction(
        provider=provider, count_view=count_view, retain_contents=[]
    )
    await asyncio.gather(ctx._maintenance_task, return_exceptions=True)
    assert count_calls == 3


@pytest.mark.asyncio
async def test_settled_maintenance_reuses_native_oversized_refusal_as_history_grows():
    """Regression for 36x oversized count-probe storms as mega-session history grows."""
    ctx = BoundaryContextManager(
        config={
            "foreground_continuation": True,
            "compaction_schedule": "after_turn",
            "summarize_trigger": 0.01,
        }
    )
    rows = [{"role": "system", "content": "System"}]
    for i in range(12):
        rows.append({"role": "user", "content": f"Turn {i} " + ("x" * 200)})
        rows.append({"role": "assistant", "content": f"Reply {i} " + ("y" * 200)})
    await ctx.set_messages(rows)

    native_probes = 0

    class OversizedNativeProvider:
        name = "openai"
        default_model = "gpt-6-astra"

        def get_info(self):
            return SimpleNamespace(
                defaults={"context_window": 100_000, "max_output_tokens": 8192}
            )

        def supports_native_compaction(self, *, model=None):
            return True

        def validate_compacted_context(self, message, *, model=None):
            return True

        async def request_budget(self, request, *, context_estimate, **kwargs):
            nonlocal native_probes
            native_probes += 1
            return {
                "estimated_input_tokens": 150_000,
                "input_limit_tokens": 90_000,
                "measurement": {
                    "kind": "provider_count",
                    "source": "openai.responses.input_tokens",
                    "input_tokens": 150_000,
                },
            }

        compact_context = AsyncMock()

    provider = OversizedNativeProvider()

    async def count_view(view):
        return {
            "dispatch": ChatRequest(messages=[Message(**r) for r in view]),
            "budget_decision": {
                "estimated_input_tokens": 80_000,
                "input_limit_tokens": 90_000,
                "measurement": {
                    "kind": "provider_count",
                    "source": "openai.responses.input_tokens",
                    "input_tokens": 80_000,
                },
            },
        }

    # First background check probes once and records _foreground_native_refusal
    ctx._maintenance_requested = True
    assert ctx.schedule_settled_compaction(
        provider=provider, count_view=count_view, retain_contents=[]
    )
    await asyncio.gather(ctx._maintenance_task, return_exceptions=True)
    assert native_probes == 1
    assert ctx._foreground_native_refusal is not None

    # Appending more turns (growing the already-oversized prefix!) must reuse the
    # refusal in settled_maintenance with ZERO additional count probes.
    await ctx.add_message({"role": "user", "content": "More work 1"})
    await ctx.add_message({"role": "assistant", "content": "More reply 1"})
    ctx._maintenance_requested = True
    assert ctx.schedule_settled_compaction(
        provider=provider, count_view=count_view, retain_contents=[]
    )
    with pytest.raises(CompactionError, match="native_input_oversized"):
        await ctx._maintenance_task
    assert native_probes == 1
    provider.compact_context.assert_not_awaited()
