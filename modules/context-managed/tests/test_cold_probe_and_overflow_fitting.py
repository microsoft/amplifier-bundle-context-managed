"""Regression tests for cold uncheckpointed probes, oversized settled-tool referencing,
provider_overflow tail narrowing, calibrated provider_estimate fitting, and softer omission rungs.
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest
from amplifier_core import ChatRequest, ChatResponse, Message, TextBlock
from amplifier_core.llm_errors import ContextLengthError

from amplifier_module_context_managed.boundary import BoundaryContextManager
from amplifier_module_context_managed.request_context import RequestContext

from .test_compaction_continuity_fixes import ColdWarmProvider, attempt


def _tool_exchange(call_id: str, output_text: str, *, assistant_text: str = "Running tool") -> list[dict]:
    return [
        {
            "role": "assistant",
            "content": assistant_text,
            "tool_calls": [{"id": call_id, "name": "read_transcript", "arguments": {"q": call_id}}],
        },
        {
            "role": "tool",
            "tool_call_id": call_id,
            "name": "read_transcript",
            "content": output_text,
        },
    ]


@pytest.mark.asyncio
async def test_cold_provider_without_checkpoint_probes_full_history_instead_of_200k_truncation():
    """Mac c3534ba9 regression: a 600K-token chat on a cold 1M provider with NO checkpoint
    must probe its full history on Iter 1 instead of chopping 434->108 messages at 200K fallback.
    """
    rows: list[dict] = [
        {"role": "system", "content": "Required instructions"},
        {"role": "user", "content": "Original goal"},
    ]
    # ~18 exchanges * 60K chars ≈ 1.08M chars (~270K estimated tokens > 200K fallback, < 934K real 1M limit)
    for idx in range(18):
        rows.extend(_tool_exchange(f"call-{idx}", f"payload-{idx}-" + ("a" * 60_000)))
    rows.append({"role": "user", "content": "Go ahead and merge PR #3151."})

    ctx = BoundaryContextManager({
        "foreground_continuation": True,
        "compaction_schedule": "after_turn",
        "compaction_notice_enabled": False,
    })
    await ctx.set_messages(rows)
    assert ctx.summary is None

    provider = ColdWarmProvider(real_window=1_048_576, real_output=65_536)
    seen_counts: list[int] = []

    async def count(view):
        req = ChatRequest(messages=[Message(**r) for r in view])
        decision = await provider.request_budget(req)
        seen_counts.append(len(view))
        return {"dispatch": req, "budget_decision": decision}

    result = await ctx.get_measured_request_view(
        provider=provider, retain_contents=[], count_view=count
    )

    assert provider.warm is True
    assert result.get("continuation") != "incomplete_history"
    assert len(result["base_view"]) == len(rows)
    assert seen_counts == [len(rows)]


@pytest.mark.asyncio
async def test_cold_provider_without_checkpoint_still_respects_explicit_max_tokens_cap():
    """Cold uncheckpointed probing must never bypass an explicit max_tokens cap."""
    rows: list[dict] = [
        {"role": "system", "content": "Required instructions"},
        {"role": "user", "content": "Original goal"},
    ]
    for idx in range(12):
        rows.extend(_tool_exchange(f"c-{idx}", "x" * 10_000))
    rows.append({"role": "user", "content": "Status?"})

    cold = ColdWarmProvider(real_window=1_048_576, real_output=65_536)
    warm = ColdWarmProvider(real_window=1_048_576, real_output=65_536)
    warm.warm = True

    results = []
    for provider in (cold, warm):
        ctx = BoundaryContextManager({
            "foreground_continuation": True,
            "compaction_schedule": "after_turn",
            "max_tokens": 16_000,
            "compaction_notice_enabled": False,
        })
        await ctx.set_messages(rows)

        async def count(view, _p=provider):
            req = ChatRequest(messages=[Message(**r) for r in view])
            decision = await _p.request_budget(req)
            return {"dispatch": req, "budget_decision": decision}

        results.append(
            await ctx.get_measured_request_view(
                provider=provider, retain_contents=[], count_view=count
            )
        )

    assert results[0]["measured_after"] == results[1]["measured_after"]
    assert results[0]["measured_after"] <= 16_000


@pytest.mark.asyncio
async def test_oversized_older_settled_tool_results_referenced_before_omitting_exchanges():
    """When oversized (>=4KB) older settled tool outputs push a turn over limit,
    reference those older outputs in-place while keeping every exchange and the latest
    tool batch intact — without emitting incomplete_history.
    """
    rows: list[dict] = [
        {"role": "system", "content": "Required instructions"},
        {"role": "user", "content": "Audit transcript"},
    ]
    rows.extend(_tool_exchange("old-huge-1", "H" * 60_000, assistant_text="First search"))
    rows.extend(_tool_exchange("old-small", "small ok", assistant_text="Tiny check"))
    rows.extend(_tool_exchange("latest-batch", "LATEST-PAYLOAD-" + ("L" * 8_000), assistant_text="Second search"))

    ctx = BoundaryContextManager({
        "foreground_continuation": True,
        "compaction_schedule": "after_turn",
        "compaction_notice_enabled": False,
    })
    await ctx.set_messages(rows)
    provider = ColdWarmProvider(real_window=20_000, real_output=4_000)
    provider.warm = True

    async def count(view):
        req = ChatRequest(messages=[Message(**r) for r in view])
        size = len(json.dumps(view)) // 4
        return attempt(view, size, limit=16_000)

    result = await ctx.get_measured_request_view(
        provider=provider, retain_contents=[], count_view=count
    )

    assert result.get("continuation") != "incomplete_history"
    assert ctx._maintenance_requested is True
    base = result["base_view"]
    # Every conversational exchange (including "First search", "Tiny check", "Second search") stayed!
    rendered = json.dumps(base)
    assert "First search" in rendered
    assert "Tiny check" in rendered
    assert "small ok" in rendered
    assert "LATEST-PAYLOAD-" in rendered
    # The oversized older output was replaced with an exact archive reference.
    assert "Result recorded in saved history at message index" in rendered
    assert "H" * 1000 not in rendered
    # Canonical history was never mutated.
    assert await ctx.get_messages() == rows


@pytest.mark.asyncio
async def test_request_context_trusts_calibrated_provider_estimate_instead_of_1_byte_per_token():
    """Thinkstation 12478838 regression: conservative=True must not override a calibrated
    provider_estimate (bytes/3.0) with 1 token per UTF-8 byte.
    """
    class CalibratedEstimateProvider:
        name = "chat-completions"
        default_model = "Qwen4-35B-A3B"

        def get_info(self):
            return {
                "id": "chat-completions",
                "defaults": {
                    "model": "Qwen4-35B-A3B",
                    "context_window": 131_072,
                    "max_output_tokens": 32_768,
                },
            }

        def request_budget(self, request, *, context_estimate=0, **kwargs):
            raw_bytes = len(request.model_dump_json().encode("utf-8"))
            est = max(context_estimate, math.ceil(raw_bytes / 3.0))
            return {
                "estimated_input_tokens": est,
                "input_limit_tokens": 110_592,
                "max_output_tokens": 20_480,
                "context_token_budget": 110_592,
                "context_window_tokens": 131_072,
            }

    rc = RequestContext()
    await rc.set_messages([
        {"role": "system", "content": "S" * 28_000},
        {"role": "user", "content": "Continue audit"},
        {"role": "assistant", "content": "Searching", "tool_calls": [{"id": "t1", "name": "read_transcript", "arguments": {}}]},
        {"role": "tool", "tool_call_id": "t1", "name": "read_transcript", "content": "R" * 105_000},
    ])
    # Serialized JSON is ~135 KB (> 110,592 bytes) but calibrated bytes/3.0 is ~45K tokens (<= 110,592).
    view = await rc.get_messages_for_request_retaining(
        retain_contents=[], provider=CalibratedEstimateProvider(), hard_fit=True, conservative=True
    )
    assert len(view) == 4


@pytest.mark.asyncio
async def test_provider_overflow_narrows_protected_tail_and_updates_last_budget():
    """Thinkstation 12478838 regression: when two ~100KB read_transcript outputs sit inside
    the 4-exchange protected tail and exceed input_limit_tokens, provider_overflow compaction
    narrows the tail from 4 exchanges to 1, summarizes the older 100KB exchange, refreshes
    last_budget, and succeeds without crashing.
    """
    class LocalChatCompletionsProvider:
        name = "chat-completions"
        default_model = "Qwen4-35B-A3B"

        def __init__(self):
            self.summary_calls = 0

        def get_info(self):
            return {
                "id": "chat-completions",
                "defaults": {
                    "model": "Qwen4-35B-A3B",
                    "context_window": 131_072,
                    "max_output_tokens": 32_768,
                },
            }

        def request_budget(self, request, *, context_estimate=0, **kwargs):
            raw_bytes = len(request.model_dump_json().encode("utf-8"))
            est = max(context_estimate, math.ceil(raw_bytes / 2.2))
            limit = 110_592
            if (request.metadata or {}).get("purpose") == "context-compaction":
                limit = 98_304
            return {
                "estimated_input_tokens": est,
                "input_limit_tokens": limit,
                "max_output_tokens": 20_480,
                "context_token_budget": limit,
                "context_window_tokens": 131_072,
            }

        async def complete(self, request, **kwargs):
            self.summary_calls += 1
            return ChatResponse(content=[TextBlock(text="Compact summary covering earlier search.")])

    rows: list[dict] = [
        {"role": "system", "content": "S" * 20_000},
        {"role": "user", "content": "Initial task"},
        {"role": "assistant", "content": "Done initial"},
        {"role": "user", "content": "Audit transcript for lost work"},
    ]
    rows.extend(_tool_exchange("old-1", "a" * 500))
    rows.extend(_tool_exchange("old-2", "b" * 500))
    # Two huge ~130KB tool results inside the last 4 exchanges:
    # Together ~280KB / 2.2 = ~127K > 110,592; after summarizing huge-1, ~150KB / 2.2 = ~68K <= 110,592!
    rows.extend(_tool_exchange("huge-1", "H" * 130_000, assistant_text="Search hardening"))
    rows.extend(_tool_exchange("huge-2", "T" * 130_000, assistant_text="Search Task A"))

    ctx = BoundaryContextManager({
        "foreground_continuation": True,
        "compaction_schedule": "after_turn",
        "archive_recovery": True,
        "compaction_notice_enabled": False,
    })
    await ctx.set_messages(rows)
    provider = LocalChatCompletionsProvider()

    view = await ctx.get_messages_for_request_retaining(
        retain_contents=[], provider=provider, hard_fit=False
    )

    assert provider.summary_calls >= 1
    assert ctx.summary is not None
    # Checkpoint advanced past huge-1 while keeping latest exchange huge-2 verbatim!
    assert ctx.summary[0] == len(rows) - 2
    assert ctx.last_budget["checkpoint_through_message"] == ctx.summary[0]
    assert ctx.last_budget["retained_tail_messages"] == 2
    rendered = json.dumps(view)
    assert "T" * 1000 in rendered
    assert "H" * 1000 not in rendered
    assert "Compact summary covering earlier search." in rendered


@pytest.mark.asyncio
async def test_retaining_overflow_falls_back_to_ordinary_fitting_when_single_tail_still_exceeds_limit():
    """When even 1 protected exchange exceeds the provider's input allowance,
    get_messages_for_request_retaining(hard_fit=False) with foreground_continuation=True
    falls back to ordinary fitting (referencing the oversized tool output) instead of crashing.
    """
    class TightProvider:
        name = "chat-completions"
        default_model = "local-small"

        def get_info(self):
            return {
                "id": "chat-completions",
                "defaults": {
                    "model": "local-small",
                    "context_window": 32_768,
                    "max_output_tokens": 8_192,
                },
            }

        def request_budget(self, request, *, context_estimate=0, **kwargs):
            raw_bytes = len(request.model_dump_json().encode("utf-8"))
            est = max(context_estimate, math.ceil(raw_bytes / 3.0))
            return {
                "estimated_input_tokens": est,
                "input_limit_tokens": 24_576,
                "max_output_tokens": 8_192,
                "context_token_budget": 24_576,
                "context_window_tokens": 32_768,
            }

        async def complete(self, request, **kwargs):
            return ChatResponse(content=[TextBlock(text="Short summary.")])

    rows: list[dict] = [
        {"role": "system", "content": "Required instructions"},
        {"role": "user", "content": "Inspect huge output"},
    ]
    # Single 100KB tool output (~33K tokens > 24,576 limit)
    rows.extend(_tool_exchange("single-huge", "Z" * 100_000, assistant_text="Reading huge log"))

    ctx = BoundaryContextManager({
        "foreground_continuation": True,
        "compaction_schedule": "after_turn",
        "archive_recovery": True,
        "compaction_notice_enabled": False,
    })
    await ctx.set_messages(rows)

    view = await ctx.get_messages_for_request_retaining(
        retain_contents=[], provider=TightProvider(), hard_fit=False
    )

    rendered = json.dumps(view)
    assert "Result recorded in saved history at message index" in rendered
    assert "Z" * 1000 not in rendered
    assert await ctx.get_messages() == rows


@pytest.mark.asyncio
async def test_softer_three_quarter_omission_rung_retains_more_history_than_half():
    """When whole-exchange omission is genuinely needed under after_turn, trying 3/4
    of limit before 1/2 preserves ~75% of the window instead of immediately halving it.
    """
    rows: list[dict] = [
        {"role": "system", "content": "Required instructions"},
        {"role": "user", "content": "Long work session"},
    ]
    # 60 small exchanges * 2000 chars = 120K chars (~30K tokens) > 16K limit (each < 4KB so not tool-referenced)
    for idx in range(60):
        rows.extend(_tool_exchange(f"e-{idx}", "m" * 2_000, assistant_text=f"Step {idx}"))
    rows.append({"role": "user", "content": "Summarize progress."})

    ctx = BoundaryContextManager({
        "foreground_continuation": True,
        "compaction_schedule": "after_turn",
        "compaction_notice_enabled": False,
    })
    await ctx.set_messages(rows)
    provider = ColdWarmProvider(real_window=20_000, real_output=4_000)
    provider.warm = True

    async def count(view):
        size = len(json.dumps(view)) // 4
        return attempt(view, size, limit=16_000)

    result = await ctx.get_measured_request_view(
        provider=provider, retain_contents=[], count_view=count
    )

    assert result["continuation"] == "incomplete_history"
    # With the 3/4 rung (vs old 1/2 cliff which caps below 8,000 tokens), we retain > 50% of 16,000.
    assert result["measured_after"] > 8_500
    assert result["measured_after"] <= 16_000


@pytest.mark.asyncio
async def test_request_fits_passes_token_estimate_not_raw_last_message_char_count():
    """summary.py:request_fits() must pass estimated tokens (~chars/4 across all messages),
    never raw len(messages[-1].content) characters (which 4x-inflated string tool outputs
    and returned block count for list-of-blocks messages).
    """
    from amplifier_module_context_managed.summary import request_fits

    seen_estimates: list[int] = []

    class CaptureBudgetProvider:
        def request_budget(self, request, *, context_estimate=0, **kwargs):
            seen_estimates.append(context_estimate)
            return {
                "estimated_input_tokens": max(context_estimate, 100),
                "input_limit_tokens": 110_592,
                "max_output_tokens": 20_480,
                "context_token_budget": 110_592,
                "context_window_tokens": 131_072,
            }

    provider = CaptureBudgetProvider()
    req_str = ChatRequest(messages=[
        Message(role="system", content="S" * 20_000),
        Message(role="tool", tool_call_id="c1", content="T" * 100_000),
    ])
    fits, decision = await request_fits(provider, req_str)
    assert fits is True
    assert decision is not None
    # 120,000 chars / 4 = 30,000 tokens (NOT 100,000 raw chars of the last message!)
    assert seen_estimates[-1] == 30_000

    req_blocks = ChatRequest(messages=[
        Message(role="user", content=[TextBlock(text="A" * 4_000), TextBlock(text="B" * 4_000)]),
    ])
    fits_blocks, _ = await request_fits(provider, req_blocks)
    assert fits_blocks is True
    # 8,000 chars / 4 = 2,000 tokens (NOT 2 = len(list)!)
    assert seen_estimates[-1] == 2_000

