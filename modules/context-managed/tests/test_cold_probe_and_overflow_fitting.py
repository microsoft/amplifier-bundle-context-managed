"""Regression tests for cold uncheckpointed probes, oversized settled-tool referencing,
provider_overflow tail narrowing, calibrated provider_estimate fitting, and softer omission rungs.
"""

from __future__ import annotations

import asyncio
import json
import math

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
async def test_request_fits_passes_zero_context_estimate_not_raw_last_message_chars():
    """summary.py:request_fits() passes context_estimate=0 (matching boundary.py),
    never raw len(messages[-1].content) characters.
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
    assert seen_estimates[-1] == 0


@pytest.mark.asyncio
async def test_naive_estimate_only_provider_cannot_bypass_hard_fit_with_large_tool_args():
    """Astra B1 regression: an estimate-only provider that echoes a tiny context_estimate
    must NOT bypass conservative hard-fit safety when structured tool arguments are huge.
    """
    class NaiveEstimateProvider:
        def get_info(self):
            return {"defaults": {"context_window": 8_192, "max_output_tokens": 2_048}}

        def request_budget(self, request, *, context_estimate=0, **kwargs):
            return {
                "estimated_input_tokens": max(context_estimate, 5),
                "input_limit_tokens": 4_096,
                "max_output_tokens": 2_048,
                "context_token_budget": 4_096,
                "context_window_tokens": 8_192,
            }

    rows = [
        {"role": "system", "content": "ok"},
        {"role": "user", "content": "run"},
        {
            "role": "assistant",
            "content": "calling",
            "tool_calls": [{"id": "c1", "name": "write", "arguments": {"body": "A" * 300_000}}],
        },
    ]
    rc = RequestContext()
    await rc.set_messages(rows)
    with pytest.raises(ContextLengthError):
        await rc.get_messages_for_request_retaining(
            retain_contents=[], provider=NaiveEstimateProvider(), hard_fit=True, conservative=True
        )


@pytest.mark.asyncio
async def test_explicit_max_tokens_cap_enforced_even_on_exact_provider_count():
    """Astra B2 regression: when base history fits max_tokens locally but assembled dispatch
    (with tools/overlays) gets an exact provider_count exceeding max_tokens, reject it.
    """
    rows = [
        {"role": "system", "content": "Required instructions"},
        {"role": "user", "content": "Short question"},
    ]
    ctx = BoundaryContextManager({
        "foreground_continuation": True,
        "compaction_schedule": "after_turn",
        "max_tokens": 16_000,
        "compaction_notice_enabled": False,
    })
    await ctx.set_messages(rows)
    provider = ColdWarmProvider(real_window=100_000, real_output=10_000)

    async def count(view):
        req = ChatRequest(messages=[Message(**r) for r in view])
        return {
            "dispatch": req,
            "budget_decision": {
                "estimated_input_tokens": 20_000,
                "input_limit_tokens": 90_000,
                "max_output_tokens": 10_000,
                "measurement": {"kind": "provider_count", "source": "fixture", "input_tokens": 20_000},
            },
        }

    with pytest.raises(ContextLengthError) as exc_info:
        await ctx.get_measured_request_view(provider=provider, retain_contents=[], count_view=count)
    assert exc_info.value.context_input_limit == 16_000


@pytest.mark.asyncio
async def test_cold_probe_propagates_non_retryable_count_failure_and_blocks_unmeasured_fallback():
    """Astra B3 regression:
    1. A permanent (retryable=False) count_failure on a cold uncheckpointed probe must propagate
       instead of triggering silent history omission.
    2. A transient count failure on a cold probe must still require an exact measurement on
       subsequent candidates (never admitting an unmeasured chopped continuation).
    """
    rows = [
        {"role": "system", "content": "Required instructions"},
        {"role": "user", "content": "Long task"},
    ]
    for idx in range(20):
        rows.extend(_tool_exchange(f"c-{idx}", "x" * 45_000, assistant_text=f"Step {idx}"))
    rows.append({"role": "user", "content": "Continue."})

    # Part 1: permanent retryable=False failure propagates.
    ctx_perm = BoundaryContextManager({
        "foreground_continuation": True,
        "compaction_schedule": "after_turn",
        "compaction_notice_enabled": False,
    })
    await ctx_perm.set_messages(rows)
    provider = ColdWarmProvider(real_window=1_000_000, real_output=65_536)

    class PermanentCountError(RuntimeError):
        def __init__(self):
            super().__init__("invalid request payload")
            self.count_failure = {"category": "invalid_request", "retryable": False}

    async def count_perm(view):
        raise PermanentCountError()

    with pytest.raises(PermanentCountError):
        await ctx_perm.get_measured_request_view(provider=provider, retain_contents=[], count_view=count_perm)

    # Part 2: transient outage on cold probe followed by budget_decision=None must fail closed.
    ctx_trans = BoundaryContextManager({
        "foreground_continuation": True,
        "compaction_schedule": "after_turn",
        "compaction_notice_enabled": False,
    })
    await ctx_trans.set_messages(rows)

    class TransientCountError(RuntimeError):
        def __init__(self):
            super().__init__("temporary timeout")
            self.context_count_unavailable = True

    first = True

    async def count_trans_then_unmeasured(view):
        nonlocal first
        if first:
            first = False
            raise TransientCountError()
        return {"dispatch": ChatRequest(messages=[Message(**r) for r in view]), "budget_decision": None}

    with pytest.raises(TransientCountError):
        await ctx_trans.get_measured_request_view(
            provider=provider, retain_contents=[], count_view=count_trans_then_unmeasured
        )


@pytest.mark.asyncio
async def test_narrowed_overflow_boundary_validates_on_stop_resume_and_host_journal():
    """Fable B1 regression: a boundary narrowed to keep_recent=1 on provider_overflow
    must pass later boundary re-validation both on Stop-then-resume AND with a host
    context.summary_journal capability.
    """
    class MultiPartProvider:
        name = "chat-completions"
        default_model = "Qwen4-35B-A3B"

        def __init__(self, *, cancel_on_call: int | None = None):
            self.calls = 0
            self.cancel_on_call = cancel_on_call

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
            limit = 40_000 if (request.metadata or {}).get("purpose") == "context-compaction" else 50_000
            return {
                "estimated_input_tokens": est,
                "input_limit_tokens": limit,
                "max_output_tokens": 8_192,
                "context_token_budget": limit,
                "context_window_tokens": 131_072,
            }

        async def complete(self, request, **kwargs):
            self.calls += 1
            if self.cancel_on_call is not None and self.calls == self.cancel_on_call:
                raise asyncio.CancelledError()
            return ChatResponse(content=[TextBlock(text=f"Summary part {self.calls}")])

    rows: list[dict] = [
        {"role": "system", "content": "S" * 4_000},
        {"role": "user", "content": "Initial task"},
        {"role": "assistant", "content": "Ready"},
        {"role": "user", "content": "Do multi-step work"},
    ]
    for idx in range(9):
        rows.extend(_tool_exchange(f"step-{idx}", "Z" * 30_000, assistant_text=f"Step {idx}"))

    # Scenario 1: Stop during multi-part summary, then resume succeeds through narrowed boundary.
    ctx_resume = BoundaryContextManager({
        "foreground_continuation": True,
        "compaction_schedule": "after_turn",
        "compaction_notice_enabled": False,
    })
    await ctx_resume.set_messages(rows)
    p_cancel = MultiPartProvider(cancel_on_call=2)
    with pytest.raises(asyncio.CancelledError):
        await ctx_resume.get_messages_for_request_retaining(retain_contents=[], provider=p_cancel, hard_fit=False)
    assert ctx_resume._summary_progress is not None
    saved_boundary = ctx_resume._summary_progress["source_revision"]["messages"]
    assert saved_boundary == len(rows) - 2  # keep_recent=1 narrowed boundary

    p_ok = MultiPartProvider()
    view_resumed = await ctx_resume.get_messages_for_request_retaining(retain_contents=[], provider=p_ok, hard_fit=False)
    assert ctx_resume.summary is not None
    assert ctx_resume.summary[0] == saved_boundary
    assert isinstance(view_resumed, list)

    # Scenario 2: Host summary_journal capability validates and commits narrowed boundary cleanly.
    journal_calls: list[int] = []

    async def fake_reserve(report):
        return None

    async def fake_confirm(report, text):
        return None

    async def fake_journal_opener(*, provider, summarizer, through, policy):
        journal_calls.append(through)
        return {"through": through, "reserve": fake_reserve, "confirm": fake_confirm}

    ctx_journal = BoundaryContextManager({
        "foreground_continuation": True,
        "compaction_schedule": "after_turn",
        "compaction_notice_enabled": False,
    })
    ctx_journal._host_capability = lambda name: fake_journal_opener if name == "context.summary_journal" else None
    await ctx_journal.set_messages(rows)
    p_journal = MultiPartProvider()
    view_journal = await ctx_journal.get_messages_for_request_retaining(
        retain_contents=[], provider=p_journal, hard_fit=False
    )
    assert journal_calls == [len(rows) - 2]
    assert ctx_journal.summary is not None
    assert ctx_journal.summary[0] == len(rows) - 2
    assert isinstance(view_journal, list)


@pytest.mark.asyncio
async def test_tiny_window_negative_allowance_raises_context_length_error_not_none():
    """Fable B2 regression: when a tiny-window model produces a non-positive allowance
    and token_budget is None, get_messages_for_request_retaining must raise
    ContextLengthError rather than returning None.
    """
    from types import SimpleNamespace

    class TinyProvider:
        def get_info(self):
            return SimpleNamespace(id="tiny", defaults={"context_window": 4_096, "max_output_tokens": 2_048})

    ctx = BoundaryContextManager({
        "foreground_continuation": True,
        "compaction_schedule": "after_turn",
        "compaction_notice_enabled": False,
    })
    await ctx.set_messages([
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hello " * 50},
    ])
    with pytest.raises(ContextLengthError):
        await ctx.get_messages_for_request_retaining(
            retain_contents=[], provider=TinyProvider(), hard_fit=False
        )


@pytest.mark.asyncio
async def test_attempt_does_not_duplicate_pending_operation_carriers_across_retries():
    """Astra CM-R2-1 regression: cached projected_full() must never be mutated in-place by
    attempt(), so every fitting candidate carries at most one context-managed-operations row.
    """
    rows = [
        {"role": "system", "content": "Required instructions"},
        {"role": "user", "content": "Short question"},
    ]
    ctx = BoundaryContextManager({
        "foreground_continuation": True,
        "compaction_schedule": "after_turn",
        "compaction_notice_enabled": False,
    })
    ctx.active_operations = lambda: [{"id": "op-1", "status": "running"}]
    await ctx.set_messages(rows)
    provider = ColdWarmProvider(real_window=10_000, real_output=2_000)
    provider.warm = True

    seen_op_counts: list[int] = []

    async def count(view):
        op_rows = [r for r in view if (r.get("metadata") or {}).get("source") == "context-managed-operations"]
        seen_op_counts.append(len(op_rows))
        req = ChatRequest(messages=[Message(**r) for r in view])
        return {
            "dispatch": req,
            "budget_decision": {
                "estimated_input_tokens": 9_000,
                "input_limit_tokens": 8_000,
                "max_output_tokens": 2_000,
                "measurement": {"kind": "provider_count", "source": "fixture", "input_tokens": 9_000},
            },
        }

    with pytest.raises(ContextLengthError):
        await ctx.get_measured_request_view(provider=provider, retain_contents=[], count_view=count)

    assert len(seen_op_counts) >= 2
    assert all(c == 1 for c in seen_op_counts)


@pytest.mark.asyncio
async def test_default_retaining_path_blocks_naive_zero_estimate_provider():
    """Astra CM-R2-2 regression: default hard_fit=False retaining path must still apply
    calibrated_floor_tokens() when an estimate-only provider echoes context_estimate=0.
    """
    class EchoEstimateProvider:
        def get_info(self):
            return {"defaults": {"context_window": 8_192, "max_output_tokens": 2_048}}

        def request_budget(self, request, *, context_estimate=0, **kwargs):
            return {
                "estimated_input_tokens": context_estimate,
                "input_limit_tokens": 4_096,
                "max_output_tokens": 2_048,
                "context_token_budget": 4_096,
                "context_window_tokens": 8_192,
            }

    ctx = BoundaryContextManager({"compaction_notice_enabled": False})
    await ctx.set_messages([
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "X" * 300_000},
    ])
    with pytest.raises(ContextLengthError):
        await ctx.get_messages_for_request_retaining(
            retain_contents=[], provider=EchoEstimateProvider(), hard_fit=False
        )


@pytest.mark.asyncio
async def test_checkpointed_cold_probe_handles_real_loop_measurement_unavailable_shape():
    """Fable N1 regression: real loop-streaming RequestMeasurementUnavailable carries
    count_failure={'category': 'invalid_response', 'retryable': False}. On a checkpointed
    cold probe, this must fall back to a bounded view instead of failing the turn.
    """
    rows = [
        {"role": "system", "content": "Required instructions"},
        {"role": "user", "content": "Original goal"},
        {"role": "assistant", "content": "Done initial"},
        {"role": "user", "content": "Continue"},
    ]
    for idx in range(20):
        rows.extend(_tool_exchange(f"k-{idx}", "y" * 45_000, assistant_text=f"Step {idx}"))
    rows.append({"role": "user", "content": "Next step"})

    ctx = BoundaryContextManager({
        "foreground_continuation": True,
        "compaction_schedule": "after_turn",
        "compaction_notice_enabled": False,
    })
    await ctx.set_messages(rows)
    ctx.summary = (4, "Recoverable checkpoint summary")
    ctx.summary_identity = {"provider": "gemini", "model": "gemini-4-neon"}
    provider = ColdWarmProvider(real_window=1_000_000, real_output=65_536)

    class RealLoopUnavailable(RuntimeError):
        def __init__(self, msg: str):
            super().__init__(msg)
            self.count_failure = {"category": "invalid_response", "retryable": False}

    fail_first = True

    async def count(view):
        nonlocal fail_first
        if fail_first and "Recoverable checkpoint summary" in str(view):
            fail_first = False
            raise RealLoopUnavailable("No usable provider input count was returned")
        provider.warm = True
        return attempt(view, 50_000, limit=934_464)

    result = await ctx.get_measured_request_view(provider=provider, retain_contents=[], count_view=count)
    assert result["continuation"] == "incomplete_history"
    assert result["measured_after"] == 50_000


@pytest.mark.asyncio
async def test_non_continuation_mode_does_not_hard_stop_above_bundle_max_tokens_on_1m_window():
    """Fable N2 regression: when foreground_continuation is False (e.g. root bundle.md
    default max_tokens=200_000), a 1M-window provider with a 260K tail must still dispatch
    instead of hitting an unrecoverable hard stop at 200K.
    """
    rows = [
        {"role": "system", "content": "Required instructions"},
        {"role": "user", "content": "Large tail " + "w" * 20_000},
    ]
    for exact in (True, False):
        ctx = BoundaryContextManager({
            "foreground_continuation": False,
            "max_tokens": 200_000,
            "compaction_notice_enabled": False,
        })
        await ctx.set_messages(rows)
        provider = ColdWarmProvider(real_window=1_000_000, real_output=64_000)
        provider.warm = True

        async def count(view, _exact=exact):
            req = ChatRequest(messages=[Message(**r) for r in view])
            decision = {
                "estimated_input_tokens": 260_000,
                "input_limit_tokens": 936_000,
                "max_output_tokens": 64_000,
            }
            if _exact:
                decision["measurement"] = {
                    "kind": "provider_count",
                    "source": "fixture",
                    "input_tokens": 260_000,
                }
            return {"dispatch": req, "budget_decision": decision}

        result = await ctx.get_measured_request_view(provider=provider, retain_contents=[], count_view=count)
        assert result["policy_budget"] == 936_000


@pytest.mark.asyncio
async def test_checkpointed_cold_probe_rejects_permanent_invalid_request_and_unmeasured_fallback():
    """Astra CM-R3-1 regression:
    1. A permanent invalid_request count_failure on a checkpointed cold probe must propagate
       (not be swallowed by the loop RequestMeasurementUnavailable compatibility path).
    2. A genuine loop measurement-unavailable error on a checkpointed cold probe followed by
       budget_decision=None must fail closed instead of admitting an unmeasured continuation.
    """
    rows = [
        {"role": "system", "content": "Required instructions"},
        {"role": "user", "content": "Original goal"},
        {"role": "assistant", "content": "Done initial"},
        {"role": "user", "content": "Continue"},
    ]
    for idx in range(20):
        rows.extend(_tool_exchange(f"p-{idx}", "q" * 45_000, assistant_text=f"Step {idx}"))
    rows.append({"role": "user", "content": "Next step"})

    # Part 1: invalid_request with retryable=False propagates even on checkpointed probe.
    ctx_perm = BoundaryContextManager({
        "foreground_continuation": True,
        "compaction_schedule": "after_turn",
        "compaction_notice_enabled": False,
    })
    await ctx_perm.set_messages(rows)
    ctx_perm.summary = (4, "Saved summary")
    ctx_perm.summary_identity = {"provider": "gemini", "model": "gemini-4-neon"}
    provider = ColdWarmProvider(real_window=1_000_000, real_output=65_536)

    class InvalidRequestCountError(RuntimeError):
        def __init__(self):
            super().__init__("invalid request")
            self.count_failure = {"category": "invalid_request", "retryable": False}

    async def count_perm(view):
        raise InvalidRequestCountError()

    with pytest.raises(InvalidRequestCountError):
        await ctx_perm.get_measured_request_view(provider=provider, retain_contents=[], count_view=count_perm)

    # Part 2: genuine loop invalid_response followed by budget_decision=None fails closed.
    ctx_unmeas = BoundaryContextManager({
        "foreground_continuation": True,
        "compaction_schedule": "after_turn",
        "compaction_notice_enabled": False,
    })
    await ctx_unmeas.set_messages(rows)
    ctx_unmeas.summary = (4, "Saved summary")
    ctx_unmeas.summary_identity = {"provider": "gemini", "model": "gemini-4-neon"}

    class LoopUnavailable(RuntimeError):
        def __init__(self):
            super().__init__("no usable provider count")
            self.count_failure = {"category": "invalid_response", "retryable": False}

    first = True

    async def count_loop_then_none(view):
        nonlocal first
        if first:
            first = False
            raise LoopUnavailable()
        return {"dispatch": ChatRequest(messages=[Message(**r) for r in view]), "budget_decision": None}

    with pytest.raises(LoopUnavailable):
        await ctx_unmeas.get_measured_request_view(
            provider=provider, retain_contents=[], count_view=count_loop_then_none
        )


@pytest.mark.asyncio
async def test_non_conservative_retaining_path_allows_calibrated_4_bytes_per_token_provider():
    """Fable N3 regression: on the default non-conservative retaining path (hard_fit=False),
    a calibrated ~4 bytes/token provider estimating 90,884 against a 95,904 limit on a
    ~330KB prose prompt must dispatch rather than being falsely rejected by a 3-bytes/token floor.
    """
    class CalibratedFourByteProvider:
        def get_info(self):
            return {"defaults": {"context_window": 116_000, "max_output_tokens": 16_000}}

        def request_budget(self, request, *, context_estimate=0, **kwargs):
            raw_bytes = len(request.model_dump_json().encode("utf-8"))
            est = max(context_estimate, math.ceil(raw_bytes * 0.275))
            return {
                "estimated_input_tokens": est,
                "input_limit_tokens": 95_904,
                "max_output_tokens": 16_000,
                "context_token_budget": 95_904,
                "context_window_tokens": 116_000,
            }

    ctx = BoundaryContextManager({"compaction_notice_enabled": False})
    await ctx.set_messages([
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "word " * 66_000},  # ~330 KB -> ~82.5K chars/4, ~90.8K @ 0.275, ~110K @ 1/3
    ])
    view = await ctx.get_messages_for_request_retaining(
        retain_contents=[], provider=CalibratedFourByteProvider(), hard_fit=False
    )
    assert len(view) == 2




