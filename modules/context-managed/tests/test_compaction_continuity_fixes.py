"""Regression tests for holistic compaction continuity fixes (46c95de0)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from amplifier_core import ChatRequest, Message
from amplifier_module_context_managed.boundary import BoundaryContextManager

from .test_ordinary_settled_fitting import exchange
from .test_settled_foreground import attempt


class ColdWarmProvider:
    """Provider that starts with no advertised context_window until first count."""

    name = "gemini"
    default_model = "gemini-4-neon"

    def __init__(self, *, real_window: int = 1_048_576, real_output: int = 65_536):
        self.warm = False
        self.real_window = real_window
        self.real_output = real_output
        self.summaries = 0

    def get_info(self):
        defaults = {"model": self.default_model}
        if self.warm:
            defaults["context_window"] = self.real_window
            defaults["max_output_tokens"] = self.real_output
        return SimpleNamespace(id="gemini", defaults=defaults)

    async def request_budget(self, request, **kwargs):
        self.warm = True
        size = len(request.model_dump_json().encode()) // 4
        return {
            "estimated_input_tokens": size,
            "input_limit_tokens": self.real_window - self.real_output,
            "measurement": {
                "kind": "provider_count",
                "source": "gemini.developer.countTokens",
                "input_tokens": size,
            },
        }

    async def complete(self, request, **kwargs):
        self.summaries += 1
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=f"Summary #{self.summaries}")],
            finish_reason="stop",
            usage=None,
        )


def _history_with_checkpoint(exchanges: int, *, payload_chars: int = 40_000):
    rows = [
        {"role": "system", "content": "Required instructions"},
        {"role": "user", "content": "Original goal"},
    ]
    for i in range(exchanges):
        rows.extend(exchange(f"ex-{i}", size=payload_chars))
    rows.append({"role": "user", "content": "Give me a status check."})
    return rows


@pytest.mark.asyncio
async def test_cold_provider_measures_checkpoint_rows_instead_of_200k_fallback_truncation():
    """A 400K-token chat resuming on a cold 1M provider should not drop history on Iter 1."""
    rows = _history_with_checkpoint(12, payload_chars=40_000)  # ~250K-300K tokens (>200K fallback, <983K real)
    ctx = BoundaryContextManager({
        "foreground_continuation": True,
        "compaction_schedule": "after_turn",
        "compaction_notice_enabled": False,
    })
    await ctx.set_messages(rows)
    ctx.summary = (4, "Prior checkpoint summary")
    ctx.summary_identity = {"provider": "gemini", "model": "gemini-4-neon"}
    provider = ColdWarmProvider()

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
    assert "Prior checkpoint summary" in str(result["base_view"])
    assert len(seen_counts) == 1


@pytest.mark.asyncio
async def test_active_continuation_window_does_not_jump_back_to_oversized_checkpoint_on_iter2():
    """Once Iter 1 falls back to _continuation_ranges, Iter 2 stays stable until checkpoint advances."""
    rows = _history_with_checkpoint(16, payload_chars=8_000)
    ctx = BoundaryContextManager({
        "foreground_continuation": True,
        "compaction_schedule": "after_turn",
        "max_tokens": 20_000,
        "compaction_notice_enabled": False,
    })
    await ctx.set_messages(rows)
    ctx.summary = (4, "Stale checkpoint summary")
    ctx.summary_identity = {"provider": "gemini", "model": "gemini-4-neon"}
    provider = ColdWarmProvider(real_window=24_000, real_output=4_000)

    async def count(view):
        provider.warm = True
        # Checkpoint view is oversized (> 20K); bounded continuation window fits.
        tokens = 25_000 if "Stale checkpoint summary" in str(view) else len(str(view)) // 4
        return attempt(view, tokens, limit=20_000)

    first = await ctx.get_measured_request_view(
        provider=provider, retain_contents=[], count_view=count
    )
    assert first["continuation"] == "incomplete_history"
    assert ctx._continuation_ranges

    # Append a small tool batch (Iter 2 of the same turn), with provider now warm.
    for row in exchange("iter-2-bash", size=64):
        await ctx.add_message(row)

    dispatched_views: list[str] = []

    async def count_iter2(view):
        dispatched_views.append(str(view))
        # Even if a loose heuristic thought checkpoint_rows fit, Iter 2 must stay
        # on _continuation_ranges and never re-try the stale checkpoint view.
        return attempt(view, 5_000, limit=20_000)

    second = await ctx.get_measured_request_view(
        provider=provider, retain_contents=[], count_view=count_iter2
    )
    assert second["continuation"] == "incomplete_history"
    assert all("Stale checkpoint summary" not in v for v in dispatched_views)
    assert "iter-2-bash" in str(second["base_view"])

    # Once a NEW checkpoint advances summary[0], Iter 3 immediately adopts it.
    ctx.summary = (len(ctx.messages) - 4, "Fresh compacted summary")
    third = await ctx.get_measured_request_view(
        provider=provider, retain_contents=[], count_view=count_iter2
    )
    assert third.get("continuation") != "incomplete_history"
    assert "Fresh compacted summary" in str(third["base_view"])


@pytest.mark.asyncio
async def test_foreground_continuation_trims_history_before_crushing_output_cap():
    """Optional oversized checkpoint_rows should trim history instead of crushing max_output_tokens."""
    rows = _history_with_checkpoint(20, payload_chars=4_000)
    ctx = BoundaryContextManager({
        "foreground_continuation": True,
        "compaction_schedule": "after_turn",
        "max_tokens": 16_000,
        "compaction_notice_enabled": False,
    })
    await ctx.set_messages(rows)
    ctx.summary = (4, "Stale summary")
    ctx.summary_identity = {"provider": "gemini", "model": "gemini-4-neon"}
    provider = ColdWarmProvider(real_window=20_000, real_output=4_000)
    provider.warm = True

    fit_output = AsyncMock(
        side_effect=AssertionError("fit_output must not crush output when trimmable history exists")
    )

    async def count(view):
        req = ChatRequest(messages=[Message(**r) for r in view])
        size = len(req.model_dump_json().encode()) // 4
        return {
            "dispatch": req,
            "budget_decision": {
                "estimated_input_tokens": size,
                "input_limit_tokens": 16_000,
                "max_output_tokens": 4_000,
                "measurement": {
                    "kind": "provider_count",
                    "source": "fixture",
                    "input_tokens": size,
                },
            },
        }

    result = await ctx.get_measured_request_view(
        provider=provider,
        retain_contents=[],
        count_view=count,
        fit_output=fit_output,
    )

    fit_output.assert_not_awaited()
    assert result["continuation"] == "incomplete_history"
    assert result["outcome"] == "unchanged"


@pytest.mark.asyncio
async def test_foreground_continuation_still_uses_fit_output_on_minimum_candidate():
    """When there is no smaller history left (allowance=0), fit_output remains the last resort."""
    rows = [
        {"role": "system", "content": "Required instructions"},
        {"role": "user", "content": "Single huge required prompt " + "x" * 20_000},
    ]
    ctx = BoundaryContextManager({
        "foreground_continuation": True,
        "compaction_schedule": "after_turn",
        "max_tokens": 16_000,
        "compaction_notice_enabled": False,
    })
    await ctx.set_messages(rows)
    provider = ColdWarmProvider(real_window=20_000, real_output=4_000)
    provider.warm = True

    async def count(view):
        req = ChatRequest(messages=[Message(**r) for r in view])
        return {
            "dispatch": req,
            "budget_decision": {
                "estimated_input_tokens": 17_000,
                "input_limit_tokens": 16_000,
                "max_output_tokens": 4_000,
                "measurement": {
                    "kind": "provider_count",
                    "source": "fixture",
                    "input_tokens": 17_000,
                },
            },
        }

    async def fit_output(view, prev_attempt):
        req = prev_attempt["dispatch"].model_copy(update={"max_output_tokens": 2_000})
        return {
            "dispatch": req,
            "budget_decision": {
                "estimated_input_tokens": 17_000,
                "input_limit_tokens": 18_000,
                "max_output_tokens": 2_000,
                "measurement": {
                    "kind": "provider_count",
                    "source": "fixture",
                    "input_tokens": 17_000,
                },
            },
            "count_calls": 1,
        }

    result = await ctx.get_measured_request_view(
        provider=provider,
        retain_contents=[],
        count_view=count,
        fit_output=fit_output,
    )

    assert result["outcome"] == "reduced_output"
    assert result["final_attempt"]["dispatch"].max_output_tokens == 2_000


@pytest.mark.asyncio
async def test_autonomous_turn_can_compact_multiple_times_without_new_human_message():
    """Publishing a checkpoint must clear _foreground_paid_input so long autonomous turns can compact again."""
    rows = [
        {"role": "system", "content": "Required instructions"},
        {"role": "user", "content": "Run a long autonomous multi-hour workflow"},
    ]
    for i in range(16):
        rows.extend(exchange(f"phase1-{i}", size=1_500))

    ctx = BoundaryContextManager({
        "foreground_continuation": True,
        "compaction_schedule": "after_turn",
        "summarize_trigger": 0.2,
        "max_tokens": 16_000,
        "compaction_notice_enabled": False,
        "archive_recovery": True,
    })
    await ctx.set_messages(rows)
    ctx.evidence_refs = [{"path": "transcript.jsonl"}]
    provider = ColdWarmProvider(real_window=20_000, real_output=4_000)
    provider.warm = True

    async def count(view):
        req = ChatRequest(messages=[Message(**r) for r in view])
        size = len(req.model_dump_json().encode()) // 4
        return attempt(view, size, limit=16_000)

    # First compaction during autonomous turn (no new human message).
    ctx._maintenance_requested = True
    assert ctx.schedule_waiting_compaction(provider=provider, count_view=count, retain_contents=[])
    await asyncio.gather(ctx._maintenance_task)
    assert ctx.summary is not None
    first_through = ctx.summary[0]
    assert provider.summaries == 1
    assert ctx._foreground_paid_input is None

    # Autonomous turn runs many more tool iterations without any new human message.
    for i in range(16):
        for row in exchange(f"phase2-{i}", size=1_500):
            await ctx.add_message(row)

    ctx._maintenance_requested = True
    assert ctx.schedule_waiting_compaction(provider=provider, count_view=count, retain_contents=[])
    await asyncio.gather(ctx._maintenance_task)
    assert ctx.summary[0] > first_through
    assert provider.summaries == 2


@pytest.mark.asyncio
async def test_superseded_waiting_compaction_does_not_deadlock_later_compaction_in_same_turn():
    """If a background compaction is superseded after a confirmed response, later compaction still works."""
    rows = [
        {"role": "system", "content": "Required instructions"},
        {"role": "user", "content": "Run a long autonomous multi-hour workflow"},
    ]
    for i in range(16):
        rows.extend(exchange(f"batch1-{i}", size=1_500))

    ctx = BoundaryContextManager({
        "foreground_continuation": True,
        "compaction_schedule": "after_turn",
        "summarize_trigger": 0.2,
        "max_tokens": 16_000,
        "compaction_notice_enabled": False,
        "archive_recovery": True,
    })
    await ctx.set_messages(rows)
    ctx.evidence_refs = [{"path": "transcript.jsonl"}]
    provider = ColdWarmProvider(real_window=20_000, real_output=4_000)
    provider.warm = True

    started, release = asyncio.Event(), asyncio.Event()
    orig_complete = provider.complete

    async def gated_complete(request, **kwargs):
        started.set()
        await release.wait()
        return await orig_complete(request, **kwargs)

    provider.complete = gated_complete  # type: ignore[method-assign]

    async def count(view):
        req = ChatRequest(messages=[Message(**r) for r in view])
        size = len(req.model_dump_json().encode()) // 4
        return attempt(view, size, limit=16_000)

    ctx._maintenance_requested = True
    assert ctx.schedule_waiting_compaction(provider=provider, count_view=count, retain_contents=[])
    task = ctx._maintenance_task
    await asyncio.wait_for(started.wait(), 2)
    # Supersede via writer change while the confirmed call finishes.
    ctx.persist_checkpoint = lambda: True
    release.set()
    await asyncio.gather(task, return_exceptions=True)

    assert ctx.summary is None
    assert not ctx._foreground_unconfirmed
    assert ctx._foreground_paid_input is None

    # Next tool batch in the same turn must be able to compact and publish.
    provider.complete = orig_complete  # type: ignore[method-assign]
    for row in exchange("batch2-0", size=1_500):
        await ctx.add_message(row)
    ctx._maintenance_requested = True
    assert ctx.schedule_waiting_compaction(provider=provider, count_view=count, retain_contents=[])
    await asyncio.gather(ctx._maintenance_task)
    assert ctx.summary is not None
    assert provider.summaries == 2
