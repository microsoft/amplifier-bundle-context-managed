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
    """A 300K-token chat resuming on a cold 1M provider should not drop history on Iter 1."""
    rows = _history_with_checkpoint(12, payload_chars=40_000)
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
async def test_cold_provider_respects_explicit_max_tokens_cap():
    """Cold provider probing must never bypass an explicitly configured max_tokens cap."""
    rows = _history_with_checkpoint(12, payload_chars=40_000)
    cold = ColdWarmProvider()
    warm = ColdWarmProvider()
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
        ctx.summary = (4, "Prior checkpoint summary")
        ctx.summary_identity = {"provider": "gemini", "model": "gemini-4-neon"}

        async def count(view, _p=provider):
            req = ChatRequest(messages=[Message(**r) for r in view])
            decision = await _p.request_budget(req)
            return {"dispatch": req, "budget_decision": decision}

        results.append(
            await ctx.get_measured_request_view(
                provider=provider, retain_contents=[], count_view=count
            )
        )

    # Both cold and warm must enforce max_tokens=16_000 identically (bounded continuation).
    assert results[0]["continuation"] == "incomplete_history"
    assert results[1]["continuation"] == "incomplete_history"
    assert results[0]["measured_after"] == results[1]["measured_after"]


@pytest.mark.asyncio
async def test_cold_provider_with_large_max_tokens_probes_and_does_not_get_stuck():
    """Cold provider with max_tokens=400_000 and ~120K history probes on Iter 1 without sticking."""
    rows = _history_with_checkpoint(12, payload_chars=40_000)
    ctx = BoundaryContextManager({
        "foreground_continuation": True,
        "compaction_schedule": "after_turn",
        "max_tokens": 400_000,
        "compaction_notice_enabled": False,
    })
    await ctx.set_messages(rows)
    ctx.summary = (4, "Prior checkpoint summary")
    ctx.summary_identity = {"provider": "gemini", "model": "gemini-4-neon"}
    provider = ColdWarmProvider()

    async def count(view):
        req = ChatRequest(messages=[Message(**r) for r in view])
        decision = await provider.request_budget(req)
        return {"dispatch": req, "budget_decision": decision}

    first = await ctx.get_measured_request_view(
        provider=provider, retain_contents=[], count_view=count
    )
    assert provider.warm is True
    assert first.get("continuation") != "incomplete_history"
    assert "Prior checkpoint summary" in str(first["base_view"])


@pytest.mark.asyncio
async def test_cold_probe_real_runtime_error_count_failure_falls_back_and_recovers_on_iter2():
    """Real RequestMeasurementUnavailable(RuntimeError) with count_failure falls back on Iter 1 and recovers on Iter 2."""
    rows = _history_with_checkpoint(12, payload_chars=40_000)
    ctx = BoundaryContextManager({
        "foreground_continuation": True,
        "compaction_schedule": "after_turn",
        "compaction_notice_enabled": False,
    })
    await ctx.set_messages(rows)
    ctx.summary = (4, "Recoverable checkpoint summary")
    ctx.summary_identity = {"provider": "gemini", "model": "gemini-4-neon"}
    provider = ColdWarmProvider()

    class RequestMeasurementUnavailable(RuntimeError):
        def __init__(self, msg: str):
            super().__init__(msg)
            self.count_failure = {"kind": "measurement_unavailable", "reason": msg}

    fail_first = True

    async def count(view):
        nonlocal fail_first
        if fail_first and "Recoverable checkpoint summary" in str(view):
            fail_first = False
            raise RequestMeasurementUnavailable("No usable provider input count was returned")
        req = ChatRequest(messages=[Message(**r) for r in view])
        decision = await provider.request_budget(req)
        return {"dispatch": req, "budget_decision": decision}

    first = await ctx.get_measured_request_view(
        provider=provider, retain_contents=[], count_view=count
    )
    assert first["continuation"] == "incomplete_history"
    assert "Recoverable checkpoint summary" not in str(first["base_view"])

    # Because Iter 1 fell back on a count failure (not an authoritative over-limit result),
    # Iter 2 re-probes once warm and recovers the full checkpoint view instead of staying stuck.
    for row in exchange("iter-2-after-transient-count", size=64):
        await ctx.add_message(row)
    second = await ctx.get_measured_request_view(
        provider=provider, retain_contents=[], count_view=count
    )
    assert second.get("continuation") != "incomplete_history"
    assert "Recoverable checkpoint summary" in str(second["base_view"])

    # Unrelated non-measurement errors (e.g. ValueError) must still propagate, not be swallowed.
    cold_ctx = BoundaryContextManager({
        "foreground_continuation": True,
        "compaction_schedule": "after_turn",
        "compaction_notice_enabled": False,
    })
    await cold_ctx.set_messages(rows)
    cold_ctx.summary = (4, "Checkpoint summary")
    cold_ctx.summary_identity = {"provider": "gemini", "model": "gemini-4-neon"}
    cold_provider = ColdWarmProvider()

    async def bad_count(view):
        raise ValueError("unexpected programmer bug")

    with pytest.raises(ValueError, match="unexpected programmer bug"):
        await cold_ctx.get_measured_request_view(
            provider=cold_provider, retain_contents=[], count_view=bad_count
        )


@pytest.mark.asyncio
async def test_active_continuation_window_does_not_jump_back_to_oversized_checkpoint_on_iter2():
    """Discriminating regression: estimate <= warm budget, measured count > limit (fails on main)."""
    # Warm budget = 24,000 - 2,000 - 4,096 = 17,904. Estimate (~14K) <= 17,904 so
    # checkpoint_rows IS attempted first, and > 17,904 // 2 so select_window omits history.
    rows = _history_with_checkpoint(12, payload_chars=2_200)
    ctx = BoundaryContextManager({
        "foreground_continuation": True,
        "compaction_schedule": "after_turn",
        "compaction_notice_enabled": False,
    })
    await ctx.set_messages(rows)
    ctx.summary = (4, "Stale checkpoint summary")
    ctx.summary_identity = {"provider": "gemini", "model": "gemini-4-neon"}
    provider = ColdWarmProvider(real_window=24_000, real_output=4_000)
    provider.warm = True

    async def count_iter1(view):
        tokens = 25_000 if ("Stale checkpoint summary" in str(view) or len(view) >= len(rows)) else 5_000
        return attempt(view, tokens, limit=20_000)

    first = await ctx.get_measured_request_view(
        provider=provider, retain_contents=[], count_view=count_iter1
    )
    assert first["continuation"] == "incomplete_history"
    assert ctx._continuation_ranges

    for row in exchange("iter-2-bash", size=64):
        await ctx.add_message(row)

    dispatched_views: list[str] = []

    async def count_iter2(view):
        dispatched_views.append(str(view))
        return attempt(view, 5_000, limit=20_000)

    second = await ctx.get_measured_request_view(
        provider=provider, retain_contents=[], count_view=count_iter2
    )
    assert second["continuation"] == "incomplete_history"
    assert all("Stale checkpoint summary" not in v for v in dispatched_views)
    assert "iter-2-bash" in str(second["base_view"])

    # Once a NEW checkpoint advances (or re-issues with new text), Iter 3 adopts it.
    ctx.summary = (len(ctx.messages) - 4, "Fresh compacted summary")
    third = await ctx.get_measured_request_view(
        provider=provider, retain_contents=[], count_view=count_iter2
    )
    assert third.get("continuation") != "incomplete_history"
    assert "Fresh compacted summary" in str(third["base_view"])


@pytest.mark.asyncio
async def test_lazy_preserve_evidence_checkpoint_restoration_keeps_continuation_stable():
    """Restoring a checkpoint lazily inside preserve_evidence() must not reset Iter 2."""
    rows = _history_with_checkpoint(12, payload_chars=2_200)
    ctx = BoundaryContextManager({
        "foreground_continuation": True,
        "compaction_schedule": "after_turn",
        "durable_checkpoints": True,
        "compaction_notice_enabled": False,
    })
    await ctx.set_messages(rows)
    provider = ColdWarmProvider(real_window=24_000, real_output=4_000)
    provider.warm = True

    async def preserve(messages):
        if ctx.summary is None:
            ctx.summary = (4, "Lazily restored checkpoint")
            ctx.summary_identity = {"provider": "gemini", "model": "gemini-4-neon"}
        return [{"path": "transcript.jsonl"}]

    ctx.preserve_evidence = preserve

    async def count_iter1(view):
        tokens = 25_000 if ("Lazily restored checkpoint" in str(view) or len(view) >= len(rows)) else 5_000
        return attempt(view, tokens, limit=20_000)

    first = await ctx.get_measured_request_view(
        provider=provider, retain_contents=[], count_view=count_iter1
    )
    assert first["continuation"] == "incomplete_history"
    assert ctx._continuation_ranges

    for row in exchange("iter-2-lazy", size=64):
        await ctx.add_message(row)

    seen_iter2: list[str] = []

    async def count_iter2(view):
        seen_iter2.append(str(view))
        return attempt(view, 5_000, limit=20_000)

    second = await ctx.get_measured_request_view(
        provider=provider, retain_contents=[], count_view=count_iter2
    )
    assert second["continuation"] == "incomplete_history"
    assert all("Lazily restored checkpoint" not in v for v in seen_iter2)


@pytest.mark.asyncio
async def test_foreground_continuation_trims_history_before_crushing_output_cap():
    """Discriminating regression: estimate <= warm budget, measured > limit (fails on main)."""
    rows = _history_with_checkpoint(12, payload_chars=2_200)
    ctx = BoundaryContextManager({
        "foreground_continuation": True,
        "compaction_schedule": "after_turn",
        "compaction_notice_enabled": False,
    })
    await ctx.set_messages(rows)
    ctx.summary = (4, "Stale summary")
    ctx.summary_identity = {"provider": "gemini", "model": "gemini-4-neon"}
    provider = ColdWarmProvider(real_window=24_000, real_output=4_000)
    provider.warm = True

    fit_output = AsyncMock(
        side_effect=AssertionError("fit_output must not crush output when trimmable history exists")
    )

    async def count(view):
        req = ChatRequest(messages=[Message(**r) for r in view])
        measured = 25_000 if ("Stale summary" in str(view) or len(view) >= len(rows)) else 5_000
        return {
            "dispatch": req,
            "budget_decision": {
                "estimated_input_tokens": measured,
                "input_limit_tokens": 20_000,
                "max_output_tokens": 4_000,
                "measurement": {
                    "kind": "provider_count",
                    "source": "fixture",
                    "input_tokens": measured,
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
    """Prefix-keyed deduplication lets long autonomous turns compact again as checkpoints advance."""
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
async def test_persistently_declined_compaction_buys_at_most_one_summary_across_autonomous_iterations():
    """Declined or unshrinkable paid summaries latch per (human_key, checkpoint_through) — no unbounded re-buys."""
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
    # Storage declines every checkpoint candidate.
    ctx.persist_checkpoint = lambda *a, **kw: False
    provider = ColdWarmProvider(real_window=20_000, real_output=4_000)
    provider.warm = True

    async def count(view):
        req = ChatRequest(messages=[Message(**r) for r in view])
        size = len(req.model_dump_json().encode()) // 4
        return attempt(view, size, limit=16_000)

    for step in range(6):
        ctx._maintenance_requested = True
        assert ctx.schedule_waiting_compaction(
            provider=provider, count_view=count, retain_contents=[]
        )
        await asyncio.gather(ctx._maintenance_task, return_exceptions=True)
        for row in exchange(f"iter-{step}", size=1_500):
            await ctx.add_message(row)

    # Exactly ONE paid summary across all 6 iterations when nothing could publish.
    assert ctx.summary is None
    assert provider.summaries == 1


@pytest.mark.asyncio
async def test_transient_probe_then_measured_oversized_upgrades_to_authoritative():
    """Iter 1 unavailable -> Iter 2 measured oversized upgrades fixed window to authoritative so Iter 3 skips checkpoint."""
    rows = _history_with_checkpoint(12, payload_chars=40_000)
    ctx = BoundaryContextManager({
        "foreground_continuation": True,
        "compaction_schedule": "after_turn",
        "compaction_notice_enabled": False,
    })
    await ctx.set_messages(rows)
    ctx.summary = (4, "Oversized checkpoint")
    ctx.summary_identity = {"provider": "gemini", "model": "gemini-4-neon"}
    provider = ColdWarmProvider(real_window=400_000, real_output=40_000)

    class RequestMeasurementUnavailable(RuntimeError):
        def __init__(self, msg: str):
            super().__init__(msg)
            self.count_failure = {"kind": "measurement_unavailable", "reason": msg}

    # Iter 1: cold probe (~240K > 200K fallback) fails with real count_failure RuntimeError -> bounded window (non-authoritative)
    async def count_iter1(view):
        if "Oversized checkpoint" in str(view):
            raise RequestMeasurementUnavailable("transient countTokens error")
        provider.warm = True
        return attempt(view, 50_000, limit=360_000)

    r1 = await ctx.get_measured_request_view(
        provider=provider, retain_contents=[], count_view=count_iter1
    )
    assert r1["continuation"] == "incomplete_history"
    assert ctx._continuation_authoritative is False

    # Iter 2: now warm, re-probes checkpoint -> measured over limit, reuses fixed window -> upgrades to authoritative!
    for row in exchange("iter-2-step", size=64):
        await ctx.add_message(row)

    async def count_iter2(view):
        if "Oversized checkpoint" in str(view) or len(view) >= len(ctx.messages):
            return attempt(view, 400_000, limit=360_000)
        return attempt(view, 50_000, limit=360_000)

    r2 = await ctx.get_measured_request_view(
        provider=provider, retain_contents=[], count_view=count_iter2
    )
    assert r2["continuation"] == "incomplete_history"
    assert ctx._continuation_authoritative is True

    # Iter 3: must NOT attempt checkpoint again (would fail if it did!)
    for row in exchange("iter-3-step", size=64):
        await ctx.add_message(row)

    async def count_iter3(view):
        assert "Oversized checkpoint" not in str(view), "Checkpoint must not be re-attempted once proven over limit"
        return attempt(view, 50_000, limit=360_000)

    r3 = await ctx.get_measured_request_view(
        provider=provider, retain_contents=[], count_view=count_iter3
    )
    assert r3["continuation"] == "incomplete_history"
    assert "iter-3-step" in str(r3["base_view"])
