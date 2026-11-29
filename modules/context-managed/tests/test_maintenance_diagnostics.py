"""Observe actual maintenance without changing request, cancellation or save authority."""
import asyncio
import copy
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from amplifier_module_context_managed.boundary import mount_boundary
from amplifier_module_context_managed.maintenance_diagnostics import Attempt, checkpoint_status, failure
from amplifier_module_context_managed.settled_maintenance import schedule
from .test_autonomous_compaction import provider
from .test_ordinary_settled_fitting import exchange, manager
from .test_settled_foreground import attempt

COUNT_ID = "f17d2b46-86b0-46f9-8edc-cb1f0ce2c19f"


async def prepared():
    rows = [{"role": "user", "content": "Original objective; preserve Stop."}]
    for index in range(24):
        rows.extend(exchange(str(index), size=400))
    ctx = await manager(rows, compaction_schedule="after_turn", summarize_trigger=.2,
                        native_min_new_tokens=0, archive_recovery=True)
    ctx._maintenance_requested = True
    model = provider()
    model.request_budget = lambda request, **kw: attempt([], len(str(request.messages)) // 4)["budget_decision"]
    return ctx, model, copy.deepcopy(rows)


async def count(view):
    return attempt(view, len(str(view)) // 4)


@pytest.mark.asyncio
async def test_count_failure_is_visible_before_any_paid_request_or_checkpoint():
    ctx, model, original = await prepared()
    error = RuntimeError("PRIVATE MESSAGE AND API KEY")
    error.context_count_unavailable = False
    error.count_failure = {"category": "request_error", "httpStatus": 400, "retryable": False,
                           "count_id": COUNT_ID, "request_id": "PRIVATE", "message": "PRIVATE"}
    failed_count = AsyncMock(side_effect=error)
    saved = []
    ctx.persist_checkpoint = lambda: saved.append(True)
    assert schedule(ctx, model, failed_count, [])
    task = ctx._maintenance_task
    results = await asyncio.gather(task, return_exceptions=True)
    assert results == [error]
    record = checkpoint_status(ctx)["maintenance"]["lastAttempt"]
    assert record["phase"] == "counting" and record["outcome"] == "failed"
    assert record["failure"] == {"kind": "count_unavailable", "category": "request_error", "statusCode": 400,
                                 "retryable": False, "countId": COUNT_ID}
    assert record["countCalls"] == 1 and record["paidCalls"] == 0
    assert not record["checkpointSaved"] and not record["unconfirmedPaidWork"]
    assert "PRIVATE" not in json.dumps(record)
    failed_count.assert_awaited_once()
    model.compact_context.assert_not_awaited()
    assert saved == [] and ctx.messages == original
    ctx._maintenance_requested = True
    assert not schedule(ctx, model, failed_count, [])
    assert checkpoint_status(ctx)["maintenance"]["lastAdmission"]["reason"] == "revision_already_attempted"
    assert checkpoint_status(ctx)["maintenance"]["lastAttempt"] == record


@pytest.mark.asyncio
async def test_active_counter_and_explicit_stop_remain_observable_without_restart():
    ctx, model, original = await prepared()
    entered, release = asyncio.Event(), asyncio.Event()
    async def blocked_count(view):
        entered.set()
        await release.wait()
        return await count(view)
    assert schedule(ctx, model, blocked_count, [], waiting=True)
    task = ctx._maintenance_task
    try:
        await asyncio.wait_for(entered.wait(), 2)
        snapshot = checkpoint_status(ctx)
        assert snapshot["maintenance"]["active"]["phase"] == "counting"
        ctx._maintenance_requested = True
        assert not schedule(ctx, model, blocked_count, [], waiting=True)
        assert checkpoint_status(ctx)["maintenance"]["lastAdmission"]["reason"] == "already_running"
        snapshot["maintenance"]["active"]["phase"] = "tampered"
        assert checkpoint_status(ctx)["maintenance"]["active"]["phase"] == "counting"
        ctx._is_cancelled = lambda: True
        ctx.cancel_settled_compaction()
        await asyncio.gather(task, return_exceptions=True)
        record = checkpoint_status(ctx)["maintenance"]["lastAttempt"]
        assert record["outcome"] == "cancelled_or_superseded"
        assert record["countCalls"] == 1 and record["paidCalls"] == 0
        assert "active" not in checkpoint_status(ctx)["maintenance"]
        assert ctx.messages == original and not ctx.summary
        model.compact_context.assert_not_awaited()
    finally:
        release.set()
        ctx.cancel_settled_compaction()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [False, True])
async def test_saved_checkpoint_and_unknown_paid_result_are_distinct(timeout):
    ctx, model, original = await prepared()
    saved = []
    ctx.persist_checkpoint = lambda: saved.append(copy.deepcopy(ctx.summary)) or True
    if timeout:
        model.compact_context.side_effect = TimeoutError("PRIVATE payload")
    assert schedule(ctx, model, count, [])
    task = ctx._maintenance_task
    await asyncio.gather(task, return_exceptions=True)
    record = checkpoint_status(ctx)["maintenance"]["lastAttempt"]
    assert record["countCalls"] > 0 and record["paidCalls"] == 1
    assert model.compact_context.await_count == 1
    assert record["unconfirmedPaidWork"] is timeout
    assert record["checkpointSaved"] is not timeout
    assert record["checkpointPublished"] is not timeout
    assert record["outcome"] == ("failed" if timeout else "saved")
    assert bool(saved) is not timeout and bool(ctx.summary) is not timeout
    assert ctx.messages == original
    assert "PRIVATE" not in json.dumps(record)
    if timeout:
        await ctx.add_message({"role": "user", "content": "New instruction"})
        ctx._maintenance_requested = True
        assert not schedule(ctx, model, count, [])
        assert checkpoint_status(ctx)["maintenance"]["lastAdmission"]["reason"] == "unconfirmed_paid_work"
        assert model.compact_context.await_count == 1


@pytest.mark.asyncio
async def test_mounted_status_is_detached_and_does_not_persist_observations():
    caps, mounted = {}, {}
    async def mount(name, value):
        mounted[name] = value
    coordinator = SimpleNamespace(mount=mount, hooks=None, get_capability=caps.get,
        register_capability=caps.__setitem__, register_contributor=lambda *args: None)
    await mount_boundary(coordinator, {"durable_checkpoints": True, "foreground_continuation": True})
    ctx = mounted["context"]
    await ctx.set_messages([{"role": "user", "content": "Private original"}])
    before = copy.deepcopy(ctx._checkpoint_state())
    observation = Attempt(ctx, ctx.revision, False)
    observation.phase("counting")
    status = caps["context.checkpoint.status"]()
    assert status["maintenance"]["active"]["phase"] == "counting"
    status["maintenance"]["active"]["phase"] = "changed"
    assert caps["context.checkpoint.status"]()["maintenance"]["active"]["phase"] == "counting"
    assert ctx._checkpoint_state() == before
    assert "maintenance" not in ctx.checkpoint_status


def test_untrusted_error_attributes_and_numbers_cannot_escape_finite_observation():
    class HostileError(Exception):
        @property
        def count_failure(self):
            raise AssertionError("Never invoke provider properties")
        @property
        def context_count_unavailable(self):
            raise AssertionError("Never invoke provider properties")
    assert failure(HostileError("SECRET")) == {"kind": "other"}
    error = RuntimeError("SECRET")
    error.count_failure = {"category": "SECRET", "status": True, "retryable": "SECRET"}
    assert failure(error) == {"kind": "count_unavailable"}
    ctx = SimpleNamespace(revision=4, checkpoint_status={}, _foreground_unconfirmed=False)
    observation = Attempt(ctx, 4, False)
    observation.finish("no_checkpoint", budget={"semantic_input_tokens": float("nan"),
        "semantic_policy_budget": float("inf"), "semantic_trigger": True,
        "source_messages": 999, "provider_raw": "SECRET"})
    assert checkpoint_status(ctx)["maintenance"]["lastAttempt"]["budget"] == {"source_messages": 999}


@pytest.mark.asyncio
async def test_success_and_later_failure_keep_distinct_provider_count_ids_without_replay():
    ctx = SimpleNamespace(revision=4, checkpoint_status={}, _foreground_unconfirmed=False)
    observation = Attempt(ctx, 4, True)
    decision = attempt([], 123)
    decision["budget_decision"]["measurement"]["count_id"] = COUNT_ID
    successful = AsyncMock(return_value=decision)
    assert await observation.count(successful, []) is decision
    successful.assert_awaited_once_with([])
    active = checkpoint_status(ctx)["maintenance"]["active"]
    assert active["reportedCount"]["countId"] == COUNT_ID
    assert active["reportedCount"]["measured_input_tokens"] == 123
    error = RuntimeError("PRIVATE")
    failed_id = "0549909e-f3d0-45a6-9269-afba13c603fd"
    error.count_failure = {"count_id": failed_id, "httpStatus": 400}
    failed = AsyncMock(side_effect=error)
    with pytest.raises(RuntimeError) as raised:
        await observation.count(failed, [])
    assert raised.value is error
    observation.finish("failed", error=error)
    record = checkpoint_status(ctx)["maintenance"]["lastAttempt"]
    assert record["reportedCount"]["countId"] == COUNT_ID
    assert record["failure"]["countId"] == failed_id
    assert record["countCalls"] == 2 and record["paidCalls"] == 0
    failed.assert_awaited_once_with([])
    assert decision["budget_decision"]["measurement"]["count_id"] == COUNT_ID


@pytest.mark.asyncio
@pytest.mark.parametrize("identity", [None, True, [], "private", COUNT_ID.upper(),
    COUNT_ID.replace("-", ""), "{" + COUNT_ID + "}", COUNT_ID + "\n", "x" * 100000],
    ids=["missing", "boolean", "list", "prose", "uppercase", "compact", "braces", "newline", "oversized"])
async def test_only_canonical_finite_count_ids_survive_failure_and_success(identity):
    error = RuntimeError("PRIVATE")
    error.count_failure = {"count_id": identity}
    assert failure(error) == {"kind": "count_unavailable"}
    ctx = SimpleNamespace(revision=4, checkpoint_status={}, _foreground_unconfirmed=False)
    observation = Attempt(ctx, 4, False)
    decision = attempt([], 123)
    decision["budget_decision"]["measurement"]["count_id"] = identity
    callback = AsyncMock(return_value=decision)
    assert await observation.count(callback, []) is decision
    assert "countId" not in checkpoint_status(ctx)["maintenance"]["active"]["reportedCount"]
    callback.assert_awaited_once()
