"""Measured maintenance during a delegate wait keeps canonical action receipts."""

import asyncio
import copy
import json
from unittest.mock import AsyncMock

import pytest

from .test_autonomous_compaction import provider as native_provider
from .test_ordinary_settled_fitting import assert_protocol, exchange, manager
from .test_settled_foreground import attempt


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", [
    "complete", "human_input", "delegate_settled", "new_delegate_spawned",
    "stop", "stop_late_response", "history_replaced", "provider_changed", "writer_changed",
])
async def test_wait_checkpoint_compacts_once_without_rewriting_active_delegate(outcome):
    rows = [{"role": "system", "content": "Keep Stop and never replay a delegate."},
            {"role": "user", "content": "ORIGINAL LONG RUNNING GOAL"}]
    for index in range(24):
        rows.extend(exchange(f"finished-{index}", size=400))
    rows.extend([
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "original-call", "name": "delegate", "arguments": {"task": "finish once"}}]},
        {"role": "tool", "tool_call_id": "original-call", "content": json.dumps({
            "job_id": "original-job", "status": "pending"})},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "wait-call", "name": "live_job", "arguments": {
                "action": "wait", "job_id": "original-job"}}]},
    ])
    original = copy.deepcopy(rows)
    context = await manager(rows, compaction_schedule="after_turn", summarize_trigger=.2,
                            native_min_new_tokens=0, archive_recovery=True)
    operations = [{"job_id": "original-job", "call_id": "original-call", "status": "pending"}]
    context.active_operations = lambda: operations
    stopped = False
    context._is_cancelled = lambda: stopped
    model = native_provider()
    model.request_budget = lambda request, **kwargs: attempt([], len(str(request.messages)) // 4)["budget_decision"]
    started, finish = asyncio.Event(), asyncio.Event()
    cancellation_seen = asyncio.Event()
    response = model.compact_context.return_value

    async def summarize(*args, **kwargs):
        started.set()
        try:
            await finish.wait()
        except asyncio.CancelledError:
            if outcome != "stop_late_response":
                raise
            cancellation_seen.set()
            await finish.wait()  # An actual remote response can outlive Stop.
        return response

    model.compact_context = AsyncMock(side_effect=summarize)

    async def count(view):
        return attempt(view, len(str(view)) // 4)

    async def foreground():
        return await context.get_measured_request_view(provider=model, count_view=count, retain_contents=[])

    before = await foreground()
    assert model.compact_context.await_count == 0
    assert context.schedule_waiting_compaction(provider=model, count_view=count, retain_contents=[])
    task = context._maintenance_task
    try:
        await asyncio.wait_for(started.wait(), 2)
        assert not context.schedule_waiting_compaction(provider=model, count_view=count, retain_contents=[])
        assert context.messages == original
        assert operations[0]["status"] == "pending"
        if outcome == "human_input":
            await context.add_message({"role": "user", "content": "NEW HUMAN MESSAGE"})
            visible = await asyncio.wait_for(foreground(), 2)
            assert "NEW HUMAN MESSAGE" in str(visible["base_view"])
        elif outcome in {"stop", "stop_late_response"}:
            stopped = True
            context.cancel_settled_compaction()
            if outcome == "stop_late_response":
                await asyncio.wait_for(cancellation_seen.wait(), 2)
        elif outcome == "delegate_settled":
            operations[0]["status"] = "completed"
        elif outcome == "new_delegate_spawned":
            operations.append({"job_id": "second-job", "call_id": "second-call", "status": "queued"})
        elif outcome == "history_replaced":
            await context.set_messages([{"role": "user", "content": "A DIFFERENT CONVERSATION"}])
        elif outcome == "provider_changed":
            model.default_model = "different-model"
        elif outcome == "writer_changed":
            context.persist_checkpoint = lambda: True
        finish.set()
        await asyncio.gather(task, return_exceptions=True)
        assert model.compact_context.await_count == 1
        publishable = {"complete", "human_input", "delegate_settled", "new_delegate_spawned"}
        assert bool(context.summary) == (outcome in publishable)
        if outcome == "history_replaced":
            assert context.messages == [{"role": "user", "content": "A DIFFERENT CONVERSATION"}]
        else:
            assert context.messages[:len(original)] == original
        if outcome in publishable:
            after = await foreground()
            assert after["measured_after"] < before["measured_after"] / 2
            view = after["base_view"]
            assert "ORIGINAL LONG RUNNING GOAL" in str(view)
            assert "original-job" in str(view) and "original-call" in str(view)
            assert "wait-call" in str(view)
            assert_protocol(view)
            assert context.messages[:len(original)] == original
            if outcome == "human_input":
                assert "NEW HUMAN MESSAGE" in str(view)
            assert not context._foreground_unconfirmed
        elif outcome in {"stop", "stop_late_response"}:
            assert not context.schedule_waiting_compaction(provider=model, count_view=count, retain_contents=[])
        elif outcome in {"history_replaced", "provider_changed", "writer_changed"}:
            # A completed remote response remains known even if a contract
            # change prevents publishing the optional checkpoint.
            assert not context._foreground_unconfirmed
    finally:
        finish.set()
        context.cancel_settled_compaction()
        await asyncio.gather(task, return_exceptions=True)
