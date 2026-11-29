"""Fast foreground batches must not starve an admitted checkpoint's count."""

import asyncio
import copy

import pytest

from .test_autonomous_compaction import provider as native_provider
from .test_ordinary_settled_fitting import exchange, manager
from .test_settled_foreground import attempt


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["append", "before_start", "replace", "provider", "writer", "stop"])
async def test_waiting_preparation_keeps_one_immutable_prefix_across_foreground_work(change):
    rows = [{"role": "user", "content": "ORIGINAL GOAL"}]
    for index in range(24):
        rows.extend(exchange(f"done-{index}", size=400))
    original = copy.deepcopy(rows)
    context = await manager(rows, compaction_schedule="after_turn", summarize_trigger=.2,
                            native_min_new_tokens=0, archive_recovery=True)
    provider = native_provider()
    provider.request_budget = lambda request, **kwargs: attempt([], len(str(request.messages)) // 4)["budget_decision"]
    stopped = False
    context._is_cancelled = lambda: stopped
    count_started, count_release = asyncio.Event(), asyncio.Event()
    counted = []

    async def count(view):
        return attempt(view, len(str(view)) // 4)

    async def background_count(view):
        counted.append(copy.deepcopy(view))
        count_started.set()
        await count_release.wait()
        return await count(view)

    async def foreground():
        return await context.get_measured_request_view(provider=provider, count_view=count, retain_contents=[])

    before = await foreground()
    assert context.schedule_waiting_compaction(provider=provider, count_view=background_count, retain_contents=[])
    task = context._maintenance_task
    try:
        if change != "before_start":
            await asyncio.wait_for(count_started.wait(), 2)
        assert provider.compact_context.await_count == 0
        if change in {"append", "before_start"}:
            await context.add_message({"role": "user", "content": "LATEST USER MESSAGE"})
            visible = await asyncio.wait_for(foreground(), 2)
            assert "LATEST USER MESSAGE" in str(visible["base_view"])
            for index in range(3):
                for row in exchange(f"fast-{index}", size=10):
                    await context.add_message(row)
                await asyncio.wait_for(foreground(), 2)
                assert context._maintenance_task is task and not task.done()
                assert not context.schedule_waiting_compaction(
                    provider=provider, count_view=background_count, retain_contents=[])
            assert not context._foreground_unconfirmed
        elif change == "replace":
            await context.set_messages([{"role": "user", "content": "DIFFERENT HISTORY"}])
        elif change == "provider":
            provider.default_model = "different-provider-route"
        elif change == "writer":
            context.persist_checkpoint = lambda: True
        else:
            stopped = True
            context.cancel_settled_compaction()
        count_release.set()
        await asyncio.gather(task, return_exceptions=change not in {"append", "before_start"})
        if change in {"append", "before_start"}:
            assert provider.compact_context.await_count == 1
            assert context.summary is not None
            assert context.messages[:len(original)] == original
            after = await foreground()
            assert after["measured_after"] < before["measured_after"] / 2
            assert "LATEST USER MESSAGE" in str(after["base_view"])
            assert all("LATEST USER MESSAGE" not in str(view) for view in counted)
        else:
            assert provider.compact_context.await_count == 0
            assert context.summary is None
        assert not context._foreground_unconfirmed
        assert not context._maintenance_waiting
    finally:
        count_release.set()
        context.cancel_settled_compaction()
        await asyncio.gather(task, return_exceptions=True)
