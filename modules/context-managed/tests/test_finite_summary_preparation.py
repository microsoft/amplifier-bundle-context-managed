"""A finite portable prefix finishes without an implicit batch admission limit."""
import asyncio
import copy

import pytest

from amplifier_module_context_managed.summary import public_messages, source_fragments
from .test_resumable_work_pause import append_tail, large_context, model
from .test_summary_work_budget import IDENTITY, finished, response
from amplifier_module_context_managed.checkpoint import digest
from amplifier_module_context_managed.errors import CompactionError


def sent_sources(provider):
    return [call.args[0].messages[-1].content.split(
        "Next ordered conversation data. Incorporate this evidence into the continuation note:\n", 1)[1]
        for call in provider.complete.call_args_list]


def progress_events(manager):
    return [call.args[1] for call in manager.hooks.emit.call_args_list
            if call.args[0] == "context:compaction_progress"]


@pytest.mark.asyncio
async def test_default_finishes_more_than_sixteen_distinct_pieces_once():
    manager = await large_context()
    provider = model()
    original = copy.deepcopy(await manager.get_messages())
    saved = []
    manager.persist_checkpoint = lambda: saved.append(copy.deepcopy(manager.export_checkpoint(IDENTITY)))

    await manager._prepare(provider, None, [])

    pieces = sent_sources(provider)
    assert len(pieces) > 16 and len(set(pieces)) == len(pieces)
    end = manager.summary[0]
    expected = list(source_fragments(public_messages(original[:end]), manager._summary_source_limit(provider)))
    assert pieces == expected
    assert [row["progress"]["completed"] for row in saved] == list(range(1, len(pieces) + 1))
    progress = progress_events(manager)
    covered = 0
    for row, piece in zip(progress, pieces, strict=True):
        covered += len(piece)
        assert row["source_chars_completed"] == covered
        assert covered + row["source_chars_pending"] == row["source_chars_total"]
        assert row["call_allowance"] is None
    event = finished(manager)[-1]
    assert event["outcome"] == "completed"
    assert event["calls_this_pass"] == event["summary_calls_total"] == len(pieces)
    assert event["call_allowance"] is None and event["source_chars_pending"] == 0
    assert manager._summary_progress is None and manager.summary_failure is None
    assert await manager.get_messages() == original
    await manager._prepare(provider, None, [])
    assert sent_sources(provider) == pieces  # The accepted prefix is not summarized again.


@pytest.mark.asyncio
async def test_restart_with_default_finishes_only_remaining_saved_prefix():
    first = await large_context(summary_max_calls=16)
    original = copy.deepcopy(await first.get_messages())
    provider = model()
    with pytest.raises(CompactionError, match="summary_work_paused"):
        await first._prepare(provider, None, [])
    record = copy.deepcopy(first.export_checkpoint(IDENTITY))
    record_hash = digest(record)
    assert record["progress"]["completed"] == 16
    paid = sent_sources(provider)
    end = record["progress"]["source_revision"]["messages"]
    restored = await large_context()  # No new batch size is needed for the finite remainder.
    assert restored.restore_checkpoint(record, IDENTITY)["status"] == "resuming"
    with_tail = await append_tail(restored)
    provider.complete.reset_mock()

    await restored._prepare(provider, None, [])

    remaining = sent_sources(provider)
    assert len(remaining) > 16 and not set(paid).intersection(remaining)
    expected = list(source_fragments(public_messages(original[:end]), restored._summary_source_limit(provider)))
    assert paid + remaining == expected
    assert restored.summary[0] == end
    assert restored._summary_progress is None
    assert finished(restored)[-1]["resumed_fragments"] == 16
    assert finished(restored)[-1]["call_allowance"] is None
    assert await restored.get_messages() == with_tail
    assert digest(record) == record_hash


@pytest.mark.asyncio
async def test_stop_beyond_sixteen_preserves_only_confirmed_pieces():
    manager = await large_context()
    provider = model()
    original = copy.deepcopy(await manager.get_messages())
    saved = []
    manager.persist_checkpoint = lambda: saved.append(copy.deepcopy(manager.export_checkpoint(IDENTITY)))

    async def complete(request):
        if provider.complete.await_count == 18:
            manager._is_cancelled = lambda: True
        return response()

    provider.complete.side_effect = complete
    with pytest.raises(asyncio.CancelledError):
        await manager._prepare(provider, None, [])

    assert provider.complete.await_count == 18
    assert len(saved) == 17 and saved[-1]["progress"]["completed"] == 17
    assert manager.export_checkpoint(IDENTITY)["progress"]["completed"] == 17
    assert manager.summary is None and manager.summary_failure is None
    assert finished(manager)[-1]["outcome"] == "cancelled"
    assert await manager.get_messages() == original
    with pytest.raises(asyncio.CancelledError):
        await manager._prepare(provider, None, [])
    assert provider.complete.await_count == 18
