"""The host owns durability; Context calls it only for real summary work."""
import copy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from amplifier_module_context_managed.checkpoint import digest
from amplifier_module_context_managed.errors import CompactionError
from .test_summary_work_budget import context, response


@pytest.mark.asyncio
async def test_optional_journal_absence_preserves_requests_and_history():
    captures = []
    for registered in (False, True):
        manager = await context()
        if registered:
            manager._host_capability = lambda name: (
                AsyncMock(return_value=None) if name == "context.summary_journal" else None)
        provider = SimpleNamespace(complete=AsyncMock(return_value=response()))
        await manager._prepare(provider, None, [])
        captures.append(([call.args[0].model_dump() for call in provider.complete.call_args_list],
                         copy.deepcopy(manager.summary), await manager.get_messages()))
    assert captures[0] == captures[1]


@pytest.mark.asyncio
async def test_cached_validated_piece_never_calls_provider_and_reservation_precedes_dispatch():
    manager = await context()
    records, order = {}, []
    async def reserve(report):
        order.append(('reserve', copy.deepcopy(report)))
        if report['sequence'] == 0:
            return 'Previously confirmed evidence'
        records[report['sequence']] = report
    async def confirm(report, text):
        assert report == records[report['sequence']]
        order.append(('confirm', text))
    async def open_journal(**kwargs):
        return {'through': kwargs['through'], 'reserve': reserve, 'confirm': confirm}
    manager._host_capability = lambda name: open_journal if name == 'context.summary_journal' else None
    async def complete(request):
        assert order[-1][0] == 'reserve'
        assert order[-1][1]['requestSha256'] != digest(request.model_dump(mode='json'))
        order.append(('dispatch', None))
        return response()
    provider = SimpleNamespace(complete=AsyncMock(side_effect=complete))
    await manager._prepare(provider, None, [])
    assert len([row for row in order if row[0] == 'reserve']) == provider.complete.await_count + 1
    assert len([row for row in order if row[0] == 'confirm']) == provider.complete.await_count
    assert 'Previously confirmed evidence' in provider.complete.call_args_list[0].args[0].messages[-1].content


@pytest.mark.asyncio
@pytest.mark.parametrize('phase', ['reserve', 'confirm'])
async def test_failed_journal_acknowledgement_does_not_advance_piece(phase):
    manager = await context()
    async def reserve(report):
        if phase == 'reserve':
            raise CompactionError('recovery_outcome_unknown', 'Private error')
    async def confirm(report, text):
        raise CompactionError('recovery_save_unconfirmed', 'Private error')
    manager._host_capability = lambda name: AsyncMock(return_value={
        'through': 3, 'reserve': reserve, 'confirm': confirm}) if name == 'context.summary_journal' else None
    provider = SimpleNamespace(complete=AsyncMock(return_value=response()))
    with pytest.raises(CompactionError):
        await manager._prepare(provider, None, [])
    assert provider.complete.await_count == int(phase == 'confirm')
    assert manager.summary is None
    assert not manager._summary_progress or manager._summary_progress['completed'] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize('ending,text', [('length', 'incomplete'), ('max_tokens', 'incomplete'),
                                       ('incomplete', 'incomplete'), ('stop', '   ')])
async def test_only_validated_results_can_be_confirmed(ending, text):
    manager = await context()
    confirm = AsyncMock()
    async def reserve(report):
        return None
    manager._host_capability = lambda name: AsyncMock(return_value={
        'through': 3, 'reserve': reserve, 'confirm': confirm}) if name == 'context.summary_journal' else None
    result = response(text)
    result.finish_reason = ending
    provider = SimpleNamespace(complete=AsyncMock(return_value=result))
    with pytest.raises(CompactionError) as error:
        await manager._prepare(provider, None, [])
    assert error.value.code == 'uncounted_rebuild_unknown'
    assert provider.complete.await_count == 1
    confirm.assert_not_awaited()


@pytest.mark.asyncio
async def test_journal_canonicalizes_text_only_when_registered():
    captures = []
    for enabled in (False, True):
        manager = await context()
        async def reserve(report):
            return None
        manager._host_capability = lambda name: (
            AsyncMock(return_value={'through': 3, 'reserve': reserve, 'confirm': AsyncMock()})
            if enabled and name == 'context.summary_journal' else None)
        provider = SimpleNamespace(complete=AsyncMock(return_value=response()))
        await manager._prepare(provider, None, [])
        captures.append([call.args[0].model_dump() for call in provider.complete.call_args_list])
    assert captures[0] != captures[1]  # Journal source is sorted before partition.
    assert len(captures[0]) == len(captures[1])
    assert [{k: v for k, v in request.items() if k != "messages"} for request in captures[0]] == [
        {k: v for k, v in request.items() if k != "messages"} for request in captures[1]]
