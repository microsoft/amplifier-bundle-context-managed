"""Exact piece identity, including a record cut across real worker processes."""
import asyncio
import copy
import json
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from amplifier_module_context_managed.boundary import SUMMARY_PROMPT
from amplifier_module_context_managed.checkpoint import digest
from amplifier_module_context_managed.errors import CompactionError
from amplifier_module_context_managed.summary import public_messages, summary_prompt, summary_parts

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).parent))
    from test_summary_work_budget import context, history, response
else:
    from .test_summary_work_budget import context, history, response


FACTS = ('FACT_ALPHA', 'FACT_BRAVO', 'OLD_START', 'OLD_END', 'NEW_START', 'NEW_END')


def reordered(value, rng=None):
    if isinstance(value, dict):
        keys = list(value)
        if rng:
            rng.shuffle(keys)
        else:
            keys.reverse()
        return {key: reordered(value[key], rng) for key in keys}
    if isinstance(value, list):
        return [reordered(item, rng) for item in value]
    return value


def cut_history(variant):
    args = ({'alpha': 'FACT_ALPHA ' + 'A' * 2500, 'bravo': 'FACT_BRAVO ' + 'B' * 2500}
            if variant == 'facts' else {
                'old_string': 'OLD_START ' + 'o' * 700 + ' OLD_END',
                'new_string': 'NEW_START ' + 'n' * 700 + ' NEW_END'})
    rows = history()
    return rows[:2] + [
        {'role': 'assistant', 'content': 'Editing.', 'tool_calls': [
            {'id': 'edit-1', 'tool': 'edit_file', 'arguments': args}]},
        {'role': 'tool', 'tool_call_id': 'edit-1', 'name': 'edit_file', 'content': 'edit applied'},
    ] + rows[2:]


async def drive(rows, *, cache=None, stop_after=None, verify_binding=False):
    manager = await context()
    await manager.set_messages(copy.deepcopy(rows))
    reports, requests, saved, reused = [], [], {}, []
    prior_report = None
    async def reserve(report):
        nonlocal prior_report
        prior_report = copy.deepcopy(report)
        reports.append(prior_report)
        if verify_binding:
            progress = manager._summary_progress
            fragment = progress['pending'][0]
            # Pin each named input separately. These must not be removed as
            # redundant merely because another field often changes with it.
            from amplifier_module_context_managed.summary import summary_request
            request = summary_request(SUMMARY_PROMPT, fragment, progress['text'], progress['config'])
            expected = {'source': digest(public_messages(rows[:progress['source_revision']['messages']])),
                'segment': progress['segments'][0], 'piece': digest(fragment),
                'instructions': summary_prompt(SUMMARY_PROMPT, progress['config']),
                'previous': progress['text'], 'request': request.model_dump(mode='json', exclude={'messages'}),
                'options': {}}
            assert report == {'requestSha256': digest(expected), 'optionsSha256': digest({}),
                              'sequence': progress['completed']}
        if stop_after is not None and report['sequence'] >= stop_after:
            raise CompactionError('uncounted_rebuild_paused', 'Synthetic interruption before another reservation')
        old = (cache or {}).get(str(report['sequence']))
        if old:
            assert old['report'] == report, 'A saved piece must match its exact request'
            reused.append(report['sequence'])
            return old['text']
    async def confirm(report, text):
        saved[str(report['sequence'])] = {'report': copy.deepcopy(report), 'text': text}
    async def opener(**kwargs):
        return {'through': kwargs['through'], 'reserve': reserve, 'confirm': confirm}
    manager._host_capability = lambda name: opener if name == 'context.summary_journal' else None
    async def complete(request):
        dumped = request.model_dump(mode='json')
        requests.append({'report': prior_report, 'request': dumped})
        # Preserve exactly the factual markers that this request actually saw,
        # including those in its previous continuation note.
        return response('Facts: ' + ', '.join(fact for fact in FACTS if fact in str(dumped)))
    error = None
    try:
        await manager._prepare(SimpleNamespace(complete=complete), None, [])
    except CompactionError as exc:
        error = exc.code
    assert await manager.get_messages() == rows
    return {'source': digest(rows), 'reports': reports, 'requests': requests,
            'saved': saved, 'reused': reused, 'error': error, 'summary': manager.summary}


@pytest.mark.asyncio
async def test_report_pins_source_partition_piece_previous_instructions_and_options():
    result = await drive(cut_history('facts'), verify_binding=True)
    assert result['error'] is None and len(result['reports']) > 3


@pytest.mark.asyncio
async def test_random_key_orders_equal_report_implies_identical_request_text():
    rng = random.Random(42162)
    seen = {}
    for index in range(24):
        rows = cut_history('facts' if index % 2 else 'edit')
        rows[2]['tool_calls'][0]['arguments']['detail'] = {
            'unicode': 'é e\u0301', 'typed': [index % 3, bool(index % 2), None],
            'nested': {'z': 'Z' * rng.randrange(500, 1800), 'a': 'A' * rng.randrange(500, 1800)}}
        first = await drive(rows)
        second = await drive(reordered(rows, rng))
        assert first['reports'] == second['reports']
        for result in (first, second):
            assert result['error'] is None
            for call in result['requests']:
                key = call['report']['requestSha256']
                exact_request = call['request']
                assert seen.setdefault(key, exact_request) == exact_request
    assert len(seen) > 100  # Many different whole and internally cut pieces.


@pytest.mark.parametrize('variant', ['facts', 'edit'])
def test_two_process_reordered_cut_record_keeps_every_fact(tmp_path, variant):
    output = tmp_path / 'cache.json'
    script = Path(__file__)
    for phase in ('save', 'resume'):
        result = subprocess.run([sys.executable, '-B', str(script), phase, str(output), variant],
            text=True, capture_output=True, timeout=40)
        assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(output.read_text())
    assert payload['firstPid'] != payload['secondPid']
    assert payload['reused'] == list(range(payload['confirmed']))
    assert payload['resumedSummary'] == payload['freshSummary']
    required = FACTS[:2] if variant == 'facts' else FACTS[2:]
    assert all(fact in str(payload['resumedSummary']) for fact in required)
    print('CUT_RECORD', json.dumps(payload))


@pytest.mark.asyncio
async def test_stop_observed_during_response_validation_prevents_confirm():
    manager = await context()
    stopped = False
    manager._is_cancelled = lambda: stopped
    confirm = AsyncMock()
    async def reserve(report):
        return None
    async def opener(**kwargs):
        return {'through': kwargs['through'], 'reserve': reserve, 'confirm': confirm}
    manager._host_capability = lambda name: opener if name == 'context.summary_journal' else None
    class Text:
        type = 'text'
        @property
        def text(self):
            nonlocal stopped
            stopped = True  # After _paid_compaction has already returned.
            return 'Validated text with a late Stop'
    provider = SimpleNamespace(complete=AsyncMock(return_value=SimpleNamespace(
        content=[Text()], usage={}, finish_reason='stop')))
    with pytest.raises(asyncio.CancelledError):
        await manager._prepare(provider, None, [])
    confirm.assert_not_awaited()
    assert manager.summary is None


@pytest.mark.asyncio
@pytest.mark.parametrize('cached', ['', '   \n', 3, ['saved text']])
async def test_invalid_saved_piece_is_refused_before_any_dispatch(cached):
    manager = await context()
    confirm = AsyncMock()
    async def reserve(report):
        return cached
    async def opener(**kwargs):
        return {'through': kwargs['through'], 'reserve': reserve, 'confirm': confirm}
    manager._host_capability = lambda name: opener if name == 'context.summary_journal' else None
    provider = SimpleNamespace(complete=AsyncMock(return_value=response()))
    with pytest.raises(CompactionError) as exc:
        await manager._prepare(provider, None, [])
    assert exc.value.code == 'recovery_candidate_invalid'
    provider.complete.assert_not_awaited()
    confirm.assert_not_awaited()
    assert manager.summary is None


async def process_phase(phase, output, variant):
    import os
    if phase == 'save':
        rows = cut_history(variant)
        full = await drive(rows)
        if variant == 'facts':
            split = next(call['report']['sequence'] for call in full['requests']
                         if 'FACT_BRAVO' in str(call['request']))
        else:
            split = 2  # The second reviewer's cut inside one large edit call.
        first = await drive(rows, stop_after=split)
        assert split > 0 and first['error'] == 'uncounted_rebuild_paused'
        output.write_text(json.dumps({'saved': first['saved'], 'source': first['source'],
                                     'firstPid': os.getpid(), 'confirmed': split}))
    else:
        payload = json.loads(output.read_text())
        rows = reordered(cut_history(variant))
        resumed = await drive(rows, cache=payload['saved'])
        fresh = await drive(rows)
        assert resumed['source'] == payload['source'] and resumed['error'] is None
        assert fresh['error'] is None
        assert resumed['summary'] == fresh['summary']
        # Every reused request hash is absent from actual outgoing requests.
        hashes = {row['report']['requestSha256'] for row in payload['saved'].values()}
        assert not hashes & {row['report']['requestSha256'] for row in resumed['requests']}
        payload.update(secondPid=os.getpid(), reused=resumed['reused'],
                       resumedSummary=resumed['summary'], freshSummary=fresh['summary'])
        output.write_text(json.dumps(payload))


if __name__ == '__main__':
    asyncio.run(process_phase(sys.argv[1], Path(sys.argv[2]), sys.argv[3]))
