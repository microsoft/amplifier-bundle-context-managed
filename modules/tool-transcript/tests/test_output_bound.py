"""Synthetic regressions for the active-history whole-response budget."""

import copy
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from amplifier_module_tool_transcript import ReadTranscriptTool


def host_tool(messages):
    capabilities = {
        "context.history_authority": "host",
        "context.history": AsyncMock(return_value=messages),
    }
    return ReadTranscriptTool(SimpleNamespace(get_capability=capabilities.get))


def assert_bounded(output):
    # Budget is the ASCII JSON encoding of the output string, including quotes.
    # The enclosing ToolResult / host receipt has separate, host-owned overhead.
    chars = len(output)
    utf8_bytes = len(output.encode("utf-8"))
    json_bytes = len(json.dumps(output, ensure_ascii=True).encode("ascii"))
    assert chars <= 100_000
    assert utf8_bytes <= 100_000
    assert json_bytes <= 100_000


def large_messages(kind):
    messages = [
        {"role": "user", "content": "needle: inspect the result"},
        {"role": "assistant", "content": "Reading.", "tool_calls": [
            {"id": "call_original", "name": "read_transcript", "input": {}}
        ]},
    ]
    if kind == "many_messages":
        messages.extend(
            {"role": "tool", "tool_call_id": f"call_{i}", "content": "x" * 101}
            for i in range(1500)
        )
    else:
        content = {
            "giant": "x" * 2_000_000,
            "unicode": "\U0001f642\u00e9\u6f22" * 30_000,
            "escaped": '"\\\n\x00' * 30_000,
            "nested": json.dumps({"output": "--- Turn 1 ---\n" + "x" * 2_000_000}),
        }[kind]
        messages.append({
            "role": "tool", "tool_call_id": "call_original", "content": content,
        })
    messages.append({"role": "assistant", "content": "OMITTED_TAIL"})
    return messages


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["giant", "unicode", "escaped", "nested", "many_messages"])
@pytest.mark.parametrize("selector", [{"search": "needle"}, {"start_turn": 1, "end_turn": 1}, {}])
async def test_first_matching_turn_is_bounded_and_history_unchanged(kind, selector):
    messages = large_messages(kind)
    original = copy.deepcopy(messages)
    result = await host_tool(messages).execute(selector)

    assert result.success
    assert_bounded(result.output)
    assert result.output.startswith("--- Turn 1 ---\n[user] needle")
    assert "[assistant] Reading." in result.output
    assert "[tool result: call_" in result.output
    assert "OMITTED_TAIL" not in result.output
    assert "incomplete" in result.output.lower()
    assert "canonical history is unchanged" in result.output.lower()
    assert "message_offset=" in result.output
    assert "include_tool_results=false" in result.output
    assert "Showing turns" not in result.output
    assert messages == original


@pytest.mark.asyncio
async def test_oversized_turn_tail_is_recoverable_via_message_offset_and_skip_tool_results():
    messages = large_messages("giant")
    tool = host_tool(messages)

    skipped_tools = await tool.execute({"start_turn": 1, "end_turn": 1, "include_tool_results": False})
    assert skipped_tools.success
    assert "OMITTED_TAIL" in skipped_tools.output
    assert "[tool_call: read_transcript({})]" in skipped_tools.output
    assert "[tool result:" not in skipped_tools.output

    resumed = await tool.execute({"start_turn": 1, "end_turn": 1, "message_offset": 4})
    assert resumed.success
    assert "OMITTED_TAIL" in resumed.output
    assert "(from message 4 of 4)" in resumed.output


@pytest.mark.asyncio
async def test_continuation_hint_re_reads_partially_truncated_message_without_skip():
    import re
    messages = [
        {"role": "user", "content": "A" * 80_000},
        {"role": "assistant", "content": "START_MSG2_" + ("B" * 30_000) + "_END_MSG2"},
        {"role": "assistant", "content": "FINAL_MSG3"},
    ]
    tool = host_tool(messages)
    first = await tool.execute({"start_turn": 1, "end_turn": 1})
    assert first.success
    assert_bounded(first.output)
    assert "_END_MSG2" not in first.output
    assert "Search selects turns" not in first.output
    match = re.search(r"message_offset=(\d+)", first.output)
    assert match is not None
    hinted_offset = int(match.group(1))
    assert hinted_offset == 2

    follow = await tool.execute({"start_turn": 1, "end_turn": 1, "message_offset": hinted_offset})
    assert follow.success
    assert "START_MSG2_" in follow.output
    assert "_END_MSG2" in follow.output
    assert "FINAL_MSG3" in follow.output


@pytest.mark.asyncio
async def test_single_oversized_first_message_discloses_unpageable_and_hints_next():
    messages = [
        {"role": "user", "content": "X" * 150_000},
        {"role": "assistant", "content": "RECOVERABLE_MSG2"},
    ]
    tool = host_tool(messages)
    first = await tool.execute({"start_turn": 1, "end_turn": 1})
    assert first.success
    assert_bounded(first.output)
    assert "alone exceeds" in first.output
    assert "message_offset=2" in first.output

    follow = await tool.execute({"start_turn": 1, "end_turn": 1, "message_offset": 2})
    assert follow.success
    assert "RECOVERABLE_MSG2" in follow.output


@pytest.mark.asyncio
async def test_notice_reclaim_past_trailing_boundary_advances_without_repeating():
    import re
    # Message 1 takes ~99,800 bytes (fits on its own), message 2 starts right before 100K,
    # message 3 overflows; reclaiming space for the notice trims back into message 1.
    # Because the current call is already single-turn at message_offset=1, the notice must
    # disclose the trimmed tail and advance to message_offset=2 (never repeat the same call).
    messages = [
        {"role": "user", "content": "U" * 99_800 + "_MSG1_SUFFIX"},
        {"role": "assistant", "content": "MSG2_UNIQUE_BODY"},
        {"role": "assistant", "content": "Z" * 5_000},
    ]
    tool = host_tool(messages)
    seen_calls = set()
    req = {"start_turn": 1, "end_turn": 1}
    outputs = []
    for _ in range(5):
        key = (req.get("start_turn"), req.get("end_turn"), req.get("message_offset", 1))
        assert key not in seen_calls, f"repeated non-progressing call: {key}"
        seen_calls.add(key)
        res = await tool.execute(req)
        assert res.success
        assert_bounded(res.output)
        outputs.append(res.output)
        match = re.search(r"start_turn=(\d+), end_turn=(\d+), message_offset=(\d+)", res.output)
        if not match:
            break
        req = {
            "start_turn": int(match.group(1)),
            "end_turn": int(match.group(2)),
            "message_offset": int(match.group(3)),
        }
    assert "alone exceeds" not in outputs[0]
    assert "trimmed to fit the truncation notice" in outputs[0]
    assert "message_offset=2" in outputs[0]
    assert any("MSG2_UNIQUE_BODY" in out for out in outputs)


@pytest.mark.asyncio
async def test_two_turn_notice_reclaim_does_not_misclassify_recoverable_first_turn():
    messages = [
        {"role": "user", "content": ("A" * 99_800) + "_TURN1_TAIL"},
        {"role": "user", "content": "B" * 5_000},
    ]
    tool = host_tool(messages)
    both = await tool.execute({"start_turn": 1, "end_turn": 2})
    assert both.success
    assert_bounded(both.output)
    assert "_TURN1_TAIL" not in both.output
    assert "alone exceeds" not in both.output
    assert "start_turn=1, end_turn=1, message_offset=1" in both.output

    isolated = await tool.execute({"start_turn": 1, "end_turn": 1, "message_offset": 1})
    assert isolated.success
    assert "_TURN1_TAIL" in isolated.output


@pytest.mark.asyncio
async def test_message_offset_applies_only_to_first_turn_and_include_tool_results_hides_tool_excerpts():
    messages = [
        {"role": "user", "content": "t1 msg1"},
        {"role": "assistant", "content": "t1 msg2"},
        {"role": "user", "content": "t2 msg1"},
        {"role": "assistant", "content": "t2 msg2"},
    ]
    tool = host_tool(messages)
    res = await tool.execute({"start_turn": 1, "end_turn": 2, "message_offset": 2})
    assert res.success
    assert "t1 msg1" not in res.output and "t1 msg2" in res.output
    assert "t2 msg1" in res.output and "t2 msg2" in res.output

    tool_only_hit = [
        {"role": "user", "content": "question"},
        {"role": "tool", "tool_call_id": "tc1", "content": ("a" * 3000) + " SECRET_TOOL_TOKEN"},
    ]
    res2 = await host_tool(tool_only_hit).execute({"search": "SECRET_TOOL_TOKEN", "include_tool_results": False})
    assert res2.success
    assert res2.output == "No matches found."


@pytest.mark.asyncio
async def test_search_matches_multiblock_content_and_excludes_private_reasoning():
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "Check provider setup"}]},
        {"role": "assistant", "content": [
            {"type": "thinking", "text": "SECRET_THOUGHT_TOKEN"},
            {"type": "text", "text": "Recommendation: Option A uses provider-chat-completions."},
        ]},
        {"role": "user", "content": "Follow-up"},
        {"role": "assistant", "content": "Confirmed Option A."},
    ]
    tool = host_tool(messages)

    found = await tool.execute({"search": "Option A"})
    assert found.success
    assert "Turn 1" in found.output and "Turn 2" in found.output
    assert "provider-chat-completions" in found.output

    tail_match = await tool.execute({"search": "Option A", "tail": 1})
    assert tail_match.success
    assert "Turn 1" not in tail_match.output and "Turn 2" in tail_match.output

    hidden = await tool.execute({"search": "SECRET_THOUGHT_TOKEN"})
    assert hidden.success and hidden.output == "No matches found."


@pytest.mark.asyncio
async def test_tail_selects_last_n_turns_and_truncation_lists_remaining_matching_turns():
    messages = [
        {"role": "user", "content": "needle turn 1"},
        {"role": "assistant", "content": "ans 1"},
        *large_messages("giant"),
        {"role": "user", "content": "needle turn 3"},
        {"role": "assistant", "content": "ans 3"},
    ]
    tool = host_tool(messages)

    last_one = await tool.execute({"tail": 1})
    assert last_one.success
    assert last_one.output == "--- Turn 3 ---\n[user] needle turn 3\n[assistant] ans 3"

    truncated_search = await tool.execute({"search": "needle"})
    assert truncated_search.success
    assert_bounded(truncated_search.output)
    assert "3 total turns" in truncated_search.output
    assert "matching turns: 1, 2, 3" in truncated_search.output
    assert "start_turn=3" in truncated_search.output


@pytest.mark.asyncio
async def test_file_history_bound_preserves_original_bytes(tmp_path):
    transcript = tmp_path / "transcript.jsonl"
    original = "\n".join(json.dumps(m) for m in large_messages("giant")).encode()
    transcript.write_bytes(original)
    capabilities = {"context-managed.transcript_path": str(transcript)}
    result = await ReadTranscriptTool(
        SimpleNamespace(get_capability=capabilities.get)
    ).execute({"search": "needle"})
    assert result.success
    assert_bounded(result.output)
    assert "incomplete" in result.output.lower()
    assert transcript.read_bytes() == original


@pytest.mark.asyncio
async def test_later_matching_turn_keeps_number_and_range_semantics():
    messages = [
        {"role": "user", "content": "nonmatching"},
        {"role": "assistant", "content": "excluded answer"},
        *large_messages("giant"),
        {"role": "user", "content": "needle later"},
        {"role": "assistant", "content": "third answer"},
    ]
    tool = host_tool(messages)
    result = await tool.execute({"search": "needle"})
    assert_bounded(result.output)
    assert result.output.startswith("--- Turn 2 ---")
    assert "excluded answer" not in result.output
    assert "--- Turn 3 ---" not in result.output
    later = await tool.execute({"start_turn": 3, "search": "needle"})
    assert later.output == "--- Turn 3 ---\n[user] needle later\n[assistant] third answer"
    no_match = await tool.execute({"end_turn": 1, "search": "needle"})
    assert no_match.output == "No matches found."


@pytest.mark.asyncio
@pytest.mark.parametrize("delta", [-1, 0, 1])
async def test_exact_encoded_boundary_includes_headers_and_notice(delta):
    messages = [
        {"role": "user", "content": "q"},
        {"role": "tool", "tool_call_id": "id", "content": "x"},
    ]
    prefix = "--- Turn 1 ---\n[user] q\n[tool result: id]\n"
    overhead = len(json.dumps(prefix))
    messages[-1]["content"] = "x" * (100_000 - overhead + delta)
    result = await host_tool(messages).execute({})
    assert_bounded(result.output)
    if delta <= 0:
        assert result.output == prefix + messages[-1]["content"]
    else:
        assert "incomplete" in result.output.lower()


@pytest.mark.asyncio
async def test_search_tail_match_is_returned_before_bounded_turn_rendering():
    messages = large_messages("giant")
    messages[-2]["content"] += " only_at_end"
    result = await host_tool(messages).execute({"search": "only_at_end"})
    assert_bounded(result.output)
    assert result.output.startswith("--- Turn 1 ---")
    assert "Search match in message" in result.output
    assert "only_at_end" in result.output
    assert "matching text may be omitted" in result.output


@pytest.mark.asyncio
async def test_regex_and_cross_message_matching_are_unchanged():
    messages = [
        {"role": "user", "content": "first [literal"},
        {"role": "assistant", "content": "second"},
    ]
    tool = host_tool(messages)
    expected = "--- Turn 1 ---\n[user] first [literal\n[assistant] second"
    for search in ("FIRST", "[literal", r"literal second$"):
        result = await tool.execute({"search": search})
        assert result.output == expected


@pytest.mark.asyncio
async def test_formatting_stops_before_omitted_messages():
    class Unformattable:
        def __str__(self):
            raise AssertionError("formatted an omitted message")

    messages = large_messages("giant")
    messages.append({"role": "tool", "content": [Unformattable()]})
    result = await host_tool(messages).execute({})
    assert_bounded(result.output)
    assert "incomplete" in result.output.lower()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["tool_blocks", "assistant_calls", "text_blocks"])
async def test_aggregate_content_blocks_are_bounded(kind):
    if kind == "tool_blocks":
        message = {"role": "tool", "tool_call_id": "blocks", "content": [
            {"type": "text", "text": "\u6f22" * 101} for _ in range(1500)
        ]}
    elif kind == "assistant_calls":
        message = {"role": "assistant", "content": [
            {"type": "tool_use", "id": f"call_{i}", "name": "grep",
             "input": {"pattern": "x" * 100}} for i in range(1500)
        ]}
    else:
        message = {"role": "assistant", "content": [
            {"type": "text", "text": "x" * 101} for _ in range(1500)
        ]}
    result = await host_tool([{"role": "user", "content": "q"}, message]).execute({})
    assert_bounded(result.output)
    assert "truncated" in result.output


@pytest.mark.asyncio
async def test_private_reasoning_blocks_not_exposed():
    result = await host_tool([
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": [
            {"type": "thinking", "text": "PRIVATE_THINKING"},
            {"type": "reasoning", "text": "PRIVATE_REASONING"},
            {"type": "redacted_thinking", "text": "PRIVATE_REDACTED"},
            {"type": "text", "text": "Visible answer"},
        ]},
    ]).execute({})
    assert "PRIVATE" not in result.output
    assert "[assistant] Visible answer" in result.output


@pytest.mark.asyncio
async def test_null_assistant_content_preserves_call_and_result():
    result = await host_tool([
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_null", "name": "grep", "input": {"pattern": "q"}},
        ]},
        {"role": "tool", "tool_call_id": "call_null", "content": "answer"},
    ]).execute({})
    assert result.output == (
        '--- Turn 1 ---\n[user] q\n[tool_call: grep({"pattern":"q"})]'
        '\n[tool result: call_null]\nanswer'
    )