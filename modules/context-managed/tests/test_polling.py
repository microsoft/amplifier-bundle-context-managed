import copy
import json

import pytest

from amplifier_module_context_managed.polling import compact_polling


def poll(identity, job="job", text=""):
    return [{"role": "assistant", "content": text, "tool_calls": [{
        "id": identity, "tool": "live_job", "arguments": {"action": "wait", "job_id": job}}]},
        {"role": "tool", "tool_call_id": identity, "name": "live_job",
         "content": json.dumps({"success": True, "error": None, "output": {
             "job_id": job, "status": "pending", "settled": False, "wake_reason": "timeout"}})}]


def test_old_polls_compact_without_modifying_archive_or_public_findings():
    messages = [{"role": "user", "content": "Build the feature"}]
    messages += poll("a", text="Found a defect in the implementation")
    messages += poll("b")
    messages += [{"role": "user", "content": "Keep my correction"}]
    messages += poll("c")
    original = copy.deepcopy(messages)
    view = compact_polling(messages)
    assert messages == original
    assert [m.get("tool_call_id") for m in view if m["role"] == "tool"] == ["c"]
    assert "Found a defect" in str(view)
    assert "Keep my correction" in str(view)
    assert compact_polling(view) == view


def test_keep_last_poll_per_job_and_unfinished_calls():
    messages = poll("a", "one") + poll("b", "two") + poll("c", "one") + poll("d")[:1]
    view = compact_polling(messages)
    assert [m.get("tool_call_id") for m in view if m["role"] == "tool"] == ["b", "c"]
    assert view[-1] == messages[-1]


def test_results_errors_steering_and_ambiguous_batches_survive():
    for patch in ({"status": "returned"}, {"wake_reason": "input_pending"},
                  {"settled": True}, {"job_id": "other"}, {"report": "valuable evidence"}):
        messages = poll("a") + poll("b")
        body = json.loads(messages[1]["content"])
        body["output"].update(patch)
        messages[1]["content"] = json.dumps(body)
        assert compact_polling(messages) == messages
    duplicate = poll("same") + poll("same")
    assert compact_polling(duplicate) == duplicate
    mixed = poll("a") + poll("b")
    mixed[0]["tool_calls"].append({"id": "write", "tool": "bash", "arguments": {}})
    assert compact_polling(mixed) == mixed


def test_boundary_projection_preserves_explicit_retention_and_archive():
    from amplifier_module_context_managed.boundary import BoundaryContextManager
    context = BoundaryContextManager()
    messages = poll("a", text="A finding") + poll("b") + poll("c")
    original = copy.deepcopy(messages)
    view = context._project(messages, retain=(messages[1]["content"],))
    assert view == messages  # Each identical receipt is explicitly retained.
    view = context._project(messages)
    assert [r.get("tool_call_id") for r in view if r["role"] == "tool"] == ["c"]
    assert view[0]["content"] == "A finding"
    assert messages == original


def test_unknown_media_and_conflicting_calls_are_not_removed():
    messages = poll("a") + poll("b")
    messages[0]["content"] = [{"type": "image", "source": {"type": "base64", "data": "retained"}}]
    assert compact_polling(messages) == messages
    messages = poll("a") + poll("b")
    messages[0]["content"] = [{"type": "tool_use", "id": "a", "name": "bash", "input": {}}]
    assert compact_polling(messages) == messages


@pytest.mark.asyncio
async def test_ordinary_request_uses_compact_view_and_keeps_saved_history():
    from amplifier_module_context_managed.boundary import BoundaryContextManager
    context = BoundaryContextManager({"max_tokens": 1000000})
    messages = [{"role": "user", "content": "Finish both delegates"}]
    messages += poll("a") + poll("b")
    messages += [{"role": "user", "content": "My new instruction must reach you"}]
    await context.set_messages(messages)
    view = await context.get_messages_for_request()
    assert [r.get("tool_call_id") for r in view if r["role"] == "tool"] == ["b"]
    assert any(r.get("content") == "My new instruction must reach you" for r in view)
    assert await context.get_messages() == messages
