"""Compact completed no-change polling in request copies, preserving the archive."""
import copy
import json

from .interrupted import calls, signature


def compact_polling(messages, retain=()):
    """Keep the latest timeout per job and all substantive text and results.

    Only adjacent canonical single-call exchanges qualify. Mixed batches,
    ambiguous IDs, unsettled calls and changed outcomes pass through intact.
    """
    counts = {}
    for row in messages:
        for identity in calls(row):
            counts[identity] = counts.get(identity, 0) + 1
    latest = {}
    removable = []
    for index in range(len(messages) - 1):
        row, receipt = messages[index:index + 2]
        declared = calls(row)
        if len(declared) != 1 or receipt.get("role") != "tool":
            continue
        identity, call = next(iter(declared.items()))
        if call is None or counts[identity] != 1 or receipt.get("tool_call_id") != identity:
            continue
        normalized = signature(call)
        if normalized is None or normalized[0] != "live_job":
            continue
        try:
            args = json.loads(normalized[1])
            body = json.loads(receipt["content"])
        except (ValueError, TypeError, KeyError):
            continue
        if not isinstance(args, dict) or not isinstance(body, dict):
            continue
        output = body.get("output")
        if (args.get("action") != "wait" or body.get("success") is not True
                or not isinstance(output, dict)
                or set(output) - {"job_id", "call_id", "status", "tool", "settled", "effects", "wake_reason"}
                or output.get("status") != "pending"
                or output.get("settled") is not False or output.get("wake_reason") != "timeout"
                or not isinstance(args.get("job_id"), str)
                or output.get("job_id") != args["job_id"]):
            continue
        if any(isinstance(item.get("content"), str) and item["content"] in retain
               for item in (row, receipt)):
            continue
        content = row.get("content")
        if isinstance(content, list) and any(
                not isinstance(block, dict) or block.get("type") not in
                {"text", "thinking", "tool_use", "tool_call"} for block in content):
            continue
        job = args["job_id"]
        if job in latest:
            removable.append(latest[job])
        latest[job] = index
    if not removable:
        return messages
    result = []
    omit = set(removable)
    for index, row in enumerate(messages):
        if index - 1 in omit:
            continue
        if index not in omit:
            result.append(row)
            continue
        # Preserve public prose exactly, including findings interleaved with waits.
        content = row.get("content")
        text = content if isinstance(content, str) else "\n".join(
            block.get("text", "") for block in content or []
            if isinstance(block, dict) and block.get("type") == "text")
        if text:
            retained = copy.deepcopy(row)
            retained.pop("tool_calls", None)
            retained["content"] = text
            result.append(retained)
    return result
