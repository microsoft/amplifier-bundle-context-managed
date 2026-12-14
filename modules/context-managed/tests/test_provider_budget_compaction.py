"""Non-measured request preparation compacts when provider.request_budget() is tighter."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from amplifier_core.llm_errors import ContextLengthError

from amplifier_module_context_managed.boundary import BoundaryContextManager


@pytest.mark.asyncio
async def test_non_measured_request_compacts_when_provider_budget_is_tighter_than_defaults():
    """Compaction runs instead of hard-failing when provider.request_budget() is tighter."""
    context = BoundaryContextManager({"compaction_notice_enabled": False})
    history = [
        {"role": "user", "content": "Start investigating the local model setup."},
        {"role": "assistant", "content": "Early investigation findings. " * 200},
        {"role": "user", "content": "Check the next config file."},
        {"role": "assistant", "content": "Second step findings. " * 200},
        {"role": "user", "content": "Check the third config file."},
        {"role": "assistant", "content": "Third step findings. " * 200},
        {"role": "user", "content": "Now inspect the final failure."},
    ]
    await context.set_messages(history)

    def request_budget(request, **kwargs):
        # Simulate a provider whose local byte estimate exceeds its strict input_limit_tokens
        # even though SimpleContextManager's char/4 estimate is well below its derived budget.
        total_chars = sum(len(str(m.content)) for m in request.messages)
        if (request.metadata or {}).get("purpose") == "context-compaction":
            return {
                "estimated_input_tokens": max(1, total_chars // 4),
                "input_limit_tokens": 67_904,
                "max_output_tokens": 8192,
            }
        estimated = 80_055 if total_chars > 12_000 else 15_000
        return {
            "estimated_input_tokens": estimated,
            "input_limit_tokens": 67_904,
            "max_output_tokens": 128_000,
        }

    provider = SimpleNamespace(
        name="openai",
        default_model="Qwen4-35B-A3B",
        get_info=lambda: SimpleNamespace(
            defaults={"context_window": 200_000, "max_output_tokens": 128_000}
        ),
        request_budget=request_budget,
        complete=AsyncMock(
            return_value=SimpleNamespace(
                content=[
                    SimpleNamespace(
                        type="text",
                        text="Summary of earlier local-model investigation findings.",
                    )
                ]
            )
        ),
    )

    view = await context.get_messages_for_request(provider=provider)
    provider.complete.assert_awaited_once()
    assert context.summary is not None
    assert context.last_budget["semantic_policy_budget"] == 67_904
    assert any(
        "Summary of earlier local-model investigation findings." in str(m.get("content", ""))
        for m in view
    )
    assert view[-1]["content"] == "Now inspect the final failure."


@pytest.mark.asyncio
async def test_non_measured_request_raises_without_compacting_when_no_eligible_prefix():
    """Oversized single turn with no eligible historical prefix still fails immediately."""
    context = BoundaryContextManager({"compaction_notice_enabled": False})
    await context.set_messages([{"role": "user", "content": "Huge current turn " * 500}])

    provider = SimpleNamespace(
        name="openai",
        default_model="Qwen4-35B-A3B",
        get_info=lambda: SimpleNamespace(
            defaults={"context_window": 200_000, "max_output_tokens": 128_000}
        ),
        request_budget=lambda request, **kw: {
            "estimated_input_tokens": 80_055,
            "input_limit_tokens": 67_904,
            "max_output_tokens": 128_000,
        },
        complete=AsyncMock(),
    )

    with pytest.raises(ContextLengthError):
        await context.get_messages_for_request(provider=provider)
    provider.complete.assert_not_awaited()
    assert context.summary is None
