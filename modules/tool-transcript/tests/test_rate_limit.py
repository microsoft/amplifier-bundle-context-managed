"""
Tests verifying that ReadTranscriptTool.execute() is not rate-limited per turn,
while still accepting legacy rate_limit_per_turn configuration and reset_rate_limit()
for backwards compatibility.
"""

import pytest

from amplifier_module_tool_transcript import ReadTranscriptTool


class TestUnlimitedTranscriptReads:
    """Tests that consecutive transcript reads are never blocked by a per-turn rate limit."""

    @pytest.mark.asyncio
    async def test_many_consecutive_calls_succeed(self, mock_coordinator):
        """Dozens of consecutive execute() calls in one turn all succeed."""
        tool = ReadTranscriptTool(mock_coordinator)

        for _ in range(25):
            result = await tool.execute({})
            assert result.success is True

    @pytest.mark.asyncio
    async def test_legacy_rate_limit_arg_is_ignored(self, mock_coordinator):
        """Explicit legacy rate_limit_per_turn=1 is accepted and does not block reads."""
        tool = ReadTranscriptTool(mock_coordinator, rate_limit_per_turn=1)

        for _ in range(10):
            result = await tool.execute({})
            assert result.success is True

    @pytest.mark.asyncio
    async def test_reset_rate_limit_remains_noop(self, mock_coordinator):
        """Legacy reset_rate_limit() remains callable as a harmless no-op."""
        tool = ReadTranscriptTool(mock_coordinator)
        tool.reset_rate_limit()
        result = await tool.execute({})
        assert result.success is True
