"""
Tests for mount() registration in tool-transcript module.

Verifies that mount() correctly registers the ReadTranscriptTool with the
coordinator, passes config values to the tool, and handles missing config.
"""

import pytest
from unittest.mock import MagicMock, AsyncMock

from amplifier_module_tool_transcript import mount, ReadTranscriptTool


class TestMount:
    """Tests for mount() function registration behavior."""

    def _make_coordinator(self) -> MagicMock:
        """Create a MagicMock coordinator with AsyncMock mount and get_capability returning None."""
        coordinator = MagicMock()
        coordinator.mount = AsyncMock()
        coordinator.get_capability = MagicMock(return_value=None)
        return coordinator

    @pytest.mark.asyncio
    async def test_mount_calls_coordinator(self):
        """mount() calls coordinator.mount with ('tools', ReadTranscriptTool instance, name='read_transcript')."""
        coordinator = self._make_coordinator()

        await mount(coordinator)

        coordinator.mount.assert_called_once()
        call_args = coordinator.mount.call_args
        # First positional arg is "tools"
        assert call_args.args[0] == "tools"
        # Second positional arg is a ReadTranscriptTool instance
        assert isinstance(call_args.args[1], ReadTranscriptTool)
        # Keyword arg name is "read_transcript"
        assert call_args.kwargs["name"] == "read_transcript"

    @pytest.mark.asyncio
    async def test_mount_ignores_legacy_rate_limit_config(self):
        """Legacy config={'rate_limit_per_turn': 1} mounts cleanly and registers no rate-limit hook."""
        coordinator = self._make_coordinator()

        await mount(coordinator, config={"rate_limit_per_turn": 1})

        coordinator.mount.assert_called_once()
        coordinator.hooks.register.assert_not_called()

    @pytest.mark.asyncio
    async def test_mount_registers_no_rate_limit_hook(self):
        """Default mount registers only the tool, with no prompt:submit rate-limit hook."""
        coordinator = self._make_coordinator()

        await mount(coordinator)

        coordinator.mount.assert_called_once()
        coordinator.hooks.register.assert_not_called()

    @pytest.mark.asyncio
    async def test_mount_no_config(self):
        """config=None succeeds and coordinator.mount is called exactly once."""
        coordinator = self._make_coordinator()

        await mount(coordinator, config=None)

        coordinator.mount.assert_called_once()
