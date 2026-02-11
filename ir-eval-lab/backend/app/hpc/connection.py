"""HPC connection monitor — periodically checks worker health."""

from __future__ import annotations

import asyncio
import logging

from backend.app.hpc.client import HPCClient

logger = logging.getLogger(__name__)


class HPCConnectionMonitor:
    """Monitors HPC worker connectivity with periodic health checks."""

    def __init__(
        self,
        client: HPCClient,
        check_interval: float = 30.0,
    ) -> None:
        self._client = client
        self._check_interval = check_interval
        self._connected: bool = False
        self._last_status: dict = {}
        self._task: asyncio.Task | None = None

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def last_status(self) -> dict:
        return self._last_status

    async def check_once(self) -> bool:
        """Perform a single health check."""
        try:
            status = await self._client.health_check()
            self._last_status = status
            self._connected = status.get("status") != "unhealthy"
            return self._connected
        except Exception as e:
            logger.warning("HPC connection check failed: %s", e)
            self._connected = False
            self._last_status = {"status": "unhealthy", "error": str(e)}
            return False

    async def _monitor_loop(self) -> None:
        """Background loop for periodic health checks."""
        while True:
            await self.check_once()
            await asyncio.sleep(self._check_interval)

    def start(self) -> None:
        """Start the background monitor task."""
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._monitor_loop())
            logger.info("HPC connection monitor started (interval=%.1fs)", self._check_interval)

    def stop(self) -> None:
        """Stop the background monitor task."""
        if self._task is not None and not self._task.done():
            self._task.cancel()
            self._task = None
            logger.info("HPC connection monitor stopped")
