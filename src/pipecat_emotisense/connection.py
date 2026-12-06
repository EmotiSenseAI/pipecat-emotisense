#
# Copyright (c) 2026, EmotiSense AI, Inc.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""One WebSocket connection to the live service: the ready handshake, JPEGs out, messages in."""

import asyncio
import json
from collections.abc import AsyncIterator

from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed

from pipecat_emotisense.api import LiveSessionGrant, SessionRefused, SessionUnavailable
from pipecat_emotisense.limits import LiveLimits

SUBPROTOCOL = "fer-live.v1"
OPEN_TIMEOUT_S = 15.0

# Refusals at connect that a new session would get again.
_REFUSED_CODES = {"invalid_tracking_mode", "invalid_detection_sensitivity", "account_inactive"}

# Closes for a frame or message the service won't take: retrying would repeat them.
PERMANENT_CLOSE_CODES = {1003, 1008, 1009}


class LiveConnection:
    """An open, ready live session.

    Parameters:
        limits: What the session accepts.
        analysis_id: The session's analysis, to fetch its full result afterwards.
    """

    def __init__(self, websocket: ClientConnection, limits: LiveLimits, analysis_id: str | None):
        """Initialize the connection. Use :meth:`open` instead.

        Args:
            websocket: The connected WebSocket, past its ready message.
            limits: What the session accepts.
            analysis_id: The session's analysis.
        """
        self._websocket = websocket
        self.limits = limits
        self.analysis_id = analysis_id

    @classmethod
    async def open(cls, grant: LiveSessionGrant) -> "LiveConnection":
        """Connect to a reserved session and wait for it to be ready.

        Args:
            grant: The reserved session.

        Returns:
            The ready connection.

        Raises:
            SessionRefused: The service refused the session in a way retrying won't change.
            SessionUnavailable: The service couldn't start the session now.
        """
        try:
            websocket = await connect(
                grant.url,
                subprotocols=[SUBPROTOCOL],
                additional_headers={"Authorization": f"Bearer {grant.token}"},
                open_timeout=OPEN_TIMEOUT_S,
            )
        except Exception as error:  # noqa: BLE001 - network, handshake and HTTP refusals alike
            raise SessionUnavailable(f"couldn't connect to the live service: {error!r}") from error
        try:
            message = json.loads(await asyncio.wait_for(websocket.recv(), OPEN_TIMEOUT_S))
        except (ConnectionClosed, TimeoutError, ValueError) as error:
            await websocket.close()
            raise SessionUnavailable(
                f"the live service didn't start the session: {error!r}"
            ) from error
        if not isinstance(message, dict):
            await websocket.close()
            raise SessionUnavailable(
                f"the live service sent an unexpected first message: {message!r}"
            )
        if message.get("type") != "ready":
            await websocket.close()
            code, detail = message.get("code"), message.get("detail")
            error_type = SessionRefused if code in _REFUSED_CODES else SessionUnavailable
            raise error_type(f"the live service refused the session: {code} {detail or ''}".strip())
        try:
            limits = LiveLimits.from_ready(message.get("limits"))
        except ValueError as error:
            await websocket.close()
            raise SessionUnavailable(f"the live service's ready message: {error}") from error
        return cls(websocket, limits, message.get("analysis_id"))

    @property
    def close_code(self) -> int | None:
        """How the service closed the connection, once closed."""
        return self._websocket.close_code

    @property
    def close_reason(self) -> str | None:
        """Why the service closed the connection, once closed."""
        return self._websocket.close_reason

    async def send(self, jpeg: bytes) -> None:
        """Send one frame.

        Args:
            jpeg: The frame, within the session's limits.

        Raises:
            ConnectionClosed: The connection is closed.
        """
        await self._websocket.send(jpeg)

    async def messages(self) -> AsyncIterator[dict | None]:
        """The service's messages, until the connection closes.

        Yields:
            Each message, or None for one that isn't a JSON object, so that one bad message
            doesn't end the session.
        """
        async for raw in self._websocket:
            try:
                message = json.loads(raw)
            except ValueError:
                message = None
            yield message if isinstance(message, dict) else None

    async def close(self) -> None:
        """End the session: ask the service to stop, then close. Safe to call more than once."""
        try:
            await self._websocket.send(json.dumps({"type": "stop"}))
        except ConnectionClosed:
            pass
        await self._websocket.close()
