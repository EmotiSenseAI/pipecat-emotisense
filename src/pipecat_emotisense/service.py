#
# Copyright (c) 2026, EmotiSense AI, Inc.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The service that reads the user's face with the EmotiSense live API."""

import asyncio
import os

from loguru import logger
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InputImageRawFrame,
    StartFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.ai_service import AIService
from pipecat.services.settings import ServiceSettings
from websockets.exceptions import ConnectionClosed

from pipecat_emotisense.api import (
    DEFAULT_BASE_URL,
    SessionRefused,
    SessionUnavailable,
    reserve_session,
)
from pipecat_emotisense.connection import PERMANENT_CLOSE_CODES, LiveConnection
from pipecat_emotisense.encoding import encode_jpeg
from pipecat_emotisense.frames import EmotiSenseResultFrame, EmotiSenseStatusFrame

FIRST_RETRY_S = 1.0
MAX_RETRY_S = 30.0
# After this many failed connects in a row it reports an error, and keeps retrying.
FAILURES_TO_REPORT = 3


class EmotiSenseLiveService(AIService):
    """Reads the user's facial expressions from their camera with the EmotiSense live API.

    Goes before the user aggregator. It sends the user's video frames
    (``InputImageRawFrame``) to the live service, and pushes each result
    downstream as an :class:`EmotiSenseResultFrame`, and an
    :class:`EmotiSenseStatusFrame` when it stops working, or works again. To tell the LLM what the
    user's face showed, attach an
    :class:`~pipecat_emotisense.EmotiSenseFaceExtension` to the LLM service: it
    reads these frames.

    Frames are sent within the limits the service states when the session
    starts, whatever the transport passes on: at most one frame per send
    interval (the newest; the others are skipped), scaled down to the largest
    size allowed, and compressed until they fit the byte cap.

    The session opens on the first video frame, so a call without video costs
    nothing. When it ends (the camera stopped long enough for the service to
    close it idle, say), a new one opens on the next frame.

    Example::

        llm = OpenAILLMService(..., settings=OpenAILLMService.Settings(
            ..., extensions=[EmotiSenseFaceExtension()]))
        pipeline = Pipeline([transport.input(), stt, EmotiSenseLiveService(),
                             user_aggregator, llm, ...])
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        tracking_mode: str = "single_face",
        detection_sensitivity: str = "medium",
        **kwargs,
    ):
        """Initialize the service.

        Args:
            api_key: Your EmotiSense API key. Defaults to the ``EMOTISENSE_API_KEY``
                environment variable.
            base_url: The EmotiSense API's base URL.
            tracking_mode: The sessions' tracking mode. ``single_face`` is the only one.
            detection_sensitivity: How readily a facial movement is reported:
                ``very_low``, ``low``, ``medium``, ``high`` or ``very_high``.
            **kwargs: Additional arguments passed to the parent.
        """
        super().__init__(settings=ServiceSettings(model=None), **kwargs)
        self._api_key = api_key or os.getenv("EMOTISENSE_API_KEY")
        self._base_url = base_url
        self._tracking_mode = tracking_mode
        self._detection_sensitivity = detection_sensitivity
        self._latest: InputImageRawFrame | None = None  # the newest frame not yet sent
        self._frame_arrived = asyncio.Event()
        self._send_task: asyncio.Task | None = None
        self._receive_task: asyncio.Task | None = None
        self._connection: LiveConnection | None = None
        self._warned_unreadable = False
        self._working = True  # as last reported downstream

    async def start(self, frame: StartFrame):
        """Start sending video once it arrives.

        Args:
            frame: The start frame.
        """
        await super().start(frame)
        if not self._api_key:
            await self.push_error(
                f"{self}: no EmotiSense API key: pass api_key or set EMOTISENSE_API_KEY",
                force_treat_as_permanent=True,
            )
            return
        self._send_task = self.create_task(self._send_loop(), name="emotisense_send")

    async def stop(self, frame: EndFrame):
        """End the session.

        Args:
            frame: The end frame.
        """
        await super().stop(frame)
        await self._teardown()

    async def cancel(self, frame: CancelFrame):
        """End the session.

        Args:
            frame: The cancel frame.
        """
        await super().cancel(frame)
        await self._teardown()

    async def cleanup(self):
        """End the session, if still open."""
        await super().cleanup()
        await self._teardown()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Queue video for the live service.

        Args:
            frame: The frame to process.
            direction: The direction of frame processing.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, InputImageRawFrame) and self._send_task:
            self._latest = frame
            self._frame_arrived.set()
        await self.push_frame(frame, direction)
        if isinstance(frame, StartFrame) and not self._api_key:
            # After the start frame, which has to reach the processors after this one first.
            await self._report(False, "no EmotiSense API key", permanent=True)

    async def _send_loop(self) -> None:
        """Send the newest frame each send interval, opening a session when there is none."""
        failures, retry = 0, FIRST_RETRY_S
        while True:
            await self._frame_arrived.wait()
            self._frame_arrived.clear()
            frame, self._latest = self._latest, None
            connection = self._connection
            if connection is None:
                try:
                    await self._connect()
                except SessionRefused as error:
                    await self.push_error(f"{self}: {error}", error, force_treat_as_permanent=True)
                    await self._report(False, str(error), permanent=True)
                    return
                except SessionUnavailable as error:
                    await self._report(False, str(error))
                    failures += 1
                    if failures == FAILURES_TO_REPORT:
                        await self.push_error(f"{self}: {error}; still retrying", error)
                    wait = error.retry_after or retry
                    retry = min(retry * 2, MAX_RETRY_S)
                    logger.warning(f"{self}: {error}; retrying in {wait:.1f}s")
                    await asyncio.sleep(wait)
                    continue
                failures, retry = 0, FIRST_RETRY_S
                await self._report(True)
                continue  # the frame in hand is as old as the connect; send the next one
            jpeg = await self._encode(frame, connection)
            if jpeg is None:
                continue
            try:
                await connection.send(jpeg)
            except ConnectionClosed:
                continue  # the receive loop reports the close
            await asyncio.sleep(connection.limits.send_interval)

    async def _connect(self) -> None:
        grant = await reserve_session(
            self._base_url, self._api_key, self._tracking_mode, self._detection_sensitivity
        )
        connection = await LiveConnection.open(grant)
        logger.info(f"{self}: live session started, analysis {connection.analysis_id}")
        self._connection = connection
        self._receive_task = self.create_task(
            self._receive_loop(connection), name="emotisense_receive"
        )

    async def _encode(self, frame: InputImageRawFrame, connection: LiveConnection) -> bytes | None:
        try:
            jpeg = await asyncio.to_thread(
                encode_jpeg, frame.image, frame.size, frame.format, connection.limits
            )
        except ValueError as error:
            if not self._warned_unreadable:
                self._warned_unreadable = True
                logger.warning(
                    f"{self}: skipping video frames it can't read ({frame.format}): {error}"
                )
            return None
        if jpeg is None:
            logger.warning(f"{self}: skipping a frame too large to send even compressed")
        return jpeg

    async def _receive_loop(self, connection: LiveConnection) -> None:
        """Push the session's results until it closes."""
        try:
            async for message in connection.messages():
                await self._handle(message, connection)
        except ConnectionClosed:
            pass
        if self._connection is connection:
            self._connection = None
        code = connection.close_code
        if code in PERMANENT_CLOSE_CODES:
            detail = f"the live service closed the session ({code} {connection.close_reason})"
            await self.push_error(f"{self}: {detail}", force_treat_as_permanent=True)
            await self._report(False, detail, permanent=True)
            if self._send_task:
                await self.cancel_task(self._send_task)
                self._send_task = None
        else:
            logger.info(f"{self}: live session ended ({code})")

    async def _handle(self, message: dict, connection: LiveConnection) -> None:
        kind = message.get("type")
        if kind == "frame":
            await self.push_frame(
                EmotiSenseResultFrame(
                    analysis_id=connection.analysis_id,
                    seq=message["seq"],
                    timestamp=message["timestamp"],
                    faces=message["faces"],
                )
            )
        elif kind == "throttled":
            logger.warning(f"{self}: the live service dropped a frame for exceeding its rate")
        elif kind == "error":
            logger.warning(
                f"{self}: live service error {message.get('code')}: {message.get('detail')}"
            )

    async def _report(
        self, working: bool, detail: str | None = None, permanent: bool = False
    ) -> None:
        """Tell the processors downstream whether it is working, when that changes."""
        if working == self._working and not permanent:
            return
        self._working = working
        await self.push_frame(
            EmotiSenseStatusFrame(working=working, detail=detail, permanent=permanent)
        )

    async def _teardown(self) -> None:
        if self._send_task:
            await self.cancel_task(self._send_task)
            self._send_task = None
        connection, self._connection = self._connection, None
        if connection:
            await connection.close()
        if self._receive_task:
            await self.cancel_task(self._receive_task)
            self._receive_task = None
