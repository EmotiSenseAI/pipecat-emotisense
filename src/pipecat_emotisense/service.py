#
# Copyright (c) 2026, EmotiSense AI, Inc.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The service that reads the user's face with the EmotiSense live API."""

import asyncio
import os
import time
from typing import Any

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
from pipecat_emotisense.settings import EmotiSenseLiveSettings, EmotiSenseUpdateSettingsFrame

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

    Settings = EmotiSenseLiveSettings
    _settings: EmotiSenseLiveSettings

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        tracking_mode: str = "single_face",
        settings: EmotiSenseLiveSettings | None = None,
        **kwargs,
    ):
        """Initialize the service.

        Args:
            api_key: Your EmotiSense API key. Defaults to the ``EMOTISENSE_API_KEY``
                environment variable.
            base_url: The EmotiSense API's base URL.
            tracking_mode: The sessions' tracking mode. ``single_face`` is the only one.
            settings: Settings to change from their defaults, such as
                ``EmotiSenseLiveService.Settings(detection_sensitivity="high")``. Change them
                while it runs with an :class:`~pipecat_emotisense.EmotiSenseUpdateSettingsFrame`.
            **kwargs: Additional arguments passed to the parent.

        Raises:
            ValueError: A setting has a value the live service doesn't know.
        """
        default_settings = self.Settings(model=None, detection_sensitivity="medium")
        if settings is not None:
            settings.check()
            default_settings.apply_update(settings)
        super().__init__(settings=default_settings, **kwargs)
        self._api_key = api_key or os.getenv("EMOTISENSE_API_KEY")
        self._base_url = base_url
        self._tracking_mode = tracking_mode
        self._latest: InputImageRawFrame | None = None  # the newest frame not yet sent
        self._frame_arrived = asyncio.Event()
        self._send_task: asyncio.Task | None = None
        self._receive_task: asyncio.Task | None = None
        self._connection: LiveConnection | None = None
        self._warned_unreadable = False
        self._warned_malformed = False
        self._working = True  # as last reported downstream
        # Failed sessions since results last came, the backoff for the next, and when it may open.
        self._failures = 0
        self._retry = FIRST_RETRY_S
        self._retry_at = 0.0
        # The session whose first frame is yet to be sent, then whose first result is awaited:
        # the span between the two is the TTFB it reports.
        self._ttfb_unsent: LiveConnection | None = None
        self._ttfb_open: LiveConnection | None = None

    def can_generate_metrics(self) -> bool:
        """Check whether this service can generate metrics.

        Each session reports its setup (reserving it and waiting for it to be ready) as
        processing time, and the time from its first frame sent to its first result as TTFB.

        Returns:
            True, as this service supports metrics.
        """
        return True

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
        """Queue video for the live service, and apply settings updates meant for it.

        Args:
            frame: The frame to process.
            direction: The direction of frame processing.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, EmotiSenseUpdateSettingsFrame) and frame.service in (None, self):
            if frame.delta is not None:
                await self._update_settings(frame.delta)
            elif frame.settings:
                await self._update_settings(self.Settings.from_mapping(frame.settings))
            return
        if isinstance(frame, InputImageRawFrame) and self._send_task:
            self._latest = frame
            self._frame_arrived.set()
        await self.push_frame(frame, direction)
        if isinstance(frame, StartFrame) and not self._api_key:
            # After the start frame, which has to reach the processors after this one first.
            await self._report(False, "no EmotiSense API key", permanent=True)

    async def _update_settings(self, delta: EmotiSenseLiveSettings) -> dict[str, Any]:
        """Apply a settings update, from the next session.

        Args:
            delta: The fields to change.

        Returns:
            Each changed field's value before the update.
        """
        try:
            delta.check()
        except ValueError as error:
            await self.push_error(f"{self}: {error}; keeping the current settings", error)
            return {}
        changed = await super()._update_settings(delta)
        if "detection_sensitivity" in changed:
            await self._end_session("detection_sensitivity changed")
        self._warn_unhandled_updated_settings(changed.keys() - {"detection_sensitivity"})
        return changed

    async def _end_session(self, why: str) -> None:
        """End the open session, if any; the next video frame opens a new one."""
        connection, self._connection = self._connection, None
        if connection is not None:
            logger.info(f"{self}: ending the live session: {why}")
            await connection.close()

    async def _send_loop(self) -> None:
        """Send the newest frame each send interval, opening a session when there is none."""
        while True:
            await self._frame_arrived.wait()
            self._frame_arrived.clear()
            frame, self._latest = self._latest, None
            connection = self._connection
            try:
                if connection is None:
                    if not await self._open_session():
                        return  # refused for good
                    continue  # the frame in hand is as old as the connect; send the next one
                await self._send(frame, connection)
            except Exception as error:
                # A bug or a reply this version doesn't understand: rather than stop reading the
                # face without a word, end the session, say so, and try a new one after a while.
                await self._end_after_error(connection, "sending video", error)

    async def _open_session(self) -> bool:
        """Open a session, after the backoff of any failure before. False once refused for good."""
        delay = self._retry_at - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)
        await self.start_processing_metrics()
        try:
            await self._connect()
        except SessionRefused as error:
            await self.push_error(f"{self}: {error}", error, force_treat_as_permanent=True)
            await self._report(False, str(error), permanent=True)
            return False
        except SessionUnavailable as error:
            await self._failed(str(error), error, error.retry_after)
            return True
        await self.stop_processing_metrics()
        await self._report(True)
        return True

    async def _send(self, frame: InputImageRawFrame, connection: LiveConnection) -> None:
        jpeg = await self._encode(frame, connection)
        if jpeg is None:
            return
        sent_at = time.time()
        try:
            await connection.send(jpeg)
        except ConnectionClosed:
            return  # the receive loop reports the close
        if self._ttfb_unsent is connection:
            self._ttfb_unsent, self._ttfb_open = None, connection
            await self.start_ttfb_metrics(start_time=sent_at)
        await asyncio.sleep(connection.limits.send_interval)

    async def _failed(
        self, detail: str, error: Exception, retry_after: float | None = None
    ) -> None:
        """Count a failed session, tell downstream, and set when the next may open."""
        await self._report(False, detail)
        self._failures += 1
        if self._failures == FAILURES_TO_REPORT:
            await self.push_error(f"{self}: {detail}; still retrying", error)
        wait = retry_after or self._retry
        self._retry = min(self._retry * 2, MAX_RETRY_S)
        self._retry_at = time.monotonic() + wait
        logger.warning(f"{self}: {detail}; retrying in {wait:.1f}s")

    async def _end_after_error(
        self, connection: LiveConnection | None, doing: str, error: Exception
    ) -> None:
        """End the session after an unexpected error, report it, and back off before the next."""
        detail = f"unexpected error {doing}: {error!r}"
        logger.opt(exception=error).error(f"{self}: {detail}")
        await self.push_error(f"{self}: {detail}", error)
        if connection is not None:
            if self._connection is connection:
                self._connection = None
            try:
                await connection.close()
            except Exception as close_error:
                logger.debug(f"{self}: closing the session after the error: {close_error!r}")
        await self._failed(detail, error)

    async def _connect(self) -> None:
        grant = await reserve_session(
            self._base_url,
            self._api_key,
            self._tracking_mode,
            self._settings.detection_sensitivity,
        )
        connection = await LiveConnection.open(grant)
        logger.info(f"{self}: live session started, analysis {connection.analysis_id}")
        self._connection = connection
        self._ttfb_unsent = connection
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
        except Exception as error:
            await self._end_after_error(connection, "reading results", error)
            return
        finally:
            # A session that ended before its first result has no TTFB to report.
            if self._ttfb_unsent is connection:
                self._ttfb_unsent = None
            if self._ttfb_open is connection:
                self._ttfb_open = None
                await self.cancel_ttfb_metrics()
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

    async def _handle(self, message: dict | None, connection: LiveConnection) -> None:
        kind = message.get("type") if message is not None else None
        if kind == "frame":
            seq, timestamp, faces = (message.get(key) for key in ("seq", "timestamp", "faces"))
            if not _is_result(seq, timestamp, faces):
                self._skip_malformed(message)
                return
            # Results are coming: the session works, so the next failure backs off from the start.
            self._failures, self._retry = 0, FIRST_RETRY_S
            if self._ttfb_open is connection:
                self._ttfb_open = None
                await self.stop_ttfb_metrics()
            await self.push_frame(
                EmotiSenseResultFrame(
                    analysis_id=connection.analysis_id, seq=seq, timestamp=timestamp, faces=faces
                )
            )
        elif message is None:
            self._skip_malformed(message)
        elif kind == "throttled":
            logger.warning(f"{self}: the live service dropped a frame for exceeding its rate")
        elif kind == "error":
            logger.warning(
                f"{self}: live service error {message.get('code')}: {message.get('detail')}"
            )

    def _skip_malformed(self, message: dict | None) -> None:
        """Log a message it can't use, at warning level the first time and at debug after that."""
        text = f"{self}: skipping a live service message it can't read: {message!r}"
        if self._warned_malformed:
            logger.debug(text)
        else:
            self._warned_malformed = True
            logger.warning(text)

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


def _is_result(seq, timestamp, faces) -> bool:
    """Whether a ``frame`` message's fields have the shape the result frame promises."""
    is_number = isinstance(timestamp, int | float) and not isinstance(timestamp, bool)
    return (
        isinstance(seq, int)
        and not isinstance(seq, bool)
        and (timestamp is None or is_number)
        and isinstance(faces, dict)
        and all(isinstance(face, dict) for face in faces.values())
    )
