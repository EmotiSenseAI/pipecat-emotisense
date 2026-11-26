"""End to end against a fake live service that enforces routers/live.py's limits."""

import asyncio
import collections
import io
import json
import time

import pytest
from conftest import face
from PIL import Image
from pipecat.frames.frames import (
    ErrorFrame,
    InputImageRawFrame,
    LLMMessagesAppendFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
)
from pipecat.tests.utils import SleepFrame, run_test
from websockets.asyncio.server import serve

from pipecat_emotisense import EmotiSenseLiveService, EmotiSenseResultFrame
from pipecat_emotisense import service as service_module
from pipecat_emotisense.api import LiveSessionGrant, SessionRefused

# routers/live.py and config/settings.py.
BURST = 10
MAX_VIOLATIONS = 25
VIOLATION_WINDOW_S = 10.0
MAX_FRAME_BYTES = 500 * 1024
MAX_WIDTH, MAX_HEIGHT = 1280, 720


class FakeLiveService:
    """Accepts frames as the live box does, and records what it would have refused."""

    def __init__(self, fps):
        self.fps = fps
        self.accepted = 0
        self.throttled = 0
        self.refused = []
        self.closed_with = None
        self.stopped = False

    async def handle(self, websocket):
        assert websocket.request.headers["Authorization"] == "Bearer tok"
        await websocket.send(json.dumps({"type": "ready", "analysis_id": "an_1", "limits": {
            "fps": self.fps, "burst": BURST, "max_frame_bytes": MAX_FRAME_BYTES,
            "max_width": MAX_WIDTH, "max_height": MAX_HEIGHT,
            "max_session_seconds": 7200, "idle_timeout_seconds": 30}}))
        tokens, at = BURST, time.monotonic()
        violations = collections.deque()
        async for data in websocket:
            if isinstance(data, str):
                assert json.loads(data) == {"type": "stop"}
                self.stopped = True
                await websocket.send(json.dumps({"type": "done", "analysis_id": "an_1"}))
                await websocket.close()
                return
            now = time.monotonic()
            tokens, at = min(BURST, tokens + (now - at) * self.fps), now
            problem = None
            if tokens < 1:
                self.throttled += 1
                problem = "throttled"
            else:
                tokens -= 1
                problem = self._check(data)
            if problem:
                self.refused.append(problem)
                violations.append(now)
                while violations[0] < now - VIOLATION_WINDOW_S:
                    violations.popleft()
                if len(violations) > MAX_VIOLATIONS:
                    self.closed_with = 1008
                    await websocket.close(1008)
                    return
                continue
            self.accepted += 1
            await websocket.send(json.dumps(
                {"type": "frame", "seq": self.accepted, "timestamp": 0.2, "faces": {"face_1": face()}}))

    def _check(self, data):
        if len(data) > MAX_FRAME_BYTES:
            return "too_big"
        with Image.open(io.BytesIO(data), formats=["JPEG"]) as picture:
            width, height = picture.size
        if max(width, height) > MAX_WIDTH or min(width, height) > MAX_HEIGHT:
            return "resolution_too_large"
        return None


@pytest.fixture
async def live(request, monkeypatch):
    fake = FakeLiveService(fps=request.param)
    async with serve(fake.handle, "127.0.0.1", 0, subprotocols=["fer-live.v1"]) as server:
        port = server.sockets[0].getsockname()[1]

        async def reserve(*args):
            return LiveSessionGrant(url=f"ws://127.0.0.1:{port}/v1/live", token="tok")

        monkeypatch.setattr(service_module, "reserve_session", reserve)
        yield fake


def _camera(width=1920, height=1080):
    image = Image.linear_gradient("L").resize((width, height)).convert("RGB").tobytes()
    return InputImageRawFrame(image=image, size=(width, height), format="RGB")


def _at_30fps(seconds, frame):
    frames = []
    for _ in range(int(seconds * 30)):
        frames += [frame, SleepFrame(sleep=1 / 30)]
    return frames


@pytest.mark.parametrize("live", [5, 2], indirect=True)
async def test_30fps_1080p_camera_stays_within_the_service_limits(live):
    seconds = 4
    down, up = await run_test(
        EmotiSenseLiveService(api_key="key"),
        frames_to_send=[*_at_30fps(seconds, _camera()), SleepFrame(sleep=0.3)],
    )
    assert live.refused == [] and live.throttled == 0 and live.closed_with is None
    # The first frame opens the session and isn't sent, then about 90% of the rate.
    assert live.fps * 0.9 * (seconds - 1) <= live.accepted <= live.fps * seconds
    results = [f for f in down if isinstance(f, EmotiSenseResultFrame)]
    assert len(results) == live.accepted
    assert results[0].analysis_id == "an_1" and "face_1" in results[0].faces
    assert not [f for f in up if isinstance(f, ErrorFrame)]
    assert live.stopped


@pytest.mark.parametrize("live", [5], indirect=True)
async def test_portrait_camera_is_scaled_to_fit(live):
    await run_test(
        EmotiSenseLiveService(api_key="key"),
        frames_to_send=[*_at_30fps(1.5, _camera(1080, 1920)), SleepFrame(sleep=0.3)],
    )
    assert live.accepted > 0 and live.refused == []


@pytest.mark.parametrize("live", [5], indirect=True)
async def test_a_note_on_the_face_goes_ahead_of_each_transcription(live):
    down, _ = await run_test(
        EmotiSenseLiveService(api_key="key"),
        frames_to_send=[
            *_at_30fps(1.5, _camera()),
            SleepFrame(sleep=0.3),
            TranscriptionFrame(text="hello there", user_id="u", timestamp="now"),
            TranscriptionFrame(text="right after", user_id="u", timestamp="now"),
            UserStartedSpeakingFrame(),  # a system frame, which can overtake a queued transcription
        ],
    )
    spoken = [f for f in down if isinstance(f, (LLMMessagesAppendFrame, TranscriptionFrame))]
    note, first, second = spoken  # none before the second: no results since the first
    assert isinstance(first, TranscriptionFrame) and isinstance(second, TranscriptionFrame)
    assert note.run_llm is False
    [message] = note.messages
    assert message["role"] == "developer"
    assert "Camera note, not the user's words" in message["content"]
    assert "steady friendliness around 0.50" in message["content"]


@pytest.mark.parametrize("live", [5], indirect=True)
async def test_face_notes_can_be_turned_off(live):
    service = EmotiSenseLiveService(api_key="key", face_notes=False)
    down, _ = await run_test(
        service,
        frames_to_send=[
            *_at_30fps(1.5, _camera()),
            SleepFrame(sleep=0.3),
            TranscriptionFrame(text="hello there", user_id="u", timestamp="now"),
            *_at_30fps(1, _camera()),
            SleepFrame(sleep=0.3),
        ],
    )
    assert not service._timeline._samples  # results aren't kept for notes that won't be sent
    assert not [f for f in down if isinstance(f, LLMMessagesAppendFrame)]
    assert [f for f in down if isinstance(f, EmotiSenseResultFrame)]


async def test_refused_reservation_is_a_permanent_error(monkeypatch):
    async def reserve(*args):
        raise SessionRefused("reserving a live session failed with HTTP 401: bad key")

    monkeypatch.setattr(service_module, "reserve_session", reserve)
    _, up = await run_test(EmotiSenseLiveService(api_key="key"), frames_to_send=[_camera(), SleepFrame(sleep=0.2)])
    errors = [f for f in up if isinstance(f, ErrorFrame)]
    assert len(errors) == 1 and "401" in errors[0].error


async def test_missing_api_key_is_reported(monkeypatch):
    monkeypatch.delenv("EMOTISENSE_API_KEY", raising=False)
    _, up = await run_test(EmotiSenseLiveService(), frames_to_send=[_camera()])
    assert any("API key" in f.error for f in up if isinstance(f, ErrorFrame))

