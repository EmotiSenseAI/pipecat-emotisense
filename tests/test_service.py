"""End to end against a fake live service that enforces routers/live.py's limits."""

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
)
from pipecat.tests.utils import SleepFrame, run_test
from websockets.asyncio.server import serve

from pipecat_emotisense import EmotiSenseLiveService, EmotiSenseResultFrame, EmotiSenseStatusFrame
from pipecat_emotisense import service as service_module
from pipecat_emotisense.api import LiveSessionGrant, SessionRefused, SessionUnavailable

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
        await websocket.send(
            json.dumps(
                {
                    "type": "ready",
                    "analysis_id": "an_1",
                    "limits": {
                        "fps": self.fps,
                        "burst": BURST,
                        "max_frame_bytes": MAX_FRAME_BYTES,
                        "max_width": MAX_WIDTH,
                        "max_height": MAX_HEIGHT,
                        "max_session_seconds": 7200,
                        "idle_timeout_seconds": 30,
                    },
                }
            )
        )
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
            await websocket.send(
                json.dumps(
                    {
                        "type": "frame",
                        "seq": self.accepted,
                        "timestamp": 0.2,
                        "faces": {"face_1": face()},
                    }
                )
            )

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
    began = time.monotonic()
    down, up = await run_test(
        EmotiSenseLiveService(api_key="key"),
        frames_to_send=[*_at_30fps(seconds, _camera()), SleepFrame(sleep=0.3)],
    )
    # The camera ran longer than `seconds` where sleeps overshoot (by over a third on Windows, whose
    # timer ticks every 15.6 ms), and the service sends by the real time: the cap is the time it took.
    elapsed = time.monotonic() - began
    assert live.refused == [] and live.throttled == 0 and live.closed_with is None
    # The first frame opens the session and isn't sent, then about 90% of the rate.
    assert live.fps * 0.9 * (seconds - 1) <= live.accepted <= live.fps * elapsed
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
async def test_transcriptions_pass_through_with_no_notes(live):
    # Telling the LLM about the face is EmotiSenseFaceExtension's job now, in the LLM service.
    down, _ = await run_test(
        EmotiSenseLiveService(api_key="key"),
        frames_to_send=[
            *_at_30fps(1.5, _camera()),
            SleepFrame(sleep=0.3),
            TranscriptionFrame(text="hello there", user_id="u", timestamp="now"),
        ],
    )
    assert [f.text for f in down if isinstance(f, TranscriptionFrame)] == ["hello there"]
    assert not [f for f in down if isinstance(f, LLMMessagesAppendFrame)]
    assert [f for f in down if isinstance(f, EmotiSenseResultFrame)]


async def test_refused_reservation_is_a_permanent_error(monkeypatch):
    async def reserve(*args):
        raise SessionRefused("reserving a live session failed with HTTP 401: bad key")

    monkeypatch.setattr(service_module, "reserve_session", reserve)
    down, up = await run_test(
        EmotiSenseLiveService(api_key="key"), frames_to_send=[_camera(), SleepFrame(sleep=0.2)]
    )
    errors = [f for f in up if isinstance(f, ErrorFrame)]
    assert len(errors) == 1 and "401" in errors[0].error
    # Downstream, for the extension: it stopped working, for good.
    [status] = [f for f in down if isinstance(f, EmotiSenseStatusFrame)]
    assert not status.working and status.permanent and "401" in status.detail


async def test_missing_api_key_is_reported(monkeypatch):
    monkeypatch.delenv("EMOTISENSE_API_KEY", raising=False)
    down, up = await run_test(EmotiSenseLiveService(), frames_to_send=[_camera()])
    assert any("API key" in f.error for f in up if isinstance(f, ErrorFrame))
    [status] = [f for f in down if isinstance(f, EmotiSenseStatusFrame)]
    assert not status.working and status.permanent and "API key" in status.detail


@pytest.mark.parametrize("live", [5], indirect=True)
async def test_unavailable_then_working_again_is_told_downstream(live, monkeypatch):
    grant, calls = service_module.reserve_session, []

    async def reserve(*args):
        calls.append(args)
        if len(calls) == 1:
            raise SessionUnavailable("no capacity", retry_after=0.1)
        return await grant(*args)

    monkeypatch.setattr(service_module, "reserve_session", reserve)
    down, _ = await run_test(
        EmotiSenseLiveService(api_key="key"),
        frames_to_send=[*_at_30fps(1.5, _camera()), SleepFrame(sleep=0.3)],
    )
    statuses = [(f.working, f.permanent) for f in down if isinstance(f, EmotiSenseStatusFrame)]
    assert statuses == [(False, False), (True, False)]
    assert [f for f in down if isinstance(f, EmotiSenseResultFrame)]


@pytest.mark.parametrize("live", [5], indirect=True)
async def test_no_status_while_it_works(live):
    down, _ = await run_test(
        EmotiSenseLiveService(api_key="key"),
        frames_to_send=[*_at_30fps(1.5, _camera()), SleepFrame(sleep=0.3)],
    )
    assert not [f for f in down if isinstance(f, EmotiSenseStatusFrame)]
