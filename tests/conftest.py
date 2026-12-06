"""Shared fixtures: a face result as the live service sends it, and a scripted live service."""

import json
from pathlib import Path

import pytest
from websockets.asyncio.server import serve

from pipecat_emotisense import service as service_module
from pipecat_emotisense.api import LiveSessionGrant

INTERPRETATION_LABELS = (
    "joy",
    "surprise",
    "concentration",
    "friendliness",
    "nervousness",
    "concern",
    "skepticism",
    "embarrassment",
    "frustration",
    "confusion",
    "dissatisfaction",
    "disgust",
    "anger",
    "sadness",
    "discomfort",
    "fear",
)
REGIONS = ("eyebrows", "eyes", "nose", "mouth")


def face(
    interpretations=None,
    movements=None,
    available=True,
    reason=None,
    characteristics=None,
    looking_away=None,
    interpretation_reason=None,
):
    """One face's frame object, with only what the package reads.

    Args:
        interpretations: Scores to set; the rest are 0. Defaults to a friendly face.
        movements: region -> (movement, strength); the other regions show none.
        available: False for a face that couldn't be read.
        reason: Why it couldn't be read, when not available. Defaults to calibrating.
        characteristics: {"negativity", "positivity"} to set; none by default.
        looking_away: True or False for a gaze reading; none by default.
        interpretation_reason: Why only the interpretations couldn't be read, such as excessive_occlusion.
    """
    status = {"available": available, "reason": None if available else (reason or "calibrating")}
    scores = {label: 0.0 for label in INTERPRETATION_LABELS}
    scores.update({"friendliness": 0.5, "joy": 0.3} if interpretations is None else interpretations)
    shown = movements or {}
    facial_movement = {
        region: {
            "visibility": "visible",
            "movement": shown.get(region, ("none", None))[0],
            "strength": shown.get(region, ("none", None))[1],
        }
        for region in REGIONS
    }
    interpretation_status = status
    if available and interpretation_reason:
        interpretation_status = {"available": False, "reason": interpretation_reason}
    characteristics_status = {
        "available": available and characteristics is not None,
        "reason": None,
    }
    result = {
        "timestamp": 0.2,
        "expression_analysis": {
            "status": status,
            "results": {
                "facial_movement": facial_movement if available else None,
                "facial_expression_characteristics": {
                    "status": characteristics_status,
                    "results": characteristics if characteristics_status["available"] else None,
                },
                "facial_interpretation": {
                    "status": interpretation_status,
                    "results": scores if interpretation_status["available"] else None,
                },
            },
        },
    }
    if looking_away is not None:
        result["gaze"] = {
            "status": {"available": True, "reason": None},
            "results": {"looking_away": looking_away},
        }
    return result


def recorded(name):
    """Results recorded from the live API: [{"timestamp", "faces"}], faces trimmed to what the package reads."""
    return json.loads((Path(__file__).parent / "data" / name).read_text())


READY = {
    "type": "ready",
    "analysis_id": "an_1",
    "limits": {
        "fps": 5,
        "burst": 10,
        "max_frame_bytes": 500 * 1024,
        "max_width": 1280,
        "max_height": 720,
    },
}


def result_message(seq):
    return json.dumps({"type": "frame", "seq": seq, "timestamp": 0.2, "faces": {"face_1": face()}})


class ScriptedLiveService:
    """Runs each new session through the next script; the last one repeats."""

    def __init__(self):
        self.scripts = []
        self.sessions = 0
        self.reserved = []  # each reservation's (base_url, api_key, tracking_mode, sensitivity)

    async def handle(self, websocket):
        self.sessions += 1
        script = self.scripts[min(self.sessions, len(self.scripts)) - 1]
        await websocket.send(json.dumps(READY))
        await script(websocket)


async def answer_each(websocket):
    """A result for each frame, until the client stops."""
    seq = 0
    async for data in websocket:
        if isinstance(data, str):
            return
        seq += 1
        await websocket.send(result_message(seq))


@pytest.fixture
async def scripted(monkeypatch):
    fake = ScriptedLiveService()
    async with serve(fake.handle, "127.0.0.1", 0, subprotocols=["fer-live.v1"]) as server:
        port = server.sockets[0].getsockname()[1]

        async def reserve(*args):
            fake.reserved.append(args)
            return LiveSessionGrant(url=f"ws://127.0.0.1:{port}/v1/live", token="tok")

        monkeypatch.setattr(service_module, "reserve_session", reserve)
        # Retry quickly, so a test sees the session after a failure.
        monkeypatch.setattr(service_module, "FIRST_RETRY_S", 0.1)
        yield fake
