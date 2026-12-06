"""Opening a live session: the ready handshake, and what it does with one it can't use."""

import json

import pytest
from websockets.asyncio.server import serve

from pipecat_emotisense.api import LiveSessionGrant, SessionRefused, SessionUnavailable
from pipecat_emotisense.connection import LiveConnection

LIMITS = {"fps": 5, "max_frame_bytes": 512000, "max_width": 1280, "max_height": 720}


async def _open_with_first_message(first):
    async def handle(websocket):
        await websocket.send(first)
        await websocket.wait_closed()

    async with serve(handle, "127.0.0.1", 0, subprotocols=["fer-live.v1"]) as server:
        port = server.sockets[0].getsockname()[1]
        return await LiveConnection.open(LiveSessionGrant(url=f"ws://127.0.0.1:{port}", token="t"))


async def test_a_ready_session_gives_its_limits_and_analysis():
    connection = await _open_with_first_message(
        json.dumps({"type": "ready", "analysis_id": "an_1", "limits": LIMITS})
    )
    assert connection.analysis_id == "an_1"
    assert connection.limits.fps == 5 and connection.limits.max_width == 1280
    await connection.close()


@pytest.mark.parametrize(
    "first",
    [
        "not json",
        "[1, 2]",
        json.dumps({"type": "ready", "analysis_id": "an_1"}),
        json.dumps({"type": "ready", "limits": {**LIMITS, "fps": 0}}),
        json.dumps({"type": "ready", "limits": {**LIMITS, "max_width": "wide"}}),
        json.dumps({"type": "ready", "limits": {k: v for k, v in LIMITS.items() if k != "fps"}}),
    ],
    ids=["not json", "not an object", "no limits", "zero fps", "bad width", "no fps"],
)
async def test_a_ready_message_it_cant_read_is_unavailable(first):
    with pytest.raises(SessionUnavailable):
        await _open_with_first_message(first)


async def test_a_refusal_a_new_session_would_get_again_is_refused():
    with pytest.raises(SessionRefused, match="account_inactive"):
        await _open_with_first_message(
            json.dumps({"type": "error", "code": "account_inactive", "detail": "suspended"})
        )


async def test_another_refusal_is_unavailable():
    with pytest.raises(SessionUnavailable, match="at_capacity"):
        await _open_with_first_message(json.dumps({"type": "error", "code": "at_capacity"}))
