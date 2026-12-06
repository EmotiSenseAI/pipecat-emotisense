"""Reserving a session against a local stand-in for the REST API."""

import socket

import pytest
from aiohttp import web

from pipecat_emotisense.api import (
    LiveSessionGrant,
    SessionRefused,
    SessionUnavailable,
    reserve_session,
)


@pytest.fixture
async def api():
    """Serves POST /api/live/sessions with whatever response a test sets, and records requests."""
    state = {"response": None, "requests": []}

    async def sessions(request):
        state["requests"].append(
            {"authorization": request.headers.get("Authorization"), "body": await request.json()}
        )
        return state["response"]()

    app = web.Application()
    app.router.add_post("/api/live/sessions", sessions)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    state["url"] = f"http://127.0.0.1:{port}"
    yield state
    await runner.cleanup()


async def _reserve(api):
    return await reserve_session(api["url"] + "/", "fer_sk_test", "single_face", "medium")


async def test_a_reserved_session_gives_its_url_and_token(api):
    api["response"] = lambda: web.json_response(
        {"data": {"url": "wss://live/v1", "token": "tok"}}, status=201
    )
    assert await _reserve(api) == LiveSessionGrant(url="wss://live/v1", token="tok")
    # The trailing slash on the base URL is tolerated.
    assert api["requests"] == [
        {
            "authorization": "Bearer fer_sk_test",
            "body": {"tracking_mode": "single_face", "detection_sensitivity": "medium"},
        }
    ]


@pytest.mark.parametrize("status", [400, 401, 402, 403, 404, 422])
async def test_statuses_retrying_wont_change_are_refusals(api, status):
    api["response"] = lambda: web.json_response({"detail": "bad key"}, status=status)
    with pytest.raises(SessionRefused, match=f"HTTP {status}: bad key"):
        await _reserve(api)


@pytest.mark.parametrize(
    "headers, retry_after",
    [
        ({"Retry-After": "7"}, 7.0),
        ({"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}, None),
        ({}, None),
    ],
)
async def test_other_statuses_are_unavailable_with_the_wait_asked(api, headers, retry_after):
    api["response"] = lambda: web.json_response({"detail": "busy"}, status=503, headers=headers)
    with pytest.raises(SessionUnavailable, match="HTTP 503: busy") as raised:
        await _reserve(api)
    assert raised.value.retry_after == retry_after


async def test_a_body_that_isnt_json_still_reports_the_status(api):
    api["response"] = lambda: web.Response(text="<html>Bad gateway</html>", status=502)
    with pytest.raises(SessionUnavailable, match="HTTP 502: no detail"):
        await _reserve(api)


@pytest.mark.parametrize(
    "response",
    [
        lambda: web.json_response({"data": {"url": "wss://live/v1"}}, status=201),
        lambda: web.json_response({"url": "wss://live/v1", "token": "tok"}, status=201),
        lambda: web.Response(text="created", status=201),
    ],
    ids=["no token", "no data", "not json"],
)
async def test_a_created_session_it_cant_read_is_unavailable(api, response):
    api["response"] = response
    with pytest.raises(SessionUnavailable, match="response it can.t read"):
        await _reserve(api)


async def test_an_unreachable_api_is_unavailable():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]  # free once closed: nothing listens there
    with pytest.raises(SessionUnavailable, match="couldn't reach"):
        await reserve_session(f"http://127.0.0.1:{port}", "key", "single_face", "medium")
