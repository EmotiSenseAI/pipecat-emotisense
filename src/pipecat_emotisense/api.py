#
# Copyright (c) 2026, EmotiSense AI, Inc.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Reserving a live session with the EmotiSense REST API."""

from dataclasses import dataclass

import aiohttp

DEFAULT_BASE_URL = "https://api.emotisense.ai"
REQUEST_TIMEOUT_S = 15.0

# Statuses that won't change by retrying: a bad key, no allowance left, or a request the API rejects.
_REFUSED_STATUSES = {400, 401, 402, 403, 404, 422}


class SessionRefused(Exception):
    """A session can't be had until the key or account changes."""


class SessionUnavailable(Exception):
    """A session can't be had now, but may be shortly.

    Parameters:
        retry_after: The seconds the API asked to wait, if it said.
    """

    def __init__(self, message: str, retry_after: float | None = None):
        """Initialize the error.

        Args:
            message: What went wrong.
            retry_after: The seconds the API asked to wait, if it said.
        """
        super().__init__(message)
        self.retry_after = retry_after


@dataclass(frozen=True)
class LiveSessionGrant:
    """A reserved live session, good for one connection.

    Parameters:
        url: The WebSocket to connect to.
        token: The connection's credential.
    """

    url: str
    token: str


async def reserve_session(
    base_url: str, api_key: str, tracking_mode: str, detection_sensitivity: str
) -> LiveSessionGrant:
    """Reserve a live session with ``POST /api/live/sessions``.

    Args:
        base_url: The API's base URL.
        api_key: An EmotiSense API key.
        tracking_mode: The session's tracking mode.
        detection_sensitivity: The session's detection sensitivity.

    Returns:
        The reserved session.

    Raises:
        SessionRefused: The API refused in a way retrying won't change.
        SessionUnavailable: The API couldn't be reached, had no session to give now, or answered
            in a way this version doesn't understand.
    """
    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_S)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as http:
            async with http.post(
                f"{base_url.rstrip('/')}/api/live/sessions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "tracking_mode": tracking_mode,
                    "detection_sensitivity": detection_sensitivity,
                },
            ) as response:
                try:
                    body = await response.json(content_type=None)
                except ValueError:
                    body = None
                status, retry_after = response.status, response.headers.get("Retry-After")
    except (aiohttp.ClientError, TimeoutError) as error:
        raise SessionUnavailable(f"couldn't reach the EmotiSense API: {error!r}") from error

    if status == 201:
        try:
            data = body["data"]
            return LiveSessionGrant(url=data["url"], token=data["token"])
        except (KeyError, TypeError) as error:
            raise SessionUnavailable(
                f"the EmotiSense API reserved a live session but sent a response it can't read: {error!r}"
            ) from error
    detail = body.get("detail") if isinstance(body, dict) else None
    message = f"reserving a live session failed with HTTP {status}: {detail or 'no detail'}"
    if status in _REFUSED_STATUSES:
        raise SessionRefused(message)
    raise SessionUnavailable(message, _seconds(retry_after))


def _seconds(retry_after: str | None) -> float | None:
    try:
        return float(retry_after) if retry_after else None
    except ValueError:
        return None  # an HTTP date, which the API doesn't send
