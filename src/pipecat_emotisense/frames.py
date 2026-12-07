#
# Copyright (c) 2026, EmotiSense AI, Inc.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The frames that carry the live service's results, and whether it is working, through the pipeline."""

from dataclasses import dataclass
from typing import Any

from pipecat.frames.frames import SystemFrame


# A system frame, so the user interrupting the bot doesn't drop the results of them speaking.
@dataclass
class EmotiSenseResultFrame(SystemFrame):
    """One video frame's analysis from the EmotiSense live service.

    Parameters:
        analysis_id: The session's analysis, to fetch its full result later.
        seq: The result's number in the session, from 1.
        timestamp: Seconds into the session of the analyzed frame, or None with no face.
        faces: Each tracked face's frame object, keyed by face id, as in the video result JSON.
    """

    analysis_id: str | None
    seq: int
    timestamp: float | None
    faces: dict[str, Any]

    def __str__(self):
        return (
            f"{self.name}(seq: {self.seq}, timestamp: {self.timestamp}, faces: {len(self.faces)})"
        )


@dataclass
class EmotiSenseStatusFrame(SystemFrame):
    """Whether the EmotiSense live service is reading the user's face, pushed when that changes.

    The service pushes one when it stops working (no API key, a refused or unavailable session, or
    a session the live service closed for good) and, if it was only unavailable, another when it works
    again. Until the first, assume it works.

    Parameters:
        working: Whether it is reading the user's face, as far as it can (it needs their video).
        detail: Why it isn't, when it isn't.
        permanent: Whether it stopped for good, for the rest of the pipeline.
    """

    working: bool
    detail: str | None = None
    permanent: bool = False

    def __str__(self):
        return f"{self.name}(working: {self.working}, permanent: {self.permanent}, detail: {self.detail})"
