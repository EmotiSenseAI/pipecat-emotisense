#
# Copyright (c) 2026, EmotiSense AI, Inc.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The frame that carries the live service's results through the pipeline."""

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
        timestamp: Seconds into the session of the analysed frame, or None with no face.
        faces: Each tracked face's frame object, keyed by face id, as in the video result JSON.
    """

    analysis_id: str | None
    seq: int
    timestamp: float | None
    faces: dict[str, Any]

    def __str__(self):
        return f"{self.name}(seq: {self.seq}, timestamp: {self.timestamp}, faces: {len(self.faces)})"
