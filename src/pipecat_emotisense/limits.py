#
# Copyright (c) 2026, EmotiSense AI, Inc.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The limits a live session's frames must keep to, as its ready message states them."""

from dataclasses import dataclass

# Sending a little under the server's rate leaves its burst for network jitter.
RATE_MARGIN = 0.9


@dataclass(frozen=True)
class LiveLimits:
    """What the live service accepts, from its ``ready`` message.

    Parameters:
        fps: The most frames per second the session accepts.
        max_frame_bytes: The largest JPEG it accepts, in bytes.
        max_width: The longest the longer side of a frame may be, in pixels.
        max_height: The longest the shorter side of a frame may be, in pixels.
    """

    fps: float
    max_frame_bytes: int
    max_width: int
    max_height: int

    @classmethod
    def from_ready(cls, limits: dict) -> "LiveLimits":
        """Read the limits of a ``ready`` message.

        Args:
            limits: The message's ``limits`` object.

        Returns:
            The limits.

        Raises:
            ValueError: A limit is missing, not a number, or not positive.
        """
        try:
            parsed = cls(
                fps=float(limits["fps"]),
                max_frame_bytes=int(limits["max_frame_bytes"]),
                max_width=int(limits["max_width"]),
                max_height=int(limits["max_height"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"unreadable session limits {limits!r}: {error!r}") from error
        if min(parsed.fps, parsed.max_frame_bytes, parsed.max_width, parsed.max_height) <= 0:
            raise ValueError(f"session limits must be positive: {limits!r}")
        return parsed

    @property
    def send_interval(self) -> float:
        """The seconds to wait between frames to stay under the rate."""
        return 1 / (self.fps * RATE_MARGIN)
