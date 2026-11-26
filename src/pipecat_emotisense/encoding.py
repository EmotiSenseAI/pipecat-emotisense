#
# Copyright (c) 2026, EmotiSense AI, Inc.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Turning a raw Pipecat image into a JPEG the live service accepts."""

import io

from PIL import Image

from pipecat_emotisense.limits import LiveLimits

# Tried in order until the JPEG fits max_frame_bytes.
QUALITIES = (85, 70, 55)


def fit_size(width: int, height: int, limits: LiveLimits) -> tuple[int, int]:
    """The largest size with the same aspect ratio that fits the limits, never larger than now.

    Args:
        width: The image's width.
        height: The image's height.
        limits: The session's limits: its longer side and shorter side caps.

    Returns:
        The (width, height) to send.
    """
    scale = min(1.0, limits.max_width / max(width, height), limits.max_height / min(width, height))
    return max(1, int(width * scale)), max(1, int(height * scale))


def encode_jpeg(
    image: bytes, size: tuple[int, int], mode: str | None, limits: LiveLimits
) -> bytes | None:
    """Encode raw pixels as a JPEG within the session's limits.

    Args:
        image: The raw pixels, as in ``ImageRawFrame.image``.
        size: The image's (width, height).
        mode: The pixels' layout, such as ``"RGB"``, as in ``ImageRawFrame.format``.
        limits: The session's limits.

    Returns:
        The JPEG, or None when even the lowest quality is too many bytes.

    Raises:
        ValueError: The pixels don't match the mode and size, or Pillow doesn't know the mode.
    """
    picture = Image.frombytes(mode or "RGB", size, image)
    if picture.mode != "RGB":
        picture = picture.convert("RGB")
    target = fit_size(*picture.size, limits)
    if target != picture.size:
        picture = picture.resize(target, Image.Resampling.BILINEAR)
    for quality in QUALITIES:
        buffer = io.BytesIO()
        picture.save(buffer, format="JPEG", quality=quality)
        if buffer.tell() <= limits.max_frame_bytes:
            return buffer.getvalue()
    return None
