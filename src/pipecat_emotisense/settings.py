#
# Copyright (c) 2026, EmotiSense AI, Inc.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The live service's runtime settings, and the frame that changes them mid-pipeline."""

from dataclasses import dataclass, field
from typing import Literal, get_args

from pipecat.frames.frames import ServiceUpdateSettingsFrame
from pipecat.services.settings import NOT_GIVEN, NotGiven, ServiceSettings, is_given

DetectionSensitivity = Literal["very_low", "low", "medium", "high", "very_high"]
DETECTION_SENSITIVITIES: tuple[str, ...] = get_args(DetectionSensitivity)


@dataclass
class EmotiSenseLiveSettings(ServiceSettings):
    """Runtime settings for :class:`~pipecat_emotisense.EmotiSenseLiveService`.

    A change takes effect from the next session: the service ends the open one, and the next
    video frame opens a new one, a new analysis, with the new settings.

    Parameters:
        detection_sensitivity: How readily a facial movement is reported: ``very_low``,
            ``low``, ``medium``, ``high``, or ``very_high``.
    """

    detection_sensitivity: DetectionSensitivity | NotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )

    def check(self) -> None:
        """Check the given fields' values.

        Raises:
            ValueError: ``detection_sensitivity`` isn't one the live service knows.
        """
        if (
            is_given(self.detection_sensitivity)
            and self.detection_sensitivity not in DETECTION_SENSITIVITIES
        ):
            raise ValueError(
                f"unknown detection_sensitivity {self.detection_sensitivity!r}: use one of "
                f"{', '.join(DETECTION_SENSITIVITIES)}"
            )


@dataclass
class EmotiSenseUpdateSettingsFrame(ServiceUpdateSettingsFrame[EmotiSenseLiveSettings]):
    """Changes :class:`~pipecat_emotisense.EmotiSenseLiveService`'s settings while it runs.

    Push it downstream with a ``delta`` of only the fields to change::

        await worker.queue_frame(
            EmotiSenseUpdateSettingsFrame(
                delta=EmotiSenseLiveService.Settings(detection_sensitivity="high")
            )
        )
    """
