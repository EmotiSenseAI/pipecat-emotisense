"""Shared fixtures: a face result as the live service sends it."""

import json
from pathlib import Path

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
