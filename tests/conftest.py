"""Shared fixtures: a face result as the live service sends it."""

import json
from pathlib import Path

INTERPRETATION_LABELS = (
    "joy", "surprise", "concentration", "friendliness", "nervousness", "concern", "skepticism",
    "embarrassment", "frustration", "confusion", "dissatisfaction", "disgust", "anger", "sadness",
    "discomfort", "fear",
)
REGIONS = ("eyebrows", "eyes", "nose", "mouth")


def face(interpretations=None, movements=None, available=True):
    """One face's frame object, with only what the package reads.

    Args:
        interpretations: Scores to set; the rest are 0. Defaults to a friendly face.
        movements: region -> (movement, strength); the other regions show none.
        available: False for a face that couldn't be read.
    """
    status = {"available": available, "reason": None if available else "calibrating"}
    scores = {label: 0.0 for label in INTERPRETATION_LABELS}
    scores.update({"friendliness": 0.5, "joy": 0.3} if interpretations is None else interpretations)
    shown = movements or {}
    facial_movement = {
        region: {"visibility": "visible", "movement": shown.get(region, ("none", None))[0],
                 "strength": shown.get(region, ("none", None))[1]}
        for region in REGIONS
    }
    return {
        "timestamp": 0.2,
        "expression_analysis": {
            "status": status,
            "results": {
                "facial_movement": facial_movement if available else None,
                "facial_expression_characteristics": {"status": status, "results": None},
                "facial_interpretation": {"status": status, "results": scores if available else None},
            },
        },
    }


def recorded(name):
    """Results recorded from the live API: [{"timestamp", "faces"}], faces trimmed to what the package reads."""
    return json.loads((Path(__file__).parent / "data" / name).read_text())
