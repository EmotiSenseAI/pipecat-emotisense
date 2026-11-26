#
# Copyright (c) 2026, EmotiSense AI, Inc.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""What the LLM is told about the user's face: how it changed before each message, as a short note."""

from dataclasses import dataclass, field

# Interpretations under this are noise (the video result's event highlights use the same floor).
FLOOR = 0.10
# A second interpretation is named when its peak is within this share of the first's (as the event highlights).
SECOND_RATIO = 0.8
# A baseline at or above this is worth naming even when it doesn't change.
NOTABLE = 0.25
# A baseline that moved this much is worth naming even when it stays low.
CHANGE = 0.15
# The most moments in one note: the strongest, told in time order.
MAX_MOMENTS = 3
# A movement missing for at most this long is still the same moment, and movements starting within
# this long of each other are one moment (the video result's events group a compound movement alike).
BRIDGE_S = 0.5
# A movement seen on fewer results is a flicker, not a moment.
MIN_MOMENT_SAMPLES = 2
# The results averaged for the start and for the end of the baseline.
EDGE_SAMPLES = 3
# The oldest result a note covers by default: a brief spoken reply (about 16 s at 150 words a minute) and the
# user's turn, with room for a longer answer.
MAX_AGE_S = 25.0

_STRENGTH_RANK = {"slight": 1, "clear": 2, "strong": 3}


@dataclass(frozen=True)
class _Sample:
    at: float
    movements: dict[str, tuple[str, str | None]]  # region -> (movement, strength or qualifier)
    interpretations: dict[str, float]


@dataclass
class _Run:
    region: str
    movement: str
    strength: str | None
    start: float
    last: float
    before: dict[str, float]  # the interpretations just before it began
    samples: int = 0
    peaks: dict[str, float] = field(default_factory=dict)

    def add(self, sample: _Sample, strength: str | None) -> None:
        self.last = sample.at
        self.samples += 1
        self.strength = strength or self.strength
        for label, score in sample.interpretations.items():
            self.peaks[label] = max(score, self.peaks.get(label, 0.0))

    def salience(self) -> tuple[int, float]:
        return _STRENGTH_RANK.get(self.strength or "", 2 if self.strength else 1), max(self.peaks.values(), default=0.0)


@dataclass
class _Moment:
    """Runs of movements that started together, and the later times the same ones did."""

    runs: list[_Run]
    # Told as one with it: a repeat takes no slot of its own, so other movements keep theirs.
    repeats: list["_Moment"] = field(default_factory=list)

    @property
    def start(self) -> float:
        return self.runs[0].start

    def signature(self) -> tuple[tuple[str, str | None], ...]:
        # The grade is part of it: a slight frown then a strong one is an escalation, told as two.
        return tuple(sorted((run.movement, run.strength or "") for run in self.runs))

    def salience(self) -> tuple[int, float]:
        return max(run.salience() for moment in (self, *self.repeats) for run in moment.runs)

    def rises(self) -> list[tuple[str, float]]:
        """The interpretations the movements pushed the face toward, most first, each with its peak."""
        rise_of: dict[str, float] = {}
        peak_of: dict[str, float] = {}
        for moment in (self, *self.repeats):
            before = moment.runs[0].before
            for run in moment.runs:
                for label, peak in run.peaks.items():
                    if peak > before.get(label, 0.0):
                        rise_of[label] = max(peak - before.get(label, 0.0), rise_of.get(label, 0.0))
                        peak_of[label] = max(peak, peak_of.get(label, 0.0))
        return [(label, peak_of[label]) for label in sorted(rise_of, key=lambda label: -rise_of[label])]


class FaceTimeline:
    """The user's face since the last message, told as a note for the LLM."""

    def __init__(self, max_age_s: float = MAX_AGE_S):
        """Start with no results.

        Args:
            max_age_s: The oldest result a note covers, in seconds before it.
        """
        self._max_age_s = max_age_s
        self.reset()

    def reset(self) -> None:
        """Forget the results so far."""
        self._samples: list[_Sample] = []

    def add(self, faces: dict, at: float) -> None:
        """Add one video frame's result.

        Args:
            faces: The result's faces, each a frame object of the video result JSON. The first face is read:
                sessions track a single face.
            at: When the result arrived, in seconds on the clock :meth:`note` is given.
        """
        face = next(iter(faces.values()), None)
        if face is None or not face["expression_analysis"]["status"]["available"]:
            return
        results = face["expression_analysis"]["results"]
        movements = {
            region: (reading["movement"], reading["strength"])
            for region, reading in (results["facial_movement"] or {}).items()
            if reading["movement"] not in (None, "none")
        }
        interpretation = results["facial_interpretation"]
        interpretations = {}
        if interpretation["status"]["available"]:
            interpretations = {k: v for k, v in interpretation["results"].items() if v is not None}
        self._samples.append(_Sample(at, movements, interpretations))
        while at - self._samples[0].at > self._max_age_s:
            self._samples.pop(0)

    def note(self, now: float) -> str | None:
        """The note on the face so far.

        Args:
            now: The time of the message the note goes before.

        Returns:
            The note, or None when no result of the last ``max_age_s`` seconds had a readable face.
        """
        samples = [sample for sample in self._samples if now - sample.at <= self._max_age_s]
        if not samples:
            return None
        parts = [_baseline(samples)]
        parts += [_moment_text(moment, now) for moment in _moments(samples)]
        span = max(1, round(now - samples[0].at))
        return (
            "Camera note, not the user's words: the user's face over the "
            f"{span} s before their next message (expression intensities from 0 to 1): "
            f"{'; '.join(parts)}."
        )


def _baseline(samples: list[_Sample]) -> str:
    readable = [s for s in samples if s.interpretations]
    if not readable:
        return "expression unreadable"
    start = _mean(readable[:EDGE_SAMPLES])
    end = _mean(readable[-EDGE_SAMPLES:])
    first = max(start, key=start.__getitem__)
    last = max(end, key=end.__getitem__)
    if start[first] < NOTABLE:
        first = last  # nothing at first: tell the end's interpretation from where it started
    elif end[last] < NOTABLE:
        last = first  # nothing at the end: tell the start's interpretation to where it went
    if first != last:
        return f"{first} {start[first]:.2f} at first, then {last} {end[last]:.2f}"
    begun, ended = start.get(first, 0.0), end.get(first, 0.0)
    if abs(ended - begun) >= CHANGE:
        return f"{first} {'rising' if ended > begun else 'fading'} from {begun:.2f} to {ended:.2f}"
    if max(begun, ended) >= NOTABLE:
        return f"steady {first} around {(begun + ended) / 2:.2f}"
    return "neutral throughout"


def _mean(samples: list[_Sample]) -> dict[str, float]:
    totals: dict[str, float] = {}
    for sample in samples:
        for label, score in sample.interpretations.items():
            totals[label] = totals.get(label, 0.0) + score
    return {label: total / len(samples) for label, total in totals.items()}


def _moments(samples: list[_Sample]) -> list[_Moment]:
    """The runs of movements, those starting together as one and repeats with the first, the strongest few, in time order."""
    open_runs: dict[str, _Run] = {}
    runs: list[_Run] = []
    for index, sample in enumerate(samples):
        for region, (movement, strength) in sample.movements.items():
            run = open_runs.get(region)
            if run is None or run.movement != movement or sample.at - run.last > BRIDGE_S:
                before = _mean(samples[max(0, index - EDGE_SAMPLES) : index]) if index else {}
                run = open_runs[region] = _Run(region, movement, strength, sample.at, sample.at, before)
                runs.append(run)
            run.add(sample, strength)
    moments: list[_Moment] = []
    for run in sorted((run for run in runs if run.samples >= MIN_MOMENT_SAMPLES), key=lambda run: run.start):
        if moments and run.start - moments[-1].start <= BRIDGE_S:
            moments[-1].runs.append(run)
        else:
            moments.append(_Moment([run]))
    first_of: dict[tuple, _Moment] = {}
    for moment in moments:
        if earlier := first_of.get(moment.signature()):
            earlier.repeats.append(moment)
        else:
            first_of[moment.signature()] = moment
    strongest = sorted(first_of.values(), key=_Moment.salience, reverse=True)[:MAX_MOMENTS]
    return sorted(strongest, key=lambda run: run.start)


def _moment_text(moment: _Moment, now: float) -> str:
    if moment.repeats:
        times = [f"{max(1, round(now - each.start))} s" for each in (moment, *moment.repeats)]
        count = "twice" if len(times) == 2 else f"{len(times)} times"
        when = f"{count}, {', '.join(times[:-1])} and {times[-1]} before"
    else:
        seconds = round(now - moment.start)
        when = "just before" if seconds < 1 else f"{seconds} s before"
    movements = " and ".join(
        run.movement.replace("_", " ") + (f" ({run.strength})" if run.strength else "") for run in moment.runs
    )
    text = f"{movements} {when}"
    named = [(label, score) for label, score in moment.rises()[:2] if score >= FLOOR]
    if len(named) == 2 and named[1][1] < named[0][1] * SECOND_RATIO:
        named = named[:1]
    if named:
        text += ", with " + " and ".join(f"{label} {score:.2f}" for label, score in named)
    return text
