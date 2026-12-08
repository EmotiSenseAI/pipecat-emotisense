#
# Copyright (c) 2026, EmotiSense AI, Inc.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""What the LLM is told about the user's face: what it showed in each part of a turn, in plain sentences.

A turn is told in up to three parts: while the bot spoke (from the end of the user's previous turn, so
the wait before the bot began is in it), the pause after, and while the user spoke. Each part says which
facial movements and interpretations the face showed, for how long when that stands out, whether it
leaned clearly negative or positive, and when the face couldn't be read or the user looked away.
"""

from dataclasses import dataclass

from loguru import logger

# An interpretation counts on a result scoring at least this, in a run of RUN_MIN_RESULTS results in a row
# (the video result's summary uses the same floor).
INTERPRETATION_MIN = 0.35
# Interpretations, and the overall direction's peaks, count from this many results in a row.
RUN_MIN_RESULTS = 2
# The most movements, and the most interpretations, told for one part.
MAX_ITEMS = 5
# Shown for at most this long in all: "for a brief moment" (it wins over "most of the time").
BRIEF_S = 1.0
# Shown for more than this share of the part, and at least MOST_MIN_S: "most of the time".
MOST_SHARE = 0.5
MOST_MIN_S = 2.0
# The overall direction is told when one of negativity and positivity peaks at DIRECTION_ON or more and
# the other at DIRECTION_OFF or less.
DIRECTION_ON = 0.5
DIRECTION_OFF = 0.1
# Not seeing the user's expressions (no video, or a face that couldn't be read), and the user looking away,
# are told from this share of the part.
UNSEEN_SHARE = 0.30
# A reason for not seeing their expressions under this share of the part is left out of what is told.
MIN_REASON_SHARE = 0.10
# Not seeing their expressions for at least this share of the part is "throughout".
THROUGHOUT_SHARE = 0.995
# A qualifier (inner, asymmetric, restrained) names a movement shown with it for this share of its time
# (the backend's MOVEMENT_QUALIFIER_SHARE).
QUALIFIER_SHARE = 0.7
# Each result stands for the time to the next one, at most this long; time no result stands for is time
# without camera video.
SLOT_MAX_S = 1.0
# A part shorter than this with nothing to tell is left out.
MIN_PART_S = 1.0
# The oldest result a turn covers: a fallback for a turn that runs for minutes.
MAX_AGE_S = 300.0

_VERBS = {
    "furrowing_eyebrows": "furrowed their eyebrows",
    "raising_eyebrows": "raised their eyebrows",
    ("raising_eyebrows", "inner"): "raised the inner ends of their eyebrows",
    ("raising_eyebrows", "asymmetric"): "raised one eyebrow",
    "eyes_wide_open": "opened their eyes wide",
    "squinting": "squinted",
    "wrinkling_nose": "wrinkled their nose",
    "puffing_cheeks": "puffed out their cheeks",
    "pouting": "pouted",
    "downturned_mouth": "turned down the corners of their mouth",
    "smiling": "smiled",
    ("smiling", "restrained"): "gave a restrained smile",
    ("smiling", "asymmetric"): "smiled on one side",
    "tongue_out": "stuck out their tongue",
    "biting_lip": "bit their lip",
    "lips_pressed_together": "pressed their lips together",
    "puckering_lips": "puckered their lips",
    "lips_tucked_in": "tucked their lips in",
    "mouth_wide_open": "opened their mouth wide",
}
_GRADES = {"slight": 1, "clear": 2, "strong": 3}
_QUALIFIERS = {"inner", "asymmetric", "restrained"}
_ADJECTIVES = {
    "joy": "happy",
    "surprise": "surprised",
    "concentration": "focused",
    "friendliness": "friendly",
    "nervousness": "nervous",
    "concern": "concerned",
    "skepticism": "skeptical",
    "embarrassment": "embarrassed",
    "frustration": "frustrated",
    "confusion": "confused",
    "dissatisfaction": "dissatisfied",
    "disgust": "disgusted",
    "anger": "angry",
    "sadness": "sad",
    "discomfort": "uncomfortable",
    "fear": "afraid",
}
# Why the expressions couldn't be read: the sentence when it is the only reason ({} is "for N% of it" or
# "throughout"), and the short form in a list of several.
_NO_VIDEO = "no_video"
_REASONS = {
    _NO_VIDEO: ("There was no camera video {}", "no camera video"),
    "no_face_detected": ("Their face was out of view {}", "out of view"),
    "calibrating": (
        "Their expressions weren't visible yet {}, as the camera had just started",
        "camera just started",
    ),
    "excessive_occlusion": ("Their face was covered {}", "face covered"),
    "non_frontal_pose": ("They weren't facing the camera {}", "not facing the camera"),
    "other": ("You couldn't make out their expressions {}", "not seen clearly"),
}
_MARKS = {"most": " most of the time", "none": "", "brief": " for a brief moment"}
# Movement and interpretation names the live API returned that this version doesn't know, warned about once.
_warned_unknown: set[tuple[str, str]] = set()
_NOTHING = "There were no notable facial expressions on their face."
# A turn with no camera video at all.
NO_VIDEO_TURN = "There was no camera video this turn."

BOT = "bot"
PAUSE = "pause"
USER = "user"
_LABELS = {BOT: "While you spoke", PAUSE: "During the pause", USER: "While the user spoke"}


@dataclass(frozen=True)
class Part:
    """A stretch of the turn, told under a label of its own.

    Parameters:
        kind: ``BOT``, ``PAUSE``, or ``USER``.
        start: When it began, in seconds on the results' clock.
        end: When it ended.
        interrupted: For ``BOT``, whether the user cut the bot off.
    """

    kind: str
    start: float
    end: float
    interrupted: bool = False


@dataclass(frozen=True)
class _Told:
    sentences: list[str]
    has_expressions: bool  # movements, interpretations, or the overall direction
    no_video_throughout: bool


def describe_turn(results: list[tuple[float, dict]], parts: list[Part]) -> str:
    """What the user's face showed in each part of a turn.

    Args:
        results: ``(at, faces)`` of each result, in time order: when it arrived and its faces, each a frame
            object of the video result JSON. The first face is read: sessions track a single face.
        parts: The turn's parts, in order.

    Returns:
        One line per part, or a single line when there is no video, or nothing notable, all turn.
    """
    lines, told = [], []
    for part in parts:
        each = _describe_part(results, part.start, part.end)
        told.append(each)
        if part.end - part.start < MIN_PART_S and each.sentences == [_NOTHING]:
            continue
        seconds = max(1, round(part.end - part.start))
        label = f"{_LABELS[part.kind]} ({seconds} s{', until interrupted' if part.interrupted else ''}):"
        lines.append(f"{label} {' '.join(each.sentences)}")
    if all(each.no_video_throughout for each in told):
        return NO_VIDEO_TURN
    if all(each.sentences == [_NOTHING] for each in told):
        return "No notable facial expressions on their face this turn."
    return "\n".join(lines)


def _describe_part(results: list[tuple[float, dict]], start: float, end: float) -> _Told:
    length = end - start
    slots, no_video = _slots(results, start, end)
    unseen: dict[str, float] = {_NO_VIDEO: no_video} if no_video > 0 else {}
    readable: list[
        tuple[float, dict]
    ] = []  # (seconds, face) of the results whose expressions could be read
    moves: dict[str, dict] = {}
    away = 0.0
    for seconds, faces in slots:
        reason, face = _reading(faces)
        if reason:
            unseen[reason] = unseen.get(reason, 0.0) + seconds
        else:
            readable.append((seconds, face))
        if _looking_away(face):
            away += seconds
        for movement, strength in _movements(face):
            move = moves.setdefault(movement, {"seconds": 0.0, "grade": None, "qualifiers": {}})
            move["seconds"] += seconds
            if strength in _QUALIFIERS:
                move["qualifiers"][strength] = move["qualifiers"].get(strength, 0.0) + seconds
            elif strength in _GRADES and (
                move["grade"] is None or _GRADES[strength] > _GRADES[move["grade"]]
            ):
                move["grade"] = strength

    sentences = []
    if movements := [
        (_movement_phrase(name, move), _mark(move["seconds"], length))
        for name, move in sorted(moves.items(), key=lambda item: -item[1]["seconds"])[:MAX_ITEMS]
    ]:
        sentences.append(_clauses(movements) + ".")
    if interpretations := _interpretations(readable, length):
        sentences.append(_clauses(interpretations, "looked ") + ".")
    if direction := _direction(readable):
        sentences.append(f"Overall their expression was {direction}.")
    has_expressions = bool(sentences)

    unseen_s = sum(unseen.values())
    throughout = length > 0 and unseen_s >= THROUGHOUT_SHARE * length
    told_unseen = length > 0 and unseen_s >= UNSEEN_SHARE * length
    if told_unseen:
        sentences.append(_unseen_sentence(unseen, unseen_s, length, throughout))
    if not has_expressions and not throughout:
        sentences.append(
            "Otherwise, there were no notable facial expressions on their face."
            if told_unseen
            else _NOTHING
        )
    if length > 0 and away >= UNSEEN_SHARE * length:
        sentences.append(f"They looked away for {_percent(away, length)} of it.")
    return _Told(sentences, has_expressions, throughout and set(unseen) == {_NO_VIDEO})


def _slots(
    results: list[tuple[float, dict]], start: float, end: float
) -> tuple[list[tuple[float, dict]], float]:
    """The results in [start, end), with the time each covers, and the time in [start, end) none covers.

    Each result stands for the time up to the end. A result belongs to the part it arrived in: the
    sliver of the previous part's last result reaching into this one counts as video, not as what this
    one showed.
    """
    slots, covered = [], 0.0
    for index, (at, faces) in enumerate(results):
        until = at + SLOT_MAX_S
        if index + 1 < len(results):
            until = min(until, results[index + 1][0])
        seconds = min(until, end) - max(at, start)
        if seconds <= 0:
            continue
        covered += seconds
        if at >= start:
            slots.append((seconds, faces))
    return slots, max(0.0, end - start - covered)


def _reading(faces: dict) -> tuple[str | None, dict | None]:
    """Why the result's expressions can't be read (None when they can), and its face."""
    face = next(iter(faces.values()), None)
    if face is None:
        return "no_face_detected", None
    analysis = face.get("expression_analysis") or {}
    interpretation = (analysis.get("results") or {}).get("facial_interpretation") or {}
    # Occlusion leaves the movements but not the interpretations: either status can say why.
    for status in (analysis.get("status") or {}, interpretation.get("status") or {}):
        if not status.get("available", False):
            reason = status.get("reason")
            return (reason if reason in _REASONS else "other"), face
    return None, face


def _results(face: dict | None) -> dict:
    return ((face or {}).get("expression_analysis") or {}).get("results") or {}


def _movements(face: dict | None):
    for reading in (_results(face).get("facial_movement") or {}).values():
        if reading.get("movement") not in (None, "none"):
            yield reading["movement"], reading.get("strength")


def _available(section: dict | None) -> dict:
    section = section or {}
    return (section.get("results") or {}) if (section.get("status") or {}).get("available") else {}


def _looking_away(face: dict | None) -> bool:
    return bool(_available((face or {}).get("gaze")).get("looking_away"))


def _movement_phrase(name: str, move: dict) -> str:
    qualifier, seconds = max(
        move["qualifiers"].items(), key=lambda item: item[1], default=(None, 0.0)
    )
    if qualifier and seconds >= QUALIFIER_SHARE * move["seconds"] and (name, qualifier) in _VERBS:
        return _VERBS[(name, qualifier)]
    slight = move["grade"] == "slight"  # strong isn't told apart from clear
    if name not in _VERBS:
        _warn_unknown("movement", name)
        return f"showed {'slight ' if slight else ''}{_words(name)}"
    return f"slightly {_VERBS[name]}" if slight else _VERBS[name]


def _words(name: str) -> str:
    return name.replace("_", " ")


def _warn_unknown(kind: str, name: str) -> None:
    if (kind, name) not in _warned_unknown:
        _warned_unknown.add((kind, name))
        logger.warning(
            f"The EmotiSense live API returned a facial {kind} this version of pipecat-emotisense doesn't know, "
            f"{name!r}: it is told to the LLM as is. Upgrade pipecat-emotisense to have it told properly."
        )


def _in_runs(flags: list[bool]) -> list[bool]:
    """Which flags are set within a run of at least RUN_MIN_RESULTS set flags in a row."""
    kept, index = [False] * len(flags), 0
    while index < len(flags):
        end = index
        while end < len(flags) and flags[end]:
            end += 1
        if end - index >= RUN_MIN_RESULTS:
            kept[index:end] = [True] * (end - index)
        index = max(end, index + 1)
    return kept


def _interpretations(readable: list[tuple[float, dict]], length: float) -> list[tuple[str, str]]:
    scores = [_available(_results(face).get("facial_interpretation")) for _, face in readable]
    # The labels this version knows, then any others the results scored, so that a new one is still told.
    unknown = sorted(
        {
            label
            for score in scores
            for label, value in score.items()
            if label not in _ADJECTIVES and _is_score(value)
        }
    )
    found = []
    for label in [*_ADJECTIVES, *unknown]:
        kept = _in_runs([_score(score, label) >= INTERPRETATION_MIN for score in scores])
        seconds = sum(each for (each, _), keep in zip(readable, kept, strict=True) if keep)
        if seconds:
            peak = max(
                _score(score, label) for score, keep in zip(scores, kept, strict=True) if keep
            )
            if label in _ADJECTIVES:
                phrase = f"looked {_ADJECTIVES[label]}"
            else:
                _warn_unknown("interpretation", label)
                phrase = f"showed signs of {_words(label)}"
            found.append((round(seconds, 1), peak, phrase))
    found.sort(key=lambda item: (-item[0], -item[1]))
    return [
        (f"{phrase} ({peak:.2f})", _mark(seconds, length))
        for seconds, peak, phrase in found[:MAX_ITEMS]
    ]


def _is_score(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _score(score: dict, label: str) -> float:
    value = score.get(label)
    return value if _is_score(value) else 0.0


def _held_peak(values: list[float]) -> float:
    """The highest value held for RUN_MIN_RESULTS results in a row."""
    n = RUN_MIN_RESULTS
    return max((min(values[i : i + n]) for i in range(len(values) - n + 1)), default=0.0)


def _direction(readable: list[tuple[float, dict]]) -> str | None:
    values = [
        _available(_results(face).get("facial_expression_characteristics")) for _, face in readable
    ]
    negativity = _held_peak([value.get("negativity") or 0.0 for value in values])
    positivity = _held_peak([value.get("positivity") or 0.0 for value in values])
    if negativity >= DIRECTION_ON and positivity <= DIRECTION_OFF:
        return "negative"
    if positivity >= DIRECTION_ON and negativity <= DIRECTION_OFF:
        return "positive"
    return None


def _mark(seconds: float, length: float) -> str:
    if seconds <= BRIEF_S:
        return "brief"
    if seconds > MOST_SHARE * length and seconds >= MOST_MIN_S:
        return "most"
    return "none"


def _join(items: list[str]) -> str:
    if len(items) < 3:
        return " and ".join(items)
    return f"{', '.join(items[:-1])}, and {items[-1]}"  # with the Oxford comma


def _clauses(phrases: list[tuple[str, str]], shared: str = "") -> str:
    """One clause per duration mark, "most of the time" first, the clauses split by semicolons.

    Each clause is led by "they", with the mark at its end. The phrases of a clause that start with
    ``shared`` come first, with it said once.
    """
    groups = []
    for key, suffix in _MARKS.items():
        items = [phrase for phrase, mark in phrases if mark == key]
        if not items:
            continue
        if shared:
            alike = [item.removeprefix(shared) for item in items if item.startswith(shared)]
            items = ([shared + _join(alike)] if alike else []) + [
                item for item in items if not item.startswith(shared)
            ]
        groups.append(f"they {_join(items)}{suffix}")
    text = "; ".join(groups)
    return text[0].upper() + text[1:]


def _percent(seconds: float, length: float) -> str:
    return f"{round(100 * seconds / length)}%"


def _unseen_sentence(
    unseen: dict[str, float], unseen_s: float, length: float, throughout: bool
) -> str:
    # Whether to tell it is decided on every reason; the small ones are left out of what is told.
    told = (
        unseen
        if throughout
        else {reason: s for reason, s in unseen.items() if s >= MIN_REASON_SHARE * length}
    )
    if not told:
        return f"You couldn't make out their expressions for {_percent(unseen_s, length)} of it, for various reasons."
    span = "throughout" if throughout else f"for {_percent(sum(told.values()), length)} of it"
    if len(told) == 1:
        return _REASONS[next(iter(told))][0].format(span) + "."
    listed = ", ".join(
        f"{_REASONS[reason][1]} for {_percent(s, length)}"
        for reason, s in sorted(told.items(), key=lambda item: -item[1])
    )
    return f"You couldn't make out their expressions {span} ({listed})."


class FaceTimeline:
    """The results and the speaking of one turn, told as what the user's face showed in each part.

    Fed as frames arrive: results, and when the bot and the user start and stop speaking, each with the
    time on one clock. :meth:`describe` is called when the turn ends, and starts the next one.
    """

    def __init__(self, max_age_s: float = MAX_AGE_S):
        """Start with no results.

        Args:
            max_age_s: The oldest result a turn covers, in seconds before its end.
        """
        self._max_age_s = max_age_s
        self._results: list[tuple[float, dict]] = []
        self._events: list[tuple[float, str, bool]] = []  # (at, BOT or USER, started)
        self._turn_start: float | None = None
        self._bot_speaking_at_turn_start = False
        self._bot_speaking = False
        self._user_speaking = False
        # The last turn told, as it was before describe() started the next one, so reopen() can carry on with
        # it: (when it ended, its start, whether the bot was speaking then, its results, its events).
        self._last_turn: tuple | None = None

    def add(self, faces: dict, at: float) -> None:
        """Add one video frame's result.

        Args:
            faces: The result's faces, each a frame object of the video result JSON.
            at: When the result arrived.
        """
        self._start(at)
        self._results.append((at, faces))
        while at - self._results[0][0] > self._max_age_s:
            self._results.pop(0)

    def bot_speaking(self, speaking: bool, at: float) -> None:
        """Note the bot starting or stopping speaking."""
        self._start(at)
        if speaking != self._bot_speaking:
            self._bot_speaking = speaking
            self._events.append((at, BOT, speaking))

    def user_speaking(self, speaking: bool, at: float) -> None:
        """Note the user starting or stopping speaking."""
        self._start(at)
        if speaking != self._user_speaking:
            self._user_speaking = speaking
            self._events.append((at, USER, speaking))

    def parts(self, now: float) -> list[Part]:
        """The parts of the turn ending now."""
        start = max(
            self._turn_start if self._turn_start is not None else now, now - self._max_age_s
        )
        # The events are in the order they came, which on a tie (the bot cut off as the user starts) the time can't tell.
        first = next(
            (
                i
                for i, (at, who, on) in enumerate(self._events)
                if who == USER and on and at >= start
            ),
            None,
        )
        if first is not None:
            user_start, before = self._events[first][0], self._events[:first]
        else:  # a turn the user's speaking wasn't seen for: theirs from the last change
            user_start = max(
                [start] + [at for at, who, on in self._events if who == BOT and not on]
            )
            before = [event for event in self._events if event[0] <= user_start]
        bot_spoke, bot_on, bot_stop = False, self._bot_at(start), None
        for at, who, on in before:
            if who != BOT:
                continue
            bot_on = on
            if at >= start:
                bot_spoke = bot_spoke or on
                bot_stop = None if on else at
        bot_spoke = bot_spoke or self._bot_at(start)
        parts = []
        if bot_spoke:
            interrupted = bot_on  # still speaking when the user began
            bot_end = user_start if interrupted or bot_stop is None else bot_stop
            parts.append(Part(BOT, start, bot_end, interrupted))
            if bot_end < user_start:
                parts.append(Part(PAUSE, bot_end, user_start))
        parts.append(Part(USER, user_start, max(user_start, now)))
        return parts

    def describe(self, now: float) -> str:
        """What the user's face showed in each part of the turn ending now; then the next turn starts.

        Args:
            now: When the turn ended, on the clock the results and the speaking were given.
        """
        results = [r for r in self._results if r[0] <= now]
        text = describe_turn(results, self.parts(now))
        self._last_turn = (
            now,
            self._turn_start,
            self._bot_speaking_at_turn_start,
            results,
            [event for event in self._events if event[0] <= now],
        )
        self._turn_start = now
        self._bot_speaking_at_turn_start = self._bot_speaking
        self._results = [
            r for r in self._results if r[0] > now - SLOT_MAX_S
        ]  # the last may reach into the next turn
        self._events = [(at, who, on) for at, who, on in self._events if at > now]
        return text

    def reopen(self) -> bool:
        """Make the last turn told, and what came since, one turn again, to be described from its start.

        For a turn that wasn't over after all: the user spoke on before the bot answered it.

        The turn's parts are told by what happened up to the user first speaking in it, so the bot starting
        to answer later, and being cut off before a word, doesn't make a part of its own.

        Returns:
            Whether there was a turn to reopen.
        """
        if self._last_turn is None:
            return False
        ended, start, bot_speaking, results, events = self._last_turn
        self._last_turn = None
        self._turn_start = start
        self._bot_speaking_at_turn_start = bot_speaking
        # What came since holds the last few results before the end too (see describe): those are already in.
        self._results = results + [r for r in self._results if r[0] > ended]
        self._events = events + [event for event in self._events if event[0] > ended]
        return True

    def _start(self, at: float) -> None:
        if self._turn_start is None:
            self._turn_start = at

    def _bot_at(self, at: float) -> bool:
        """Whether the bot was speaking at that time, by the events before it."""
        speaking = self._bot_speaking_at_turn_start
        for when, who, on in self._events:
            if who == BOT and when < at:
                speaking = on
        return speaking
