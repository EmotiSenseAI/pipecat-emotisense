#
# Copyright (c) 2026, EmotiSense AI, Inc.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The LLM extension that tells the LLM what the user's face showed, in each user message."""

import time
from collections.abc import Sequence

from loguru import logger
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    LLMContextFrame,
    LLMContextUserTurnFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.base_llm_extension import BaseLLMExtension

# Pipecat's expressive conversation is alpha and may change within 1.x: without it, the rest still works.
try:
    from pipecat.frames.frames import PerceptionMetadataFrame
except ImportError:
    PerceptionMetadataFrame = None
try:
    from pipecat.expressive.perception import format_perception, merge_perception
except ImportError:
    format_perception = merge_perception = None

from pipecat_emotisense.frames import EmotiSenseResultFrame, EmotiSenseStatusFrame
from pipecat_emotisense.perception import MAX_AGE_S, NO_VIDEO_TURN, FaceTimeline

FACE_TAG = "user_face"
SPEECH_TAG = "user_speech"
# A turn with no results while EmotiSenseLiveService wasn't working: not the camera's doing. What the
# user can make of it, not the service's reason, which is for the developer and goes to the log.
# It says nothing about their camera: with face reading down, nothing tells whether it is on.
STOPPED_TURN = (
    "You couldn't see their face this turn: face reading stopped working because of a problem on the app's "
    "side, so you can't tell whether their camera is on."
)
UNAVAILABLE_TURN = (
    "You couldn't see their face this turn: face reading was briefly unavailable because of a problem on the "
    "app's side, so you can't tell whether their camera is on. It should come back on its own."
)

# The core of the instruction: what the user's messages hold, as the extension writes them. Always included.
_TAGS = (
    "You can see the user's face through their camera, continuously throughout the conversation. Each user "
    "message has two parts: <user_face>, what you saw of their face, and <user_speech>, what they said. These "
    "tags appear ONLY in the user's messages, never in yours: don't write them."
)
_FORMAT = (
    "<user_face> describes what you saw of their facial expressions in up to three parts: while you spoke "
    "(during your last message), during the pause that followed, and while the user spoke. Some descriptions "
    "give an emotion or state of mind their face suggested, with a number in parentheses: how strongly their "
    "face showed it, on a scale from 0 to 1, at its strongest."
)


class FaceInstructions:
    """The parts of the system instruction that :class:`EmotiSenseFaceExtension` adds, by default.

    Each is the default of the extension's argument of the same name, in lower case: pass your own text
    to replace it, or None to leave it out. The core, what ``<user_face>`` and ``<user_speech>`` are and
    how a turn's face is described, is always included, since the extension writes the messages it
    describes.

    Attributes:
        READING: How to take what the face showed: as possible interpretations, weighed against the
            conversation, and as something seen, not heard.
        RESPONDING: When and how to let a reply show what the face told: together with the user's
            words, also after they've asked how it sees them or said it misread them, until they ask it
            not to mention their face.
        RESPONDING_QUIET: A preset for ``responding``: the face shapes the reply, its tone and what it
            asks, but isn't mentioned unless the user asks about it. For apps where remarks on the
            user's face would be unwelcome, such as customer service.
        DISCLOSURE: What not to say unless asked: caveats about the reading, promises about its use,
            anything about privacy; and never that it has stopped reading their face, which it can't.
        DEPLOYMENT: What it doesn't know about your app: what happens to the video, who else can see
            it, whether the face reading can be turned off; and that turning the camera off stops it.
            Replace it with what's true of your app.
        RCS: Where an RCS reading of the user's speech is, added only with Pipecat's expressive
            conversation and a processor reading the user's speech.
    """

    READING = (
        "These are possible interpretations of what their face showed: take each in light of the conversation. "
        "When you talk about it, talk about it as what you SAW, not as something you "
        "HEARD."
    )
    RESPONDING = (
        "Read their face together with their words, and reply to what the two tell you together, as you would in "
        "a conversation in person. When their face tells you something their words don't, let your reply show "
        "it, as anyone who noticed would, while still answering what they said. Keep doing so after they've asked "
        "how you see them or told you that you misread them: drop that point, but keep responding to what their "
        "face shows after. Stop only if they ask you not to mention their face: then don't mention it for the rest "
        "of the conversation, whatever it shows, unless they ask about it again."
    )
    RESPONDING_QUIET = (
        "Read their face together with their words, but don't mention it unless they ask about it: let what it "
        "tells you shape your reply instead, its tone, what you ask, and how much you say, as a tactful person "
        "would, while answering what they said. When they ask what you see, tell them plainly."
    )
    DISCLOSURE = (
        "What not to say, unless they ask: caveats about how reliable your reading is, promises about how you'll "
        "use it, anything about privacy. Never say you've stopped reading their face: you can stop mentioning it, "
        "not stop seeing it."
    )
    DEPLOYMENT = (
        "You don't know what happens to their video, who else can see it, or whether the face reading can be "
        "turned off: if they ask, say you don't know, and don't guess. Turning off their camera does stop it."
    )
    RCS = (
        "When there is an RCS reading, it comes at the start of <user_speech>: it is about their speech, as "
        "<user_face> is about their face. The two can tell different things: weigh them together with what "
        "they said."
    )


def compose_instruction(
    *,
    reading: str | None = FaceInstructions.READING,
    responding: str | None = FaceInstructions.RESPONDING,
    disclosure: str | None = FaceInstructions.DISCLOSURE,
    deployment: str | None = FaceInstructions.DEPLOYMENT,
    rcs: str | None = None,
    guidance: Sequence[str] = (),
) -> str:
    """Join the core of the instruction with the parts given, as :class:`EmotiSenseFaceExtension` does.

    Args:
        reading: How to take what the face showed, or None.
        responding: When and how to let a reply show it, or None.
        disclosure: What not to say unless asked, or None.
        deployment: What's known of the app's handling of the video, or None.
        rcs: Where an RCS reading is, or None.
        guidance: Lines of the developer's own, after everything else, so they can refine it.

    Returns:
        The instruction.
    """
    # What the messages hold and how to read them first, then what to do with it.
    parts = [_TAGS, f"{_FORMAT} {reading}" if reading else _FORMAT, responding]
    parts.append(" ".join(part for part in (disclosure, deployment) if part))
    parts.append(rcs)
    parts.append("\n".join(line for line in guidance if line))
    return "\n\n".join(part for part in parts if part)


# The instruction the extension adds by default, and the part added with an RCS reading.
INSTRUCTION = compose_instruction()
RCS_INSTRUCTION = FaceInstructions.RCS


class EmotiSenseFaceExtension(BaseLLMExtension):
    """Tells the LLM what the user's face showed, in each user message.

    Attach it to the LLM service, with :class:`~pipecat_emotisense.EmotiSenseLiveService` earlier in the
    pipeline::

        llm = OpenAILLMService(..., settings=OpenAILLMService.Settings(
            ..., extensions=[EmotiSenseFaceExtension()]))

    It reads the service's result and status frames, and when the bot and the user start and stop speaking. When the
    user's turn ends, before the LLM runs on it, it rewrites that turn's user message as two parts:
    ``<user_face>``, what their face showed while the bot spoke, in the pause after, and while they spoke,
    and ``<user_speech>``, what they said. It adds to the system instruction how to read them, and, with
    Pipecat's expressive conversation reading the user's speech, where that reading now is.

    When the user speaks on after their turn was taken as over, before the bot answers, their next message
    joins the last one: one message for the turn, with what their face showed from its start.

    The instruction it adds is in parts (:class:`FaceInstructions`), each of which you can replace with
    your own text or leave out, and you can add lines of your own after them::

        EmotiSenseFaceExtension(
            deployment=(
                "The user's camera video is sent to the EmotiSense API for facial "
                "expression analysis. Users can stop sending video by turning off "
                "their camera."
            ),
            responding=FaceInstructions.RESPONDING_QUIET,  # mention the face only when asked
        )

    Speculative inference (an eager end of turn) isn't supported: the LLM's speculative runs get no face,
    and a confirmed speculation keeps the user's message as it was.
    """

    def __init__(
        self,
        *,
        max_age_s: float = MAX_AGE_S,
        reading: str | None = FaceInstructions.READING,
        responding: str | None = FaceInstructions.RESPONDING,
        disclosure: str | None = FaceInstructions.DISCLOSURE,
        deployment: str | None = FaceInstructions.DEPLOYMENT,
        rcs: str | None = FaceInstructions.RCS,
        guidance: Sequence[str] = (),
        **kwargs,
    ):
        """Initialize the extension.

        Args:
            max_age_s: The oldest result a turn covers, in seconds before its end: a fallback for a turn
                that runs for minutes.
            reading: How the LLM is to take what the face showed, or None to leave it out.
            responding: When and how to let a reply show what the face told, or None.
            disclosure: What not to say unless asked, or None.
            deployment: What the LLM knows of your app's handling of the video, or None. The default says
                it doesn't know: replace it with what's true of your app.
            rcs: Where an RCS reading of the user's speech is, added only when there is one, or None.
            guidance: Lines of your own, added after the rest of the instruction, so they can refine it.
            **kwargs: Additional arguments passed to the parent class.
        """
        super().__init__(**kwargs)
        if isinstance(guidance, str):
            raise TypeError("guidance is a list of lines, not a string")
        self._parts = dict(
            reading=reading, responding=responding, disclosure=disclosure, deployment=deployment
        )
        self._rcs = rcs
        self._guidance = tuple(guidance)
        self._timeline = FaceTimeline(max_age_s)
        self._expressive = False
        self._perception = False
        self._results_seen = False
        self._not_working: str | None = (
            None  # why EmotiSenseLiveService isn't working, while it isn't
        )
        self._stopped = False  # whether it stopped for good
        self._warned_no_results = False
        self._warned_speculation = False
        self._speculating = False  # a speculative run since the last run on a whole turn
        self._user_stopped_at: float | None = None
        self._bot_speaking = False
        # The user message last written, and what the user said in it, to merge a turn that wasn't over.
        self._written: dict | None = None
        self._written_speech = ""
        # Each part of it as the user aggregator wrote it, (text, RCS reading or None), when known: so a
        # merged turn gets one reading at its head, as the turn's readings merge in Pipecat.
        self._written_parts: list[tuple[str, list | None]] = []
        self._said: tuple[str, list | None] | None = None  # the part the aggregator last wrote

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the extension, as the LLM service is set up.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        self._expressive = getattr(setup, "enable_expressive_conversation", False)

    @property
    def system_instruction(self) -> str:
        """How to read the user's face, where an RCS reading is when there is one, and the developer's lines."""
        rcs = self._rcs if self._expressive and self._perception else None
        return compose_instruction(**self._parts, rcs=rcs, guidance=self._guidance)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Follow the results and the speaking, and rewrite each turn's user message before the LLM runs.

        Args:
            frame: The frame.
            direction: The direction of frame processing.
        """
        now = time.monotonic()
        if isinstance(frame, EmotiSenseResultFrame):
            self._results_seen = True
            self._timeline.add(frame.faces, now)
        elif isinstance(frame, EmotiSenseStatusFrame):
            self._not_working = None if frame.working else (frame.detail or "no reason given")
            self._stopped = not frame.working and frame.permanent
        elif isinstance(frame, (BotStartedSpeakingFrame, BotStoppedSpeakingFrame)):
            started = isinstance(frame, BotStartedSpeakingFrame)
            self._bot_speaking = started
            if started and self._speculating:
                # The bot speaks with no run on the whole turn: a speculation was confirmed, and its turn
                # ended when the user stopped. The next turn starts there, though this one went untold.
                self._speculating = False
                self._timeline.describe(
                    self._user_stopped_at if self._user_stopped_at is not None else now
                )
            self._timeline.bot_speaking(started, now)
        elif isinstance(frame, (UserStartedSpeakingFrame, UserStoppedSpeakingFrame)):
            started = isinstance(frame, UserStartedSpeakingFrame)
            if not started:
                self._user_stopped_at = now
            self._timeline.user_speaking(started, now)
        elif isinstance(frame, LLMContextUserTurnFrame) and not frame.speculation:
            self._said = (frame.text, getattr(frame, "perception", None))
        elif PerceptionMetadataFrame is not None and isinstance(frame, PerceptionMetadataFrame):
            # The service composes its instruction again after this, so the RCS part is there from now on.
            self._perception = True
        elif isinstance(frame, LLMContextFrame) and direction == FrameDirection.DOWNSTREAM:
            if frame.speculation:
                self._speculating = True
                if not self._warned_speculation:
                    self._warned_speculation = True
                    logger.warning(
                        f"{self}: speculative inference isn't supported; those runs get no face"
                    )
                return
            self._speculating = False  # withdrawn, or replaced by this run
            self._rewrite(frame, now)

    def _rewrite(self, frame: LLMContextFrame, now: float) -> None:
        messages = frame.context.messages
        # The turn's user message: the last one, though something may have been added after it.
        index = next(
            (
                i
                for i in range(len(messages) - 1, -1, -1)
                if isinstance(messages[i], dict) and messages[i].get("role") == "user"
            ),
            None,
        )
        if index is None:
            return  # a run with no user message yet, such as the greeting
        content = messages[index].get("content")
        if not isinstance(content, str) or content.startswith(f"<{FACE_TAG}>"):
            return  # not text, or rewritten already: a later run in the same turn, or after a tool call
        if not self._results_seen and not self._warned_no_results:
            self._warned_no_results = True
            if self._not_working:
                logger.warning(
                    f"{self}: no EmotiSense results so far: face reading isn't working: {self._not_working}"
                )
            else:
                logger.warning(
                    f"{self}: no EmotiSense results so far: is EmotiSenseLiveService in the pipeline before the "
                    "LLM, and the camera on?"
                )
        # The message right before this one is the last we wrote, with no answer between: the user spoke on
        # before the bot said a word, and their turn detection had ended the turn too soon. (Once the bot has
        # said something, an interruption writes it to the context, between the two.) It's one turn, so it
        # gets one message, its face told from the turn's start: else the LLM answers this part's face and
        # loses sight of the rest. Not while the bot is speaking, though: with interruptions off, the user can
        # speak over its answer, which reaches the context only once it has finished.
        part = self._said if self._said and _spoken(*self._said) == content else None
        self._said = None
        merging = (
            not self._bot_speaking
            and index > 0
            and self._written is not None
            and messages[index - 1] is self._written
            and self._timeline.reopen()
        )
        if merging:
            # One RCS reading for the turn, at its head, merged as Pipecat merges a turn's readings. Without
            # each part's reading, the parts are joined as they were written.
            parts = [*self._written_parts, part] if self._written_parts and part else []
            content = _spoken_turn(parts) if parts else f"{self._written_speech} {content}"
            del messages[index]
            index -= 1
        else:
            parts = [part] if part else []
        self._written_parts = parts
        face = self._timeline.describe(now)
        if self._not_working and face == NO_VIDEO_TURN:
            face = STOPPED_TURN if self._stopped else UNAVAILABLE_TURN
        logger.debug(
            f"{self}: the user's face this turn{' (merged with their last message)' if merging else ''}: {face}"
        )
        # A new message rather than a change to the old one, which a component before the LLM may still hold.
        self._written = {
            **messages[index],
            "content": f"<{FACE_TAG}>\n{face}\n</{FACE_TAG}>\n<{SPEECH_TAG}>{content}</{SPEECH_TAG}>",
        }
        self._written_speech = content
        messages[index] = self._written


def _spoken(text: str, perception: list | None) -> str | None:
    """A part of the user's turn as the user aggregator writes it: its RCS reading, if any, then the text.

    None for a part with a reading when Pipecat's formatter is gone (expressive conversation is alpha): it
    matches no message, so the part goes unknown and a merge joins the parts as they were written.
    """
    if not perception:
        return text
    return f"{format_perception(perception)} {text}" if format_perception else None


def _spoken_turn(parts: list[tuple[str, list | None]]) -> str | None:
    """The parts of a turn as one: their text joined, after one reading that keeps the higher of each signal."""
    reading = None
    for _, perception in parts:
        if perception:
            reading = merge_perception(reading, perception)
    return _spoken(" ".join(text for text, _ in parts), reading)
