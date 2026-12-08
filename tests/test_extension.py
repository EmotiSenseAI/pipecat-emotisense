"""The extension: each turn's user message rewritten before the LLM runs, and the instruction it adds."""

import pytest
from conftest import face
from pipecat.expressive.perception import PerceptionCapabilities, PerceptionSignal, PerceptionTerm
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    LLMContextFrame,
    LLMContextUserTurnFrame,
    PerceptionMetadataFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMUserAggregator,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import LLMService
from pipecat.services.settings import LLMSettings
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.turns.user_start.vad_user_turn_start_strategy import VADUserTurnStartStrategy
from pipecat.turns.user_stop.speech_timeout_user_turn_stop_strategy import (
    SpeechTimeoutUserTurnStopStrategy,
)
from pipecat.turns.user_turn_strategies import UserTurnStrategies

from pipecat_emotisense import (
    EmotiSenseFaceExtension,
    EmotiSenseResultFrame,
    EmotiSenseStatusFrame,
    FaceInstructions,
)
from pipecat_emotisense import extension as extension_module
from pipecat_emotisense.extension import INSTRUCTION, RCS_INSTRUCTION

DOWN, UP = FrameDirection.DOWNSTREAM, FrameDirection.UPSTREAM
FURROW = {"eyebrows": ("furrowing_eyebrows", "clear")}


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(extension_module.time, "monotonic", clock)
    return clock


def _result(seq, each):
    return EmotiSenseResultFrame(analysis_id="an_1", seq=seq, timestamp=0.2, faces={"face_1": each})


async def _feed(extension, clock, events):
    """(at, frame or face) events: a face is pushed as a result frame."""
    seq = 0
    for at, item in events:
        clock.now = at
        if isinstance(item, Frame):
            direction = (
                UP if isinstance(item, (BotStartedSpeakingFrame, BotStoppedSpeakingFrame)) else DOWN
            )
            await extension.process_frame(item, direction)
        else:
            seq += 1
            await extension.process_frame(_result(seq, item), DOWN)


def _every(start, end, each, step=0.2):
    events, at = [], start
    while at < end - 1e-9:
        events.append((round(at, 6), each))
        at += step
    return events


async def test_the_turns_user_message_is_rewritten(clock):
    extension = EmotiSenseFaceExtension()
    await _feed(
        extension,
        clock,
        [
            (0.0, BotStartedSpeakingFrame()),
            *_every(0, 5, face({})),
            (5.0, BotStoppedSpeakingFrame()),
            *_every(5, 7, face({})),
            (7.0, UserStartedSpeakingFrame()),
            *_every(7, 10, face({"confusion": 0.6}, FURROW)),
            (10.0, UserStoppedSpeakingFrame()),
        ],
    )
    context = LLMContext(
        [
            {"role": "developer", "content": "Please introduce yourself."},
            {"role": "assistant", "content": "Hi!"},
            {"role": "user", "content": "What was that?"},
            {
                "role": "developer",
                "content": "<ui_state>...</ui_state>",
            },  # added after it, as UIState does
        ]
    )
    old = context.messages[2]
    clock.now = 10.4
    await extension.process_frame(LLMContextFrame(context=context), DOWN)
    assert context.messages[2]["content"] == (
        "<user_face>\n"
        "While you spoke (5 s): There were no notable facial expressions on their face.\n"
        "During the pause (2 s): There were no notable facial expressions on their face.\n"
        "While the user spoke (3 s): They furrowed their eyebrows most of the time. They looked confused (0.60) "
        "most of the time.\n"
        "</user_face>\n"
        "<user_speech>What was that?</user_speech>"
    )
    assert (
        old["content"] == "What was that?"
    )  # replaced, not changed: something before the LLM may hold it
    assert context.messages[3]["content"] == "<ui_state>...</ui_state>"

    # A second run in the same turn (a tool call's result, say) leaves it as it is.
    rewritten = context.messages[2]["content"]
    await extension.process_frame(LLMContextFrame(context=context), DOWN)
    assert context.messages[2]["content"] == rewritten


async def test_the_next_turn_starts_where_the_last_ended(clock):
    extension = EmotiSenseFaceExtension()
    context = LLMContext([{"role": "user", "content": "Hello."}])
    await _feed(
        extension,
        clock,
        [
            (0.0, UserStartedSpeakingFrame()),
            *_every(0, 2, face({}, FURROW)),
            (2.0, UserStoppedSpeakingFrame()),
        ],
    )
    clock.now = 2.0
    await extension.process_frame(LLMContextFrame(context=context), DOWN)
    # The bot replies and the user cuts it off.
    await _feed(
        extension,
        clock,
        [
            (2.5, BotStartedSpeakingFrame()),
            *_every(2, 6, face({})),
            (6.0, UserStartedSpeakingFrame()),
            (6.1, BotStoppedSpeakingFrame()),
            *_every(6, 8, face({})),
            (8.0, UserStoppedSpeakingFrame()),
        ],
    )
    context.add_messages(
        [{"role": "assistant", "content": "Hi, how"}, {"role": "user", "content": "Stop."}]
    )
    clock.now = 8.0
    await extension.process_frame(LLMContextFrame(context=context), DOWN)
    assert context.messages[-1]["content"] == (
        "<user_face>\nNo notable facial expressions on their face this turn.\n</user_face>\n<user_speech>Stop.</user_speech>"
    )


async def _split_turn(extension, clock):
    """A turn ended too soon: the bot spoke, then the user, and the LLM ran on what they had said so far."""
    context = LLMContext(
        [
            {"role": "assistant", "content": "Hi!"},
            {"role": "user", "content": "My friend booked me a surfing lesson."},
        ]
    )
    await _feed(
        extension,
        clock,
        [
            (0.0, BotStartedSpeakingFrame()),
            *_every(0, 4, face({})),
            (4.0, BotStoppedSpeakingFrame()),
            *_every(4, 5, face({})),
            (5.0, UserStartedSpeakingFrame()),
            *_every(5, 8, face({"confusion": 0.6}, FURROW)),
            (8.0, UserStoppedSpeakingFrame()),
        ],
    )
    clock.now = 8.0
    await extension.process_frame(LLMContextFrame(context=context), DOWN)
    return context


async def _speak_on(extension, clock, context, start, text):
    """The user speaks on for 2 s before the bot answers, and the LLM runs again."""
    await _feed(
        extension,
        clock,
        [
            (start, UserStartedSpeakingFrame()),
            *_every(start, start + 2, face({})),
            (start + 2, UserStoppedSpeakingFrame()),
        ],
    )
    context.add_message({"role": "user", "content": text})
    clock.now = start + 2
    await extension.process_frame(LLMContextFrame(context=context), DOWN)


async def test_a_turn_the_user_spoke_on_in_is_one_message(clock):
    extension = EmotiSenseFaceExtension()
    context = await _split_turn(extension, clock)
    await _speak_on(extension, clock, context, 8.6, "I've never surfed.")
    # One message for the turn, its face told from the turn's start, not just the part since the first run.
    assert [m["role"] for m in context.messages] == ["assistant", "user"]
    assert context.messages[1]["content"] == (
        "<user_face>\n"
        "While you spoke (4 s): There were no notable facial expressions on their face.\n"
        "During the pause (1 s): There were no notable facial expressions on their face.\n"
        "While the user spoke (6 s): They furrowed their eyebrows most of the time. They looked confused (0.60) "
        "most of the time.\n"
        "</user_face>\n"
        "<user_speech>My friend booked me a surfing lesson. I've never surfed.</user_speech>"
    )


async def test_a_turn_split_more_than_once_is_still_one_message(clock):
    extension = EmotiSenseFaceExtension()
    context = await _split_turn(extension, clock)
    await _speak_on(extension, clock, context, 8.6, "I've never surfed.")
    await _speak_on(extension, clock, context, 11.0, "Any tips?")
    assert [m["role"] for m in context.messages] == ["assistant", "user"]
    content = context.messages[1]["content"]
    assert content.startswith("<user_face>\nWhile you spoke (4 s):")
    assert content.endswith(
        "<user_speech>My friend booked me a surfing lesson. I've never surfed. Any tips?</user_speech>"
    )


async def test_a_bot_cut_off_before_a_word_didnt_answer(clock):
    extension = EmotiSenseFaceExtension()
    context = await _split_turn(extension, clock)
    # The bot starts answering and is cut off at once: none of its words reach the context.
    await _feed(
        extension, clock, [(8.6, BotStartedSpeakingFrame()), (8.62, BotStoppedSpeakingFrame())]
    )
    await _speak_on(extension, clock, context, 8.62, "I've never surfed.")
    assert [m["role"] for m in context.messages] == ["assistant", "user"]
    content = context.messages[1]["content"]
    # Still the turn's parts, without one for the start of an answer that never came.
    assert content.startswith(
        "<user_face>\nWhile you spoke (4 s): There were no notable facial expressions on their face.\n"
        "During the pause (1 s):"
    )
    assert content.count("While you spoke") == 1
    assert content.endswith(
        "<user_speech>My friend booked me a surfing lesson. I've never surfed.</user_speech>"
    )


async def test_a_turn_after_the_bot_said_something_is_its_own(clock):
    extension = EmotiSenseFaceExtension()
    context = await _split_turn(extension, clock)
    await _feed(
        extension, clock, [(8.6, BotStartedSpeakingFrame()), (9.4, BotStoppedSpeakingFrame())]
    )
    context.add_message({"role": "assistant", "content": "That sounds"})  # as far as it got
    await _speak_on(extension, clock, context, 9.4, "Wait.")
    assert [m["role"] for m in context.messages] == ["assistant", "user", "assistant", "user"]
    assert context.messages[1]["content"].endswith(
        "<user_speech>My friend booked me a surfing lesson.</user_speech>"
    )
    assert context.messages[3]["content"].endswith("<user_speech>Wait.</user_speech>")


async def test_speaking_over_the_bots_answer_is_a_turn_of_its_own(clock):
    extension = EmotiSenseFaceExtension()
    context = await _split_turn(extension, clock)
    # With interruptions off, the user speaks while the bot answers: its answer reaches the context
    # only once it has finished, after the user's message.
    await _feed(extension, clock, [(8.6, BotStartedSpeakingFrame())])
    await _speak_on(extension, clock, context, 9.0, "Sounds good.")
    assert [m["role"] for m in context.messages] == ["assistant", "user", "user"]
    assert context.messages[1]["content"].endswith(
        "<user_speech>My friend booked me a surfing lesson.</user_speech>"
    )
    # Told from where the last turn ended, not from its start.
    content = context.messages[2]["content"]
    assert "(4 s)" not in content
    assert content.endswith("<user_speech>Sounds good.</user_speech>")


def _tone(label, confidence):
    return [PerceptionSignal("tone", labels=[(label, confidence)])]


async def _say(extension, clock, context, start, text, written, perception):
    """The user speaks for 2 s, and the aggregator writes `written` for the `text` it heard."""
    await _feed(
        extension,
        clock,
        [(start, UserStartedSpeakingFrame()), (start + 2, UserStoppedSpeakingFrame())],
    )
    context.add_message({"role": "user", "content": written})
    turn = LLMContextUserTurnFrame(text=text, timestamp="", perception=perception)
    await extension.process_frame(turn, DOWN)
    clock.now = start + 2
    await extension.process_frame(LLMContextFrame(context=context), DOWN)


async def test_parts_it_cant_match_to_their_reading_are_joined_as_written(clock):
    extension = EmotiSenseFaceExtension()
    context = LLMContext()
    happy, fearful = _tone("happy", 0.7), _tone("fearful", 0.6)
    await _say(extension, clock, context, 0, "Hi.", "([tone happy=0.70]) Hi.", happy)
    # A processor before the LLM changed the second part: it no longer matches what was heard.
    edited = "([tone fearful=0.60]) I'm Sam (edited)."
    await _say(extension, clock, context, 2.5, "I'm Sam.", edited, fearful)
    assert [m["role"] for m in context.messages] == ["user"]
    assert context.messages[0]["content"].endswith(
        f"<user_speech>([tone happy=0.70]) Hi. {edited}</user_speech>"
    )


async def test_parts_it_matches_get_one_reading(clock):
    extension = EmotiSenseFaceExtension()
    context = LLMContext()
    happy, fearful = _tone("happy", 0.7), _tone("fearful", 0.6)
    await _say(extension, clock, context, 0, "Hi.", "([tone happy=0.70]) Hi.", happy)
    said = "I'm Sam."
    await _say(extension, clock, context, 2.5, said, f"([tone fearful=0.60]) {said}", fearful)
    assert context.messages[0]["content"].endswith(
        "<user_speech>([tone happy=0.70, fearful=0.60]) Hi. I'm Sam.</user_speech>"
    )


async def test_a_confirmed_speculation_after_a_split_turn_is_left_as_it_was(clock):
    extension = EmotiSenseFaceExtension()
    context = await _split_turn(extension, clock)
    # The user speaks on and the bot answers speculatively: the run is left alone, and once the
    # speculation is confirmed the aggregator writes the turn with no run of its own.
    await _feed(extension, clock, [(8.6, UserStartedSpeakingFrame())])
    provisional = LLMContext([*context.messages, {"role": "user", "content": "Is it hard?"}])
    clock.now = 9.5
    await extension.process_frame(LLMContextFrame(context=provisional, speculation=True), DOWN)
    await _feed(extension, clock, [(10.0, UserStoppedSpeakingFrame())])
    context.add_message({"role": "user", "content": "Is it hard?"})
    turn = LLMContextUserTurnFrame(text="Is it hard?", timestamp="")
    await extension.process_frame(turn, DOWN)
    # The bot starts the held answer and is cut off before a word; the user speaks on.
    await _feed(
        extension, clock, [(10.2, BotStartedSpeakingFrame()), (10.25, BotStoppedSpeakingFrame())]
    )
    await _speak_on(extension, clock, context, 10.25, "I can't swim.")
    # Only a message it wrote is merged into: the confirmed one stays, and this part is its own.
    assert [m["role"] for m in context.messages] == ["assistant", "user", "user", "user"]
    assert context.messages[2]["content"] == "Is it hard?"
    assert context.messages[3]["content"].endswith("<user_speech>I can't swim.</user_speech>")


async def test_runs_with_nothing_to_rewrite(clock):
    extension = EmotiSenseFaceExtension()
    greeting = LLMContext([{"role": "developer", "content": "Please introduce yourself."}])
    await extension.process_frame(LLMContextFrame(context=greeting), DOWN)
    assert greeting.messages == [{"role": "developer", "content": "Please introduce yourself."}]
    pictured = LLMContext([{"role": "user", "content": [{"type": "text", "text": "Look."}]}])
    await extension.process_frame(LLMContextFrame(context=pictured), DOWN)
    assert pictured.messages[0]["content"] == [{"type": "text", "text": "Look."}]


async def test_speculative_runs_are_left_alone(clock):
    extension = EmotiSenseFaceExtension()
    context = LLMContext([{"role": "user", "content": "Hello."}])
    await extension.process_frame(LLMContextFrame(context=context, speculation=True), DOWN)
    assert context.messages[0]["content"] == "Hello."


async def test_the_turn_after_a_confirmed_speculation_starts_where_it_ended(clock):
    extension = EmotiSenseFaceExtension()
    context = LLMContext([{"role": "user", "content": "Hello."}])
    await _feed(
        extension, clock, [(0.0, UserStartedSpeakingFrame()), *_every(0, 2, face({}, FURROW))]
    )
    clock.now = 1.5
    await extension.process_frame(LLMContextFrame(context=context, speculation=True), DOWN)
    # Confirmed: the user stops, and the bot speaks the speculative reply, with no other run.
    await _feed(
        extension,
        clock,
        [
            (2.0, UserStoppedSpeakingFrame()),
            (2.5, BotStartedSpeakingFrame()),
            *_every(2, 6, face({})),
            (6.0, BotStoppedSpeakingFrame()),
            *_every(6, 7, face({})),
            (7.0, UserStartedSpeakingFrame()),
            *_every(7, 10, face({}, FURROW)),
            (10.0, UserStoppedSpeakingFrame()),
        ],
    )
    context.add_messages(
        [{"role": "assistant", "content": "Hi!"}, {"role": "user", "content": "Bye."}]
    )
    clock.now = 10.0
    await extension.process_frame(LLMContextFrame(context=context), DOWN)
    assert context.messages[-1]["content"] == (
        "<user_face>\n"
        "While you spoke (4 s): There were no notable facial expressions on their face.\n"
        "During the pause (1 s): There were no notable facial expressions on their face.\n"
        "While the user spoke (3 s): They furrowed their eyebrows most of the time.\n"
        "</user_face>\n"
        "<user_speech>Bye.</user_speech>"
    )


async def test_a_withdrawn_speculation_leaves_the_turn_whole(clock):
    extension = EmotiSenseFaceExtension()
    context = LLMContext([{"role": "user", "content": "Hello, I mean"}])
    await _feed(
        extension, clock, [(0.0, UserStartedSpeakingFrame()), *_every(0, 4, face({}, FURROW))]
    )
    clock.now = 1.5
    await extension.process_frame(LLMContextFrame(context=context, speculation=True), DOWN)
    # The user goes on, so the speculative reply is dropped and the turn's end runs the LLM.
    await _feed(extension, clock, [(4.0, UserStoppedSpeakingFrame())])
    clock.now = 4.0
    await extension.process_frame(LLMContextFrame(context=context), DOWN)
    assert context.messages[0]["content"].startswith(
        "<user_face>\nWhile the user spoke (4 s): They furrowed their eyebrows most of the time.\n</user_face>"
    )
    await _feed(
        extension, clock, [(4.5, BotStartedSpeakingFrame())]
    )  # its reply: nothing to confirm


async def test_a_turn_while_face_reading_isnt_working(clock):
    extension = EmotiSenseFaceExtension()
    context = LLMContext([{"role": "user", "content": "Hello."}])
    down = EmotiSenseStatusFrame(working=False, detail="HTTP 401: Invalid API key", permanent=True)
    await _feed(
        extension,
        clock,
        [(0.0, down), (0.0, UserStartedSpeakingFrame()), (2.0, UserStoppedSpeakingFrame())],
    )
    clock.now = 2.0
    await extension.process_frame(LLMContextFrame(context=context), DOWN)
    assert context.messages[0]["content"].startswith(
        "<user_face>\nYou couldn't see their face this turn: face reading stopped working because of a problem on "
        "the app's side, so you can't tell whether their camera is on.\n</user_face>"
    )


async def test_a_turn_while_face_reading_is_briefly_unavailable(clock):
    extension = EmotiSenseFaceExtension()
    context = LLMContext([{"role": "user", "content": "Hello."}])
    down = EmotiSenseStatusFrame(working=False, detail="the live service is busy")
    await _feed(
        extension,
        clock,
        [(0.0, down), (0.0, UserStartedSpeakingFrame()), (2.0, UserStoppedSpeakingFrame())],
    )
    clock.now = 2.0
    await extension.process_frame(LLMContextFrame(context=context), DOWN)
    assert context.messages[0]["content"].startswith(
        "<user_face>\nYou couldn't see their face this turn: face reading was briefly unavailable because of a "
        "problem on the app's side, so you can't tell whether their camera is on. It should come back on its "
        "own.\n</user_face>"
    )
    # Working again, and still no video: that is the camera's doing.
    await _feed(
        extension,
        clock,
        [
            (2.5, EmotiSenseStatusFrame(working=True)),
            (3.0, UserStartedSpeakingFrame()),
            (4.0, UserStoppedSpeakingFrame()),
        ],
    )
    context.add_messages(
        [{"role": "assistant", "content": "Hi!"}, {"role": "user", "content": "Bye."}]
    )
    clock.now = 4.0
    await extension.process_frame(LLMContextFrame(context=context), DOWN)
    assert context.messages[-1]["content"].startswith(
        "<user_face>\nThere was no camera video this turn.\n</user_face>"
    )


async def test_no_video_at_all(clock):
    extension = EmotiSenseFaceExtension()
    await _feed(
        extension, clock, [(0.0, UserStartedSpeakingFrame()), (3.0, UserStoppedSpeakingFrame())]
    )
    context = LLMContext([{"role": "user", "content": "Hello."}])
    clock.now = 3.0
    await extension.process_frame(LLMContextFrame(context=context), DOWN)
    assert "There was no camera video this turn." in context.messages[0]["content"]


class FakeLLM(LLMService):
    """Records the context of each run, and answers nothing."""

    def __init__(self, extension):
        super().__init__(
            settings=LLMSettings(
                model="fake",
                system_instruction="Be brief.",
                temperature=None,
                max_tokens=None,
                top_p=None,
                top_k=None,
                frequency_penalty=None,
                presence_penalty=None,
                seed=None,
                filter_incomplete_user_turns=None,
                user_turn_completion_config=None,
                extensions=[extension],
            )
        )
        self.runs = []

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)  # the extensions see the frame in here
        if isinstance(frame, LLMContextFrame):
            self.runs.append([dict(m) for m in frame.context.messages])
            return
        await self.push_frame(frame, direction)


def _rcs():
    capabilities = PerceptionCapabilities([PerceptionTerm("tone", "How the voice sounds.")])
    return PerceptionMetadataFrame(service_name="tone", perception=capabilities)


async def test_the_instruction_and_the_rcs_part():
    llm = FakeLLM(EmotiSenseFaceExtension())
    assert llm._settings.system_instruction == f"Be brief.\n\n{INSTRUCTION}"

    # The RCS part comes once the pipeline has expressive conversation and something reads the user's speech.
    llm = FakeLLM(EmotiSenseFaceExtension())
    await run_test(
        llm,
        frames_to_send=[_rcs()],
        pipeline_params=PipelineParams(enable_expressive_conversation=True),
    )
    assert llm._settings.system_instruction.endswith(f"{INSTRUCTION}\n\n{RCS_INSTRUCTION}")

    llm = FakeLLM(EmotiSenseFaceExtension())
    await run_test(llm, frames_to_send=[_rcs(), SleepFrame(sleep=0.1)])
    assert RCS_INSTRUCTION not in llm._settings.system_instruction


def test_the_default_instruction_is_its_parts():
    assert INSTRUCTION == "\n\n".join(
        [
            extension_module._TAGS,
            f"{extension_module._FORMAT} {FaceInstructions.READING}",
            FaceInstructions.RESPONDING,
            f"{FaceInstructions.DISCLOSURE} {FaceInstructions.DEPLOYMENT}",
        ]
    )
    assert EmotiSenseFaceExtension().system_instruction == INSTRUCTION


def test_the_quiet_preset_replaces_responding():
    instruction = EmotiSenseFaceExtension(
        responding=FaceInstructions.RESPONDING_QUIET
    ).system_instruction
    assert FaceInstructions.RESPONDING_QUIET in instruction
    assert FaceInstructions.RESPONDING not in instruction
    assert instruction == INSTRUCTION.replace(
        FaceInstructions.RESPONDING, FaceInstructions.RESPONDING_QUIET
    )


def test_parts_replaced_and_left_out():
    instruction = EmotiSenseFaceExtension(
        deployment="Video is kept for 30 days.", responding=None
    ).system_instruction
    assert "Video is kept for 30 days." in instruction
    assert FaceInstructions.DEPLOYMENT not in instruction
    assert FaceInstructions.RESPONDING not in instruction
    assert f"{FaceInstructions.DISCLOSURE} Video is kept for 30 days." in instruction

    # The core stays whatever is left out.
    bare = EmotiSenseFaceExtension(reading=None, responding=None, disclosure=None, deployment=None)
    assert bare.system_instruction == f"{extension_module._TAGS}\n\n{extension_module._FORMAT}"


async def test_guidance_comes_last_after_the_rcs_part():
    lines = ["Only mention their face when they ask about it.", "Never mention privacy."]
    llm = FakeLLM(EmotiSenseFaceExtension(guidance=lines))
    assert llm._settings.system_instruction.endswith(f"{INSTRUCTION}\n\n{lines[0]}\n{lines[1]}")

    llm = FakeLLM(EmotiSenseFaceExtension(guidance=lines))
    await run_test(
        llm,
        frames_to_send=[_rcs()],
        pipeline_params=PipelineParams(enable_expressive_conversation=True),
    )
    assert llm._settings.system_instruction.endswith(f"{RCS_INSTRUCTION}\n\n{lines[0]}\n{lines[1]}")

    # The RCS part can be left out, or replaced, too.
    llm = FakeLLM(EmotiSenseFaceExtension(rcs=None))
    await run_test(
        llm,
        frames_to_send=[_rcs()],
        pipeline_params=PipelineParams(enable_expressive_conversation=True),
    )
    assert RCS_INSTRUCTION not in llm._settings.system_instruction


def test_guidance_must_be_lines():
    with pytest.raises(TypeError):
        EmotiSenseFaceExtension(guidance="Only mention their face when they ask about it.")


async def test_through_the_user_aggregator():
    llm = FakeLLM(EmotiSenseFaceExtension())
    user = LLMUserAggregator(
        LLMContext(),
        params=LLMUserAggregatorParams(
            user_turn_strategies=UserTurnStrategies(
                start=[VADUserTurnStartStrategy()],
                stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=0.3)],
            )
        ),
    )
    results = [_result(seq, face({"confusion": 0.6}, FURROW)) for seq in range(1, 11)]
    await run_test(
        Pipeline([user, llm]),
        frames_to_send=[
            VADUserStartedSpeakingFrame(),
            *[frame for result in results for frame in (result, SleepFrame(sleep=0.1))],
            TranscriptionFrame(text="Do you see me?", user_id="u", timestamp="now"),
            VADUserStoppedSpeakingFrame(),
            SleepFrame(sleep=0.6),
        ],
    )
    [run] = llm.runs
    content = run[-1]["content"]
    assert run[-1]["role"] == "user"
    assert content.startswith(
        "<user_face>\nWhile the user spoke (1 s): They furrowed their eyebrows"
    )
    assert content.endswith("<user_speech>Do you see me?</user_speech>")


async def test_through_the_user_aggregator_a_turn_ended_too_soon():
    llm = FakeLLM(EmotiSenseFaceExtension())
    context = LLMContext()
    user = LLMUserAggregator(
        context,
        params=LLMUserAggregatorParams(
            user_turn_strategies=UserTurnStrategies(
                start=[VADUserTurnStartStrategy()],
                stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=0.3)],
            )
        ),
    )
    results = [_result(seq, face({"confusion": 0.6}, FURROW)) for seq in range(1, 11)]
    await run_test(
        Pipeline([user, llm]),
        frames_to_send=[
            VADUserStartedSpeakingFrame(),
            *[frame for result in results for frame in (result, SleepFrame(sleep=0.1))],
            TranscriptionFrame(text="My friend booked me a lesson.", user_id="u", timestamp="now"),
            VADUserStoppedSpeakingFrame(),
            SleepFrame(sleep=0.6),  # the turn ends and the LLM runs
            VADUserStartedSpeakingFrame(),  # before the bot answers
            TranscriptionFrame(text="I've never surfed.", user_id="u", timestamp="now"),
            VADUserStoppedSpeakingFrame(),
            SleepFrame(sleep=0.6),
        ],
    )
    first, second = llm.runs
    assert [m["role"] for m in second] == ["user"]
    assert second[0]["content"].startswith(
        "<user_face>\nWhile the user spoke (2 s): They furrowed their eyebrows"
    )
    assert second[0]["content"].endswith(
        "<user_speech>My friend booked me a lesson. I've never surfed.</user_speech>"
    )
    assert [m["role"] for m in context.messages] == ["user"]


async def test_a_turn_ended_too_soon_gets_one_rcs_reading():
    def tone(label, confidence):
        return [PerceptionSignal("tone", labels=[(label, confidence), ("neutral", 0.2)])]

    llm = FakeLLM(EmotiSenseFaceExtension())
    user = LLMUserAggregator(
        LLMContext(),
        params=LLMUserAggregatorParams(
            user_turn_strategies=UserTurnStrategies(
                start=[VADUserTurnStartStrategy()],
                stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=0.3)],
            )
        ),
    )
    said = [
        ("My friend booked me a lesson.", tone("happy", 0.7)),
        ("I've never surfed.", tone("fearful", 0.6)),
    ]
    await run_test(
        Pipeline([user, llm]),
        pipeline_params=PipelineParams(enable_expressive_conversation=True),
        frames_to_send=[
            _rcs(),
            *[
                frame
                for text, perception in said
                for frame in (
                    VADUserStartedSpeakingFrame(),
                    TranscriptionFrame(
                        text=text, user_id="u", timestamp="now", perception=perception
                    ),
                    VADUserStoppedSpeakingFrame(),
                    SleepFrame(sleep=0.6),
                )
            ],
        ],
    )
    first, second = llm.runs
    assert first[-1]["content"].endswith(
        "<user_speech>([tone happy=0.70, neutral=0.20]) My friend booked me a lesson.</user_speech>"
    )
    # One reading at the head, keeping the higher of each label, as Pipecat merges a turn's readings.
    assert second[-1]["content"].endswith(
        "<user_speech>([tone happy=0.70, fearful=0.60, neutral=0.20]) My friend booked me a lesson. "
        "I've never surfed.</user_speech>"
    )
