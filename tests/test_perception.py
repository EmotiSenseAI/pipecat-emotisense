from conftest import face, recorded

from pipecat_emotisense.perception import BOT, PAUSE, USER, FaceTimeline, Part, describe_turn

STEP = 0.2  # a result every 0.2 s
CALM = face({})
FURROW = {"eyebrows": ("furrowing_eyebrows", "clear")}


def _results(*spans, start=0.0):
    """(seconds, face or None for no result) spans -> (at, faces) results, STEP apart."""
    results, at = [], start
    for seconds, each in spans:
        for _ in range(round(seconds / STEP)):
            if each is not None:
                results.append((at, {"face_1": each}))
            at += STEP
    return results


def _told(*spans):
    """What a single part covering the spans tells, without its label (a whole turn's line has none)."""
    results = _results(*spans)
    length = round(sum(seconds for seconds, _ in spans) / STEP) * STEP
    return describe_turn(results, [Part(USER, 0.0, length)]).split(": ", 1)[-1]


def test_recorded_session():
    results = [(r["timestamp"], r["faces"]) for r in recorded("demo_short_2.json")]
    parts = [Part(BOT, 0, 12), Part(PAUSE, 12, 15), Part(USER, 15, results[-1][0] + 0.5)]
    assert describe_turn(results, parts) == (
        "While you spoke (12 s): They slightly furrowed their eyebrows for a brief moment. They looked friendly "
        "(0.53). Their expressions weren't visible yet for 45% of it, as the camera had just started.\n"
        "During the pause (3 s): There were no notable facial expressions on their face.\n"
        "While the user spoke (11 s): There were no notable facial expressions on their face."
    )


def test_one_clause_per_duration_mark():
    told = _told(
        (6, face({"confusion": 0.6, "frustration": 0.5}, FURROW)),
        (2, face({"surprise": 0.5}, {"eyebrows": ("raising_eyebrows", "slight")})),
        (0.6, face({"joy": 0.4}, {"mouth": ("smiling", "clear")})),
        (1.4, CALM),
    )
    assert told == (
        "They furrowed their eyebrows most of the time; they slightly raised their eyebrows; they smiled for a "
        "brief moment. They looked confused (0.60) and frustrated (0.50) most of the time; they looked surprised "
        "(0.50); they looked happy (0.40) for a brief moment."
    )


def test_three_or_more_take_the_oxford_comma():
    told = _told(
        (6, face({"confusion": 0.6, "frustration": 0.5, "concentration": 0.45})), (1, CALM)
    )
    assert told == (
        "They looked confused (0.60), frustrated (0.50), and focused (0.45) most of the time."
    )


def test_most_of_the_time_needs_two_seconds():
    # Over half of a 3 s part, but under 2 s.
    assert _told((1.8, face({}, FURROW)), (1.2, CALM)) == "They furrowed their eyebrows."


def test_strength_says_slightly_and_nothing_else():
    assert (
        _told((2, face({}, {"eyebrows": ("furrowing_eyebrows", "strong")})), (3, CALM))
        == "They furrowed their eyebrows."
    )
    assert _told((2, face({}, {"eyebrows": ("furrowing_eyebrows", "slight")})), (3, CALM)) == (
        "They slightly furrowed their eyebrows."
    )
    # The peak decides: slight, then clear, is clear.
    assert _told(
        (1, face({}, {"eyebrows": ("furrowing_eyebrows", "slight")})),
        (1, face({}, FURROW)),
        (3, CALM),
    ) == ("They furrowed their eyebrows.")


def test_a_qualifier_names_the_movement_when_it_covers_most_of_it():
    assert (
        _told(
            (3, face({}, {"mouth": ("smiling", "restrained")})),
            (1, face({}, {"mouth": ("smiling", "clear")})),
            (6, CALM),
        )
        == "They gave a restrained smile."
    )
    assert (
        _told(
            (2, face({}, {"mouth": ("smiling", "restrained")})),
            (2, face({}, {"mouth": ("smiling", "clear")})),
            (6, CALM),
        )
        == "They smiled."
    )
    assert _told((2, face({}, {"eyebrows": ("raising_eyebrows", "inner")})), (3, CALM)) == (
        "They raised the inner ends of their eyebrows."
    )


def test_names_this_version_doesnt_know_are_still_told():
    tilt = {"eyebrows": ("head_tilting", "clear")}
    assert _told(
        (3, face({"boredom": 0.5, "confusion": 0.6}, {**tilt, "mouth": ("smiling", "clear")})),
        (2, CALM),
    ) == (
        "They showed head tilting and smiled most of the time. They looked confused (0.60) and showed signs of "
        "boredom (0.50) most of the time."
    )
    assert (
        _told((2, face({}, {"eyebrows": ("head_tilting", "slight")})), (3, CALM))
        == "They showed slight head tilting."
    )
    # Only numbers are scores.
    assert _told((3, face({"friendliness": 0.5, "notes": "x", "flag": True}))) == (
        "They looked friendly (0.50) most of the time."
    )


def test_an_interpretation_needs_two_results_in_a_row_at_the_floor():
    flicker = [(STEP, face({"confusion": 0.9})), (STEP, CALM)] * 5
    assert _told(*flicker) == "No notable facial expressions on their face this turn."
    assert (
        _told((0.4, face({"confusion": 0.36})), (4.6, CALM))
        == "They looked confused (0.36) for a brief moment."
    )
    assert (
        _told((2, face({"confusion": 0.34})), (3, CALM))
        == "No notable facial expressions on their face this turn."
    )


def test_at_most_five_of_each_by_time_shown():
    labels = ["joy", "surprise", "concentration", "concern", "confusion", "fear"]
    spans = [(1.2 + 0.2 * i, face({label: 0.5})) for i, label in enumerate(labels)]
    told = _told(*spans)
    assert "happy" not in told  # the shortest
    assert told.index("afraid") < told.index("confused") < told.index("surprised")


def test_overall_direction_when_clear_and_held():
    negative = face({}, characteristics={"negativity": 0.6, "positivity": 0.0})
    assert _told((2, negative), (3, CALM)).endswith("Overall their expression was negative.")
    positive = face({}, characteristics={"negativity": 0.05, "positivity": 0.7})
    assert _told((2, positive), (3, CALM)).endswith("Overall their expression was positive.")
    mixed = face({}, characteristics={"negativity": 0.6, "positivity": 0.3})
    assert "Overall" not in _told((2, mixed), (3, CALM))
    one_result = [(STEP, negative), (STEP, CALM)] * 5
    assert "Overall" not in _told(*one_result)


def test_not_seeing_their_expressions():
    covered = face(available=False, reason="excessive_occlusion")
    turned = face(available=False, reason="non_frontal_pose")
    assert _told((4, covered), (6, CALM)) == (
        "Their face was covered for 40% of it. Otherwise, there were no notable facial expressions on their face."
    )
    assert (
        _told((2, covered), (6, CALM)) == "No notable facial expressions on their face this turn."
    )  # under 30%
    assert _told((2.4, covered), (1.6, turned), (6, CALM)) == (
        "You couldn't make out their expressions for 40% of it (face covered for 24%, not facing the camera for "
        "16%). Otherwise, there were no notable facial expressions on their face."
    )
    # The last result before the video stops stands for up to a second of the gap.
    assert _told((4, turned), (4, None)) == (
        "You couldn't make out their expressions throughout (not facing the camera for 60%, no camera video for 40%)."
    )
    assert _told((3, face(available=False, reason="landmarks_unavailable")), (7, CALM)).startswith(
        "You couldn't make out their expressions for 30% of it."
    )


def test_small_reasons_are_left_out_but_still_count():
    covered = face(available=False, reason="excessive_occlusion")
    turned = face(available=False, reason="non_frontal_pose")
    calibrating = face(available=False)
    # 26% + 6%: told, as the 26%.
    assert _told((2.6, covered), (0.6, turned), (6.8, CALM)).startswith(
        "Their face was covered for 26% of it."
    )
    # All under 10%, 32% together.
    spans = [
        (0.8, covered),
        (0.8, turned),
        (0.8, calibrating),
        (0.8, face(available=False, reason="other")),
        (6.8, CALM),
    ]
    assert _told(*spans).startswith(
        "You couldn't make out their expressions for 32% of it, for various reasons."
    )


def test_occlusion_keeps_the_movements():
    told = _told(
        (4, face({"confusion": 0.6}, FURROW, interpretation_reason="excessive_occlusion")),
        (6, CALM),
    )
    assert told == "They furrowed their eyebrows. Their face was covered for 40% of it."


def test_looking_away():
    assert _told((4, face({}, looking_away=True)), (6, face({}, looking_away=False))) == (
        "There were no notable facial expressions on their face. They looked away for 40% of it."
    )


def test_a_turn_with_nothing_or_no_video():
    parts = [Part(BOT, 0, 5), Part(PAUSE, 5, 7), Part(USER, 7, 10)]
    assert (
        describe_turn(_results((10, CALM)), parts)
        == "No notable facial expressions on their face this turn."
    )
    assert describe_turn([], parts) == "There was no camera video this turn."


def test_a_short_part_with_nothing_is_left_out():
    results = _results((5, face({}, FURROW)), (0.6, CALM), (3, face({}, FURROW)))
    told = describe_turn(results, [Part(BOT, 0, 5), Part(PAUSE, 5, 5.6), Part(USER, 5.6, 8.6)])
    assert "pause" not in told
    assert told.startswith(
        "While you spoke (5 s): They furrowed their eyebrows most of the time.\nWhile the user spoke"
    )


def _timeline(events, until):
    """Feed (at, what) events, with a calm result every STEP, and return the timeline."""
    timeline, index, at = FaceTimeline(), 0, 0.0
    while at <= until:
        while index < len(events) and events[index][0] <= at:
            when, what = events[index]
            who, on = what.split()
            (timeline.bot_speaking if who == "bot" else timeline.user_speaking)(on == "on", when)
            index += 1
        timeline.add({"face_1": CALM}, at)
        at = round(at + STEP, 6)
    return timeline


def test_parts_of_a_turn():
    timeline = _timeline([(1, "bot on"), (6, "bot off"), (8, "user on"), (10, "user off")], 10.2)
    assert timeline.parts(10.4) == [Part(BOT, 0.0, 6), Part(PAUSE, 6, 8), Part(USER, 8, 10.4)]
    timeline.describe(10.4)
    # The next turn: the bot interrupted, the same instant it stops.
    for at, what in [(11, "bot on"), (13, "user on"), (13, "bot off"), (14, "user off")]:
        (timeline.bot_speaking if what.startswith("bot") else timeline.user_speaking)(
            what.endswith("on"), at
        )
    assert timeline.parts(14.2) == [Part(BOT, 10.4, 13, interrupted=True), Part(USER, 13, 14.2)]


def test_a_turn_without_the_bot_speaking_is_the_users_alone():
    timeline = _timeline([(2, "user on"), (4, "user off")], 4)
    assert timeline.parts(4.2) == [Part(USER, 2, 4.2)]


def test_a_turn_whose_user_speaking_wasnt_seen():
    timeline = _timeline([(1, "bot on"), (5, "bot off")], 7)
    assert timeline.parts(7) == [Part(BOT, 0.0, 5), Part(USER, 5, 7)]


def test_the_bot_still_speaking_at_the_turn_start():
    timeline = _timeline([(1, "bot on")], 3)
    timeline.describe(3)  # the bot speaks on
    timeline.user_speaking(True, 4)
    timeline.bot_speaking(False, 4.1)
    assert timeline.parts(5) == [Part(BOT, 3, 4, interrupted=True), Part(USER, 4, 5)]


def test_old_results_are_left_out():
    timeline = FaceTimeline(max_age_s=10)
    for index in range(100):  # 20 s
        timeline.add({"face_1": face({}, FURROW) if index < 50 else CALM}, index * STEP)
    assert timeline.parts(20) == [Part(USER, 10, 20)]
    assert timeline.describe(20) == "No notable facial expressions on their face this turn."
