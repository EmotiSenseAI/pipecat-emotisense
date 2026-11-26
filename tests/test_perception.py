from conftest import face, recorded

from pipecat_emotisense.perception import FaceTimeline

FURROW = {"eyebrows": ("furrowing_eyebrows", "slight")}
PREFIX = "Camera note, not the user's words: the user's face over the "


def _timeline(samples, step=0.22):
    """A timeline of (face, at) pairs, at `step` seconds apart unless given."""
    timeline = FaceTimeline()
    for index, sample in enumerate(samples):
        timeline.add({"face_1": sample}, index * step)
    return timeline


def test_recorded_session_tells_the_fade_and_the_brow_furrow():
    timeline = FaceTimeline()
    results = recorded("demo_short_2.json")
    for result in results:
        timeline.add(result["faces"], result["timestamp"])
    note = timeline.note(results[-1]["timestamp"] + 0.5)
    print(note)
    assert note.startswith(PREFIX + "21 s before their next message")
    assert "friendliness fading from 0.4" in note and "to 0.00" in note
    assert "furrowing eyebrows (slight) 17 s before, with confusion 0.28 and concentration 0.27" in note


def test_steady_and_neutral_baselines():
    assert "steady friendliness around 0.50" in _timeline([face()] * 10).note(3)
    assert "neutral throughout" in _timeline([face({"joy": 0.05})] * 10).note(3)


def test_a_shift_between_interpretations():
    samples = [face({"friendliness": 0.5})] * 5 + [face({"confusion": 0.4})] * 5
    assert "friendliness 0.50 at first, then confusion 0.40" in _timeline(samples).note(3)


def test_moments_bridge_short_gaps_and_drop_flickers():
    calm = face({"friendliness": 0.3})
    frown = face({"confusion": 0.3, "concentration": 0.2}, FURROW)
    # A furrow with one result missing (0.44 s gap) is one moment; a lone result is a flicker.
    samples = [frown, frown, calm, frown, calm, calm, calm, calm, face({"joy": 0.6}, {"mouth": ("smiling", "clear")})]
    note = _timeline(samples).note(2)
    assert note.count("furrowing eyebrows") == 1
    assert "smiling" not in note
    assert "with confusion 0.30" in note and "concentration" not in note  # 0.2 < 0.8 x 0.3


def test_at_most_three_moments_strongest_kept_in_time_order():
    calm = face({"friendliness": 0.3})
    samples = []
    for region, movement, strength in [
        ("eyebrows", "raising_eyebrows", "slight"),
        ("mouth", "smiling", "strong"),
        ("nose", "wrinkling_nose", "clear"),
        ("eyes", "squinting", "strong"),
    ]:
        samples += [face({"joy": 0.4}, {region: (movement, strength)})] * 2 + [calm] * 4
    note = _timeline(samples).note(6)
    assert "raising eyebrows" not in note
    assert note.index("smiling") < note.index("wrinkling nose") < note.index("squinting")


def test_unreadable_faces_and_empty_windows_say_nothing():
    timeline = _timeline([face(available=False)] * 5)
    assert timeline.note(3) is None
    timeline.add({}, 4)
    assert timeline.note(5) is None


def test_reset_forgets():
    timeline = _timeline([face()] * 5)
    timeline.reset()
    assert timeline.note(3) is None


def test_movements_starting_together_are_one_moment():
    calm = face({"concentration": 0.1})
    compound = face({"concentration": 0.6}, {"eyebrows": ("furrowing_eyebrows", "slight"), "mouth": ("lips_tucked_in", None)})
    note = _timeline([calm] * 3 + [compound] * 3 + [calm] * 3).note(3)
    assert "furrowing eyebrows (slight) and lips tucked in 2 s before, with concentration 0.60" in note
    assert note.count("concentration 0.60") == 1


def _moment(movement, strength, interpretations, region="eyebrows"):
    return [face(interpretations, {region: (movement, strength)})] * 2 + [face({"friendliness": 0.3})] * 4


def test_repeats_are_one_moment_and_leave_room_for_others():
    samples = (
        _moment("furrowing_eyebrows", "strong", {"anger": 0.5})
        + _moment("smiling", "clear", {"joy": 0.6}, region="mouth")
        + _moment("furrowing_eyebrows", "strong", {"anger": 0.7})
        + _moment("furrowing_eyebrows", "strong", {"anger": 0.6})
        + _moment("wrinkling_nose", "clear", {"disgust": 0.4}, region="nose")
    )
    note = _timeline(samples, step=0.25).note(7.5)
    assert "furrowing eyebrows (strong) 3 times, 8 s, 4 s and 3 s before, with anger 0.70" in note
    # Unmerged, the three frowns would have taken every slot.
    assert "smiling (clear)" in note and "wrinkling nose (clear)" in note
    assert note.index("furrowing") < note.index("smiling") < note.index("wrinkling")


def test_a_change_of_grade_is_not_a_repeat():
    samples = _moment("furrowing_eyebrows", "slight", {"anger": 0.3}) + _moment("furrowing_eyebrows", "strong", {"anger": 0.7})
    note = _timeline(samples).note(3)
    assert "furrowing eyebrows (slight) 3 s before" in note and "furrowing eyebrows (strong) 2 s before" in note


def test_results_older_than_the_cap_are_left_out():
    early_smile = [face({"joy": 0.7}, {"mouth": ("smiling", "clear")})] * 3
    calm = [face({"friendliness": 0.3})] * 120  # 30 s at 0.25 s
    timeline = _timeline(early_smile + calm, step=0.25)
    note = timeline.note(31.0)
    assert "over the 25 s before" in note
    assert "smiling" not in note and "steady friendliness around 0.30" in note
    assert len(timeline._samples) <= 102  # kept to the cap as results arrive: 25 s at 0.25 s, plus one


def test_the_cap_can_be_set():
    timeline = FaceTimeline(max_age_s=10)
    for index in range(80):  # 20 s at 0.25 s
        timeline.add({"face_1": face()}, index * 0.25)
    assert "over the 10 s before" in timeline.note(20.0)


def test_a_window_whose_results_all_aged_out_says_nothing():
    timeline = _timeline([face()] * 4)
    assert timeline.note(30.0) is None
