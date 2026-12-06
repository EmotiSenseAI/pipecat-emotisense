import io

import pytest
from PIL import Image

from pipecat_emotisense.encoding import encode_jpeg, fit_size
from pipecat_emotisense.limits import LiveLimits

LIMITS = LiveLimits(fps=5, max_frame_bytes=500 * 1024, max_width=1280, max_height=720)


def _pixels(width, height, mode="RGB"):
    picture = Image.linear_gradient("L").resize((width, height)).convert(mode)
    return picture.tobytes()


def _decoded(jpeg):
    picture = Image.open(io.BytesIO(jpeg))
    assert picture.format == "JPEG"
    return picture.size


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        ((1920, 1080), (1280, 720)),
        ((1080, 1920), (720, 1280)),  # portrait: longer side against max_width
        ((1280, 1280), (720, 720)),  # square: the shorter side cap binds
        ((3840, 1080), (1280, 360)),  # wide: the longer side cap binds
        ((640, 480), (640, 480)),  # never upscaled
    ],
)
def test_fit_size_keeps_both_sides_within_limits(size, expected):
    assert fit_size(*size, LIMITS) == expected


@pytest.mark.parametrize("size", [(1920, 1080), (1081, 1921), (4000, 3000), (1279, 721)])
def test_encoded_frames_pass_the_service_check(size):
    width, height = _decoded(encode_jpeg(_pixels(*size), size, "RGB", LIMITS))
    assert max(width, height) <= LIMITS.max_width and min(width, height) <= LIMITS.max_height


def test_rgba_is_converted():
    assert _decoded(encode_jpeg(_pixels(320, 240, "RGBA"), (320, 240), "RGBA", LIMITS)) == (
        320,
        240,
    )


def test_byte_cap_lowers_quality_then_gives_up():
    noise = Image.effect_noise((1280, 720), 120).convert("RGB")
    small = LiveLimits(fps=5, max_frame_bytes=150 * 1024, max_width=1280, max_height=720)
    jpeg = encode_jpeg(noise.tobytes(), noise.size, "RGB", small)
    assert jpeg is None or len(jpeg) <= small.max_frame_bytes
    tiny = LiveLimits(fps=5, max_frame_bytes=1024, max_width=1280, max_height=720)
    assert encode_jpeg(noise.tobytes(), noise.size, "RGB", tiny) is None


def test_pixels_that_dont_match_raise():
    with pytest.raises(ValueError):
        encode_jpeg(b"\x00" * 10, (320, 240), "RGB", LIMITS)
