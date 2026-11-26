"""The example imports, and asks the transport for the camera."""

import importlib.util
from pathlib import Path


def test_example_imports_and_captures_the_camera():
    path = Path(__file__).parent.parent / "examples" / "bot.py"
    spec = importlib.util.spec_from_file_location("example_bot", path)
    bot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bot)
    params = bot.transport_params["webrtc"]()
    assert params.video_in_enabled
    assert params.video_in_sources["camera"].framerate == 5
