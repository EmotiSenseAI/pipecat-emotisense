"""The live service's settings, at construction and while it runs, and the metrics it reports."""

import pytest
from conftest import answer_each
from pipecat.frames.frames import ErrorFrame, MetricsFrame
from pipecat.metrics.metrics import ProcessingMetricsData, TTFBMetricsData
from pipecat.pipeline.worker import PipelineParams
from pipecat.tests.utils import SleepFrame, run_test
from test_service import _at_30fps, _camera

from pipecat_emotisense import (
    EmotiSenseLiveService,
    EmotiSenseLiveSettings,
    EmotiSenseResultFrame,
    EmotiSenseUpdateSettingsFrame,
)


def _sensitivities(scripted):
    return [args[3] for args in scripted.reserved]


def test_settings_default_and_take_overrides():
    assert EmotiSenseLiveService.Settings is EmotiSenseLiveSettings
    assert EmotiSenseLiveService(api_key="k").settings.detection_sensitivity == "medium"
    service = EmotiSenseLiveService(
        api_key="k", settings=EmotiSenseLiveService.Settings(detection_sensitivity="high")
    )
    assert service.settings.detection_sensitivity == "high"


def test_an_unknown_sensitivity_is_refused_at_construction():
    with pytest.raises(ValueError, match="unknown detection_sensitivity 'extreme'"):
        EmotiSenseLiveService(
            api_key="k", settings=EmotiSenseLiveService.Settings(detection_sensitivity="extreme")
        )


async def test_sessions_are_reserved_with_the_sensitivity_set(scripted):
    scripted.scripts = [answer_each]
    await run_test(
        EmotiSenseLiveService(
            api_key="key", settings=EmotiSenseLiveService.Settings(detection_sensitivity="low")
        ),
        frames_to_send=[*_at_30fps(1, _camera()), SleepFrame(sleep=0.2)],
    )
    assert _sensitivities(scripted) == ["low"]


async def test_a_new_sensitivity_takes_effect_with_a_new_session(scripted):
    scripted.scripts = [answer_each]
    update = EmotiSenseUpdateSettingsFrame(
        delta=EmotiSenseLiveService.Settings(detection_sensitivity="high")
    )
    down, up = await run_test(
        EmotiSenseLiveService(api_key="key"),
        frames_to_send=[
            *_at_30fps(1, _camera()),
            update,
            *_at_30fps(1, _camera()),
            SleepFrame(sleep=0.2),
        ],
    )
    assert _sensitivities(scripted) == ["medium", "high"]
    assert scripted.sessions == 2
    assert not [f for f in up if isinstance(f, ErrorFrame)]
    # The update was for this service: it goes no further.
    assert not [f for f in down if isinstance(f, EmotiSenseUpdateSettingsFrame)]
    assert [f for f in down if isinstance(f, EmotiSenseResultFrame)]


async def test_the_same_sensitivity_keeps_the_session(scripted):
    scripted.scripts = [answer_each]
    update = EmotiSenseUpdateSettingsFrame(
        delta=EmotiSenseLiveService.Settings(detection_sensitivity="medium")
    )
    await run_test(
        EmotiSenseLiveService(api_key="key"),
        frames_to_send=[*_at_30fps(1, _camera()), update, *_at_30fps(1, _camera())],
    )
    assert scripted.sessions == 1


async def test_an_unknown_sensitivity_at_runtime_is_an_error_and_changes_nothing(scripted):
    scripted.scripts = [answer_each]
    service = EmotiSenseLiveService(api_key="key")
    update = EmotiSenseUpdateSettingsFrame(
        delta=EmotiSenseLiveService.Settings(detection_sensitivity="extreme")
    )
    _, up = await run_test(
        service, frames_to_send=[*_at_30fps(1, _camera()), update, *_at_30fps(1, _camera())]
    )
    errors = [f.error for f in up if isinstance(f, ErrorFrame)]
    assert len(errors) == 1 and "unknown detection_sensitivity 'extreme'" in errors[0]
    assert service.settings.detection_sensitivity == "medium"
    assert scripted.sessions == 1


async def test_a_legacy_settings_mapping_is_applied(scripted):
    scripted.scripts = [answer_each]
    service = EmotiSenseLiveService(api_key="key")
    await run_test(
        service,
        frames_to_send=[EmotiSenseUpdateSettingsFrame(settings={"detection_sensitivity": "low"})],
    )
    assert service.settings.detection_sensitivity == "low"


async def test_an_update_for_another_service_passes_through(scripted):
    service = EmotiSenseLiveService(api_key="key")
    other = EmotiSenseLiveService(api_key="key")
    update = EmotiSenseUpdateSettingsFrame(
        delta=EmotiSenseLiveService.Settings(detection_sensitivity="high"), service=other
    )
    down, _ = await run_test(service, frames_to_send=[update])
    assert [f for f in down if isinstance(f, EmotiSenseUpdateSettingsFrame)] == [update]
    assert service.settings.detection_sensitivity == "medium"


def _metrics(down, kind):
    """The service's measurements of a kind, without the zeros Pipecat reports for it at start."""
    return [
        data
        for frame in down
        if isinstance(frame, MetricsFrame)
        for data in frame.data
        if isinstance(data, kind) and data.value > 0
    ]


async def test_each_session_reports_its_setup_and_ttfb(scripted):
    scripted.scripts = [answer_each]
    service = EmotiSenseLiveService(api_key="key")
    update = EmotiSenseUpdateSettingsFrame(
        delta=EmotiSenseLiveService.Settings(detection_sensitivity="high")
    )
    down, _ = await run_test(
        service,
        frames_to_send=[
            *_at_30fps(1, _camera()),
            update,
            *_at_30fps(1, _camera()),
            SleepFrame(sleep=0.2),
        ],
        pipeline_params=PipelineParams(enable_metrics=True),
    )
    # Two sessions: one setup and one TTFB each, not one per frame.
    processing, ttfb = _metrics(down, ProcessingMetricsData), _metrics(down, TTFBMetricsData)
    assert len(processing) == 2 and len(ttfb) == 2
    assert all(m.processor == service.name and 0 < m.value < 5 for m in processing + ttfb)


async def test_no_metrics_unless_enabled(scripted):
    scripted.scripts = [answer_each]
    down, _ = await run_test(
        EmotiSenseLiveService(api_key="key"),
        frames_to_send=[*_at_30fps(1, _camera()), SleepFrame(sleep=0.2)],
    )
    assert not _metrics(down, ProcessingMetricsData) and not _metrics(down, TTFBMetricsData)


async def test_a_session_that_ends_before_a_result_reports_no_ttfb(scripted):
    async def close_on_first_frame(websocket):
        await websocket.recv()
        await websocket.close()

    scripted.scripts = [close_on_first_frame]
    down, _ = await run_test(
        EmotiSenseLiveService(api_key="key"),
        frames_to_send=[*_at_30fps(1, _camera()), SleepFrame(sleep=0.2)],
        pipeline_params=PipelineParams(enable_metrics=True),
    )
    assert scripted.sessions >= 2  # each closed session is followed by a new one
    assert _metrics(down, ProcessingMetricsData)
    assert not _metrics(down, TTFBMetricsData)
