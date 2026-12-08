# pipecat-emotisense

**Real-time facial expression analysis for Pipecat agents.**

Build conversational AI agents that can see and respond to users' facial expressions
as well as their speech. This integration brings [EmotiSense](https://platform.emotisense.ai)'s
real-time facial expression analysis to [Pipecat](https://github.com/pipecat-ai/pipecat).

The integration streams video from the user's camera to the EmotiSense live API and provides
the LLM with a facial expression summary at each user turn, including facial movements
and possible interpretations. This captures not only the user's expressions while speaking,
but also their reactions while the agent is speaking and during pauses.

Per-frame analysis results are also available to other processors in the pipeline.
The integration works with text-based LLM pipelines without requiring changes to your
existing system instruction.

Developed and maintained by [EmotiSense AI](https://emotisense.ai).

## Demo

**Same words. Different facial expressions. Different agent responses.**

[![Watch the pipecat-emotisense demo on YouTube](https://img.youtube.com/vi/Wt1PCYamkso/maxresdefault.jpg)](https://youtu.be/Wt1PCYamkso)

In this demo, the user says the same sentence twice, once with a smile and once with a frown.
The agent responds differently based on the user's facial expressions.

*The demo uses a custom UI that is not included in the package.*

See the [Quick Start](#quick-start) to add facial expression analysis to your own Pipecat agent.

## Pipecat Compatibility

**Tested with Pipecat v1.18.0**

Requires Python 3.11 or later.

## Features

- Adds a summary of the user's facial expressions during the agent's speech,
  the subsequent pause, and the user's speech to each user message
- Adds configurable instructions for interpreting facial expression analysis results
  to the LLM's system instruction, with support for Pipecat's expressive conversation
- Sends each per-frame analysis result downstream as an `EmotiSenseResultFrame`
- Streams video from the user's camera to the EmotiSense live API over a WebSocket
- Automatically adjusts video frames to meet session limits on frame rate,
  resolution, and frame size, regardless of the transport settings
- Emits an `EmotiSenseStatusFrame` when facial expression analysis becomes unavailable
  and when it resumes, allowing applications to notify users
- Automatically manages live sessions, with retry backoff on failures

## Installation

### Using pip

```bash
pip install pipecat-emotisense
```

### Using uv

```bash
uv add pipecat-emotisense
```

### From source

```bash
git clone https://github.com/EmotiSenseAI/pipecat-emotisense.git
cd pipecat-emotisense
pip install -e .
```

## Quick Start

1. Create an EmotiSense account and an API key on the
   [EmotiSense platform](https://platform.emotisense.ai/dashboard/api-keys). New accounts include
   a free processing allowance. Live sessions are billed based on the duration of video analyzed.
   See the platform for pricing details.

2. Set the environment variable:

```bash
export EMOTISENSE_API_KEY=fer_sk_...
```

You can also pass it to the service as `api_key`.

3. Enable video input in your transport to make camera frames available to the service:

```python
from pipecat.transports.base_transport import TransportParams, VideoInSourceParams

params = TransportParams(
    audio_in_enabled=True,
    audio_out_enabled=True,
    video_in_enabled=True,
    video_in_sources={"camera": VideoInSourceParams(framerate=5)},
)
```

`video_in_sources` is supported by `SmallWebRTCTransport`, `DailyTransport`, and `LiveKitTransport`.
For other transports, start video capture using `transport.capture_participant_video(...)`.
A `framerate` higher than the session limit (5 FPS) is supported, but the service will discard
excess frames. Setting the frame rate to 5 FPS avoids unnecessary processing.

4. Place `EmotiSenseLiveService` before the user aggregator in the pipeline and add
`EmotiSenseFaceExtension` to your LLM service:

```python
from pipecat.pipeline.pipeline import Pipeline
from pipecat.services.openai.llm import OpenAILLMService

from pipecat_emotisense import EmotiSenseFaceExtension, EmotiSenseLiveService

faces = EmotiSenseLiveService()

llm = OpenAILLMService(
    api_key=...,
    settings=OpenAILLMService.Settings(
        system_instruction="You are a helpful assistant in a voice conversation...",
        extensions=[EmotiSenseFaceExtension()],
    ),
)

pipeline = Pipeline(
    [
        transport.input(),
        stt,
        faces,
        user_aggregator,
        llm,
        tts,
        transport.output(),
        assistant_aggregator,
    ]
)
```

`EmotiSenseLiveService` handles video streaming and receives the analysis results.
`EmotiSenseFaceExtension` incorporates these results into the LLM context. No changes to your
existing system instruction are required; the extension adds its own instructions.

## What the LLM sees

At the end of each user turn, before LLM inference, the extension rewrites the user message into two
parts: `<user_face>`, a summary of the user's facial expressions, and `<user_speech>`, the original
speech content. For example:

```
<user_face>
While you spoke (12 s): They furrowed their eyebrows most of the time. They looked confused (0.48) most of the time; they looked focused (0.46); they looked frustrated (0.39) for a brief moment. Overall their expression was negative.
During the pause (1 s): They furrowed their eyebrows for a brief moment. They looked confused (0.46) for a brief moment.
While the user spoke (2 s): They slightly furrowed their eyebrows.
</user_face>
<user_speech>Okay, I think I get it.</user_speech>
```

The facial expression summary covers up to three intervals: while the agent was speaking (labeled
`until interrupted` if the user interrupted the agent), the subsequent pause, and while the user was
speaking. Each interval includes the predominant facial movements and facial interpretations, the
peak scores of the interpretations, and duration descriptors such as `most of the time` or
`for a brief moment`. It also indicates a clearly positive or negative overall expression and periods
when the user's expressions could not be made out (for example, their face was out of view or covered)
or the user looked away. One-frame flickers and low scores are excluded. Facial expression analysis
results are not reported during the calibration period of approximately five seconds at the start of
each session, when the system establishes a reference for the user's face.

If the user continues speaking after Pipecat has ended their turn but before the agent starts to
respond, the extension merges the new user message into the previous one. The merged message has a
single `<user_face>` that covers the whole turn, so the LLM responds to the turn as a whole rather
than only to its last part.

The extension adds instructions to the system instruction that describe the two tags and how to
interpret the facial expression analysis results. These instructions are configurable (see
[below](#changing-what-the-llm-is-told)). When Pipecat's expressive conversation feature is enabled
and a perception service reads the user's speech, its RCS annotation is retained at the beginning of
`<user_speech>`. A merged message has a single RCS annotation, merged the way Pipecat merges the
readings of a turn. If a processor between the user aggregator and the LLM changes the user's text,
the extension can't match each part to its annotation, and the parts are joined as they were
written, each with its own annotation.

The user message remains a string, preserving compatibility with components such as
`Mem0MemoryService`. These components also receive the facial expression summary.

### Changing what the LLM is told

The instructions are divided into sections, each configurable through an argument of the extension.
Provide custom text to replace a section or pass `None` to omit it. Default values are defined in
`FaceInstructions`. The definitions of the two tags and the structure of the turn summary are always
included.

| Argument | The default tells the LLM |
|---|---|
| `reading` | Treat facial interpretations as possible interpretations and consider them in the context of the conversation |
| `responding` | Incorporate information from facial expressions that is not conveyed by speech, unless the user requests that their facial expressions not be mentioned |
| `disclosure` | Avoid unsolicited caveats, promises, and statements about privacy, and do not state that facial expression analysis has stopped |
| `deployment` | Video handling and the availability of a separate control to disable facial expression analysis are unknown; turning off the camera stops analysis |
| `rcs` | Where to find the RCS annotation of the user's speech, if present |

Set `deployment` to reflect your application's actual video handling and user controls, including
what the LLM should communicate in response to user questions:

```python
EmotiSenseFaceExtension(
    deployment=(
        "The user's camera video is sent to the EmotiSense API for facial "
        "expression analysis. Users can stop sending video by turning off "
        "their camera."
    ),
)
```

To have the agent mention facial expressions only when explicitly asked, for example in a customer
service application, use `responding=FaceInstructions.RESPONDING_QUIET`. Use `guidance` to append
additional instructions:

```python
from pipecat_emotisense import EmotiSenseFaceExtension, FaceInstructions

EmotiSenseFaceExtension(
    responding=FaceInstructions.RESPONDING_QUIET,
    guidance=["When you mention their face, keep it to one short sentence."],
)
```

Configure these behaviors through the extension. Pipecat appends the extension's instructions after
your system instruction, and LLMs tend to give priority to the appended instructions.

### What it doesn't support

- **Speech-to-speech (realtime) LLM services**, such as OpenAI Realtime or Gemini Live: these services
  do not use a text-based context for each turn, so the extension cannot add facial expression
  summaries to user messages. Use an STT, LLM, and TTS pipeline.
- **Speculative inference** (an eager end of turn): facial expression summaries are not included in
  speculative LLM inference. When a speculative run is confirmed, the original user message is
  retained. The extension logs a warning.

## The result frames

Each analysis result returned by the live API is sent downstream as an `EmotiSenseResultFrame`:

| Field | Description |
|---|---|
| `analysis_id` | Analysis ID of the session, used to retrieve the full analysis result through the analyses API |
| `seq` | Sequence number of the result within the session, starting at 1 |
| `timestamp` | Timestamp of the analyzed frame in seconds relative to the start of the session |
| `faces` | Per-frame data for each tracked face, keyed by face ID, using the same structure as the `frames` of a video result: `face_bounding_box`, `head_pose`, `gaze`, and `expression_analysis` (`facial_movement`, `facial_expression_characteristics`, `facial_interpretation`) |

`EmotiSenseResultFrame` is a system frame and is not discarded when the user interrupts the agent.

When the service becomes unavailable (e.g., due to a missing API key, a rejected session, or insufficient
capacity), it emits an `EmotiSenseStatusFrame` with `working=False`, a `detail` field describing the
failure, and `permanent` set when recovery is not possible. A status frame with `working=True` is
emitted when the service resumes.
The extension informs the LLM that, due to an application-side issue, facial expression analysis has
stopped (when `permanent` is set) or is temporarily unavailable. This distinguishes service failures
from the absence of camera video, without making assumptions about whether the user's camera is on.
The `detail` field is intended for application logs and is not passed to the LLM. Applications can use
the status frame to notify users.

## How it works

The service opens a live session when it receives the first video frame. It reserves a session using
`POST /api/live/sessions`, connects to the returned WebSocket, and waits to receive the session limits.
It then sends the most recent video frame at a rate slightly below the session limit, discarding
excess frames. Frames are resized and compressed as needed to meet the resolution and size limits.
Video streaming runs in a separate task to avoid blocking the pipeline.

A session ends when the pipeline terminates or no video frames are received for 30 seconds. The next
video frame starts a new session. Each session corresponds to a separate analysis. If a session
cannot be opened (e.g., due to insufficient capacity), the service retries with backoff and reports
an error after three consecutive failures. Non-recoverable errors, such as an invalid API key or
exhausted processing allowance, leave the service unavailable.

## Configuration

### `EmotiSenseLiveService`

| Parameter       | Type                     | Default                       | Description                                         |
| --------------- | ------------------------ | ----------------------------- | --------------------------------------------------- |
| `api_key`       | `str`                    | `$EMOTISENSE_API_KEY`         | EmotiSense API key                                  |
| `base_url`      | `str`                    | `"https://api.emotisense.ai"` | API base URL                                        |
| `tracking_mode` | `str`                    | `"single_face"`               | Face tracking mode; only `single_face` is supported |
| `settings`      | `EmotiSenseLiveSettings` | See below                     | Runtime settings to change from their defaults      |

#### Settings

Runtime settings are passed as `EmotiSenseLiveService.Settings(...)`. Only the fields you set change:

| Setting                 | Default    | Description                                                                                 |
| ----------------------- | ---------- | ------------------------------------------------------------------------------------------- |
| `detection_sensitivity` | `"medium"` | Sensitivity of facial movement detection: `very_low`, `low`, `medium`, `high`, `very_high` |

```python
from pipecat_emotisense import EmotiSenseLiveService

faces = EmotiSenseLiveService(
    settings=EmotiSenseLiveService.Settings(detection_sensitivity="high"),
)
```

To change a setting while the pipeline runs, push an `EmotiSenseUpdateSettingsFrame` with only the
fields to change:

```python
from pipecat_emotisense import EmotiSenseLiveService, EmotiSenseUpdateSettingsFrame

await worker.queue_frames(
    [
        EmotiSenseUpdateSettingsFrame(
            delta=EmotiSenseLiveService.Settings(detection_sensitivity="low"),
        )
    ]
)
```

A change ends the current session, and the next video frame starts a new session, which is a separate
analysis with a new `analysis_id`. An unknown value raises `ValueError` at construction; at runtime,
it pushes an error and the current settings are kept.

#### Metrics

With `PipelineParams(enable_metrics=True)`, the service reports two metrics for each session, not
for each video frame:

- **Processing time:** session setup, from reserving the session until it is ready to receive video.
- **TTFB:** from sending the session's first video frame until its first analysis result arrives.

### `EmotiSenseFaceExtension`

| Parameter    | Type              | Default                       | Description                                                           |
| ------------ | ----------------- | ----------------------------- | --------------------------------------------------------------------- |
| `max_age_s`  | `float`           | `300.0`                       | Maximum age of results included in a turn, in seconds; serves as a fallback for long turns |
| `reading`    | `str \| None`     | `FaceInstructions.READING`    | Instructions for interpreting facial expression analysis results                           |
| `responding` | `str \| None`     | `FaceInstructions.RESPONDING` | Instructions for incorporating facial expression information into responses; alternatively, `FaceInstructions.RESPONDING_QUIET` |
| `disclosure` | `str \| None`     | `FaceInstructions.DISCLOSURE` | Instructions governing what the LLM discloses to users                                     |
| `deployment` | `str \| None`     | `FaceInstructions.DEPLOYMENT` | Information about the application's video handling and user controls; customize for your deployment |
| `rcs`        | `str \| None`     | `FaceInstructions.RCS`        | Instructions on where to find the RCS annotation of the user's speech, if present |
| `guidance`   | `Sequence[str]`   | `()`                          | Additional instructions appended after the other sections                  |

See [Changing what the LLM is told](#changing-what-the-llm-is-told).

## Privacy and Video Handling

The service transmits video from the user's camera to the EmotiSense API. Inform your users of this
and ensure that the use of the API is consistent with your application's privacy terms.

## Examples

See [`examples/bot.py`](https://github.com/EmotiSenseAI/pipecat-emotisense/blob/main/examples/bot.py)
for an example of a browser-based voice agent with facial expression analysis. It uses Deepgram for
speech-to-text, OpenAI for the LLM, and Cartesia for text-to-speech.

```bash
git clone https://github.com/EmotiSenseAI/pipecat-emotisense.git
cd pipecat-emotisense
uv sync
cp examples/env.example .env   # then fill in the keys
uv run examples/bot.py
```

Open http://localhost:7860/client and enable the camera using the camera button (the camera is off by
default in the Pipecat client). You can then start a conversation with the agent. The agent logs the
facial expression summary provided to the LLM at each turn as `the user's face this turn: ...`, and
the most likely facial expression approximately every two seconds as `Face face_1: ...`.

## Development

```bash
uv sync --group dev
uv run pytest
uv run ruff check
```

The tests run against a local mock of the live API that enforces the session limits. No API credentials are required.

## License

BSD 2-Clause — see [LICENSE](https://github.com/EmotiSenseAI/pipecat-emotisense/blob/main/LICENSE).
