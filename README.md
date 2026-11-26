# pipecat-emotisense

[EmotiSense](https://platform.emotisense.ai) facial expression recognition integration for [Pipecat](https://github.com/pipecat-ai/pipecat) — a framework for building voice and multimodal conversational AI applications.

It lets a Pipecat agent see how the user looks while they talk, not just hear what they say. It streams
the user's camera to the EmotiSense live API, and ahead of each user message gives the LLM a short note
on how their face changed: a friendly look fading, a brow furrow and the confusion it showed. Every
per-frame result also flows down the pipeline as a frame of its own, for your own processors to use.

Maintained by EmotiSense AI, the company behind the EmotiSense API.

## Pipecat Compatibility

**Tested with Pipecat v1.17.0**

Requires Python 3.11 or later.

## Features

- Streams the user's camera to the EmotiSense live API over a WebSocket
- Keeps every frame within the session's limits whatever the transport sends: frame rate, resolution and size
- Notes for the LLM how the user's face changed before each message, led by its facial movements
- Pushes every per-frame result downstream as an `EmotiSenseResultFrame`
- Opens a session only once video arrives, and a new one when a session ends, with backoff on failures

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

1. Get your EmotiSense API key at https://platform.emotisense.ai/dashboard/api-keys

2. Set the environment variable:

```bash
export EMOTISENSE_API_KEY=fer_sk_...
```

You can also pass it to the service as `api_key`.

3. Turn on video input in your transport. Without it no video reaches the service:

```python
from pipecat.transports.base_transport import TransportParams, VideoInSourceParams

params = TransportParams(
    audio_in_enabled=True,
    audio_out_enabled=True,
    video_in_enabled=True,
    video_in_sources={"camera": VideoInSourceParams(framerate=5)},
)
```

`video_in_sources` is supported by `SmallWebRTCTransport`, `DailyTransport` and `LiveKitTransport`.
With other transports, start capture with `transport.capture_participant_video(...)` instead.
A `framerate` above the session's rate (5 fps) is fine, since the service sends at most that, but
the frames it skips are wasted work.

4. Put `EmotiSenseLiveService` right after your STT service, before the user aggregator:

```python
from pipecat.pipeline.pipeline import Pipeline

from pipecat_emotisense import EmotiSenseLiveService

faces = EmotiSenseLiveService()

pipeline = Pipeline([
    transport.input(),
    stt,
    faces,
    user_aggregator,
    llm,
    tts,
    transport.output(),
    assistant_aggregator,
])
```

It is worth telling the LLM, in its system instruction, what the notes are and how to use them, as the
example does.

## What the LLM sees

Before each final transcription, the service pushes a note as a `developer` message
(`LLMMessagesAppendFrame`, `run_llm=False`). The user aggregator adds it to the context ahead of the
user's message. From a real session:

```
developer: Camera note, not the user's words: the user's face over the 21 s before their next message
           (expression intensities from 0 to 1): friendliness fading from 0.46 to 0.00; furrowing
           eyebrows (slight) 17 s before, with confusion 0.28 and concentration 0.27.
user:      Sure, that sounds good.
```

A note covers the results since the previous final transcription, so it includes the user's face while
the bot spoke: their reaction to its last reply. It goes back at most 25 seconds (`face_note_max_age_s`), enough
for a brief spoken reply and the user's turn; older results, such as from a long silence, are left out. It has two parts:

- **The baseline:** the face's strongest interpretation at the start and at the end of that span, told
  as a change (`fading from 0.46 to 0.00`), a shift (`friendliness 0.50 at first, then confusion 0.40`),
  a steady level, or `neutral throughout`. It is there because a face often changes with no movement
  the service names, like the fading friendliness above.
- **Moments:** each stretch of a facial movement (`facial_movement`: a brow furrow, a smile, a wrinkled
  nose...) held for at least two results, with its strength or qualifier, how many seconds before the
  message it began, and the one or two interpretations it pushed the face toward: those that rose most
  over the moment against the results just before it, each at its peak. Movements starting together are
  one moment, and the same movement at the same strength done again is told with the first
  (`raising eyebrows (slight) twice, 10 s and 6 s before`), so it doesn't take another moment's place.
  At most three, the strongest, in time order.

Interpretations are any of `joy`, `surprise`, `concentration`, `friendliness`, `nervousness`, `concern`,
`skepticism`, `embarrassment`, `frustration`, `confusion`, `dissatisfaction`, `disgust`, `anger`,
`sadness`, `discomfort` and `fear`, each an independent intensity from 0 to 1, not a share of a whole.
Results where the face couldn't be read (no face, a pose too extreme, or the first seconds of a session,
while it calibrates to the user's face) are left out, and a span with none gets no note.

The notes use the `developer` role. LLM services that don't support it, such as Anthropic, Gemini and
AWS Bedrock, have Pipecat send it as a `user` message instead, which is why the note says it isn't the
user's words. Pass `face_notes=False` to send no notes, and use the result frames yourself.

## The result frames

Each result of the live API is pushed downstream as an `EmotiSenseResultFrame`:

| Field | Description |
|---|---|
| `analysis_id` | The session's analysis, to fetch its full result afterwards through the analyses API |
| `seq` | The result's number in the session, from 1 |
| `timestamp` | Seconds into the session of the analysed frame |
| `faces` | Each tracked face's frame object, keyed by face id, in the same shape as the `frames` of a video result: `face_bounding_box`, `head_pose`, `gaze` and `expression_analysis` (`facial_movement`, `facial_expression_characteristics`, `facial_interpretation`) |

It is a system frame, so the user interrupting the bot doesn't drop it.

## How it works

The service opens a live session on the first video frame: it reserves one with
`POST /api/live/sessions`, connects to the WebSocket it returns, and waits for the session's limits.
From then on, it sends the newest video frame at a little under the session's rate, skipping the rest,
scaled down to fit the session's resolution limit and compressed to fit its size limit, in a task of its
own so the pipeline isn't held up.

A session ends when the pipeline ends, or when the camera sends nothing for 30 seconds. Then the next
video frame opens a new one, and each session is an analysis of its own. When a session can't be had
(no capacity, say), the service retries with backoff and reports an error after three failures in a row.
A refusal that retrying won't change, such as a bad key or no processing allowance left, is reported as
an error that leaves the service unusable.

## Configuration

### Constructor Parameters

| Parameter               | Type  | Default                       | Description                                                                 |
| ----------------------- | ----- | ----------------------------- | --------------------------------------------------------------------------- |
| `api_key`               | `str` | `$EMOTISENSE_API_KEY`         | EmotiSense API key                                                          |
| `base_url`              | `str` | `"https://api.emotisense.ai"` | API base URL                                                                |
| `tracking_mode`         | `str` | `"single_face"`               | Face tracking mode: `single_face` is the only one                           |
| `detection_sensitivity` | `str` | `"medium"`                    | How readily facial movements are reported: `very_low`, `low`, `medium`, `high`, `very_high` |
| `face_notes`            | `bool`| `True`                        | Whether to push the note on the user's face before each final transcription |
| `face_note_max_age_s`   | `float`| `25.0`                       | How far back a note goes, in seconds; raise it if the bot's replies run longer than about 20 s |

## Your users' video

The service sends the user's camera to the EmotiSense API, and each session's full result is kept as an
analysis on your account. Tell your users, and check that this fits your privacy terms. A session is
billed like a video, by the seconds it analysed, from its first frame to its last. See the
[EmotiSense platform](https://platform.emotisense.ai) for prices.

## Examples

See [`examples/bot.py`](examples/bot.py) for a voice agent you talk to in the browser with your camera on.
It uses Deepgram for speech to text and text to speech, and Claude (Haiku 5.5) for the LLM.

```bash
git clone https://github.com/EmotiSenseAI/pipecat-emotisense.git
cd pipecat-emotisense
uv sync
cp examples/env.example .env   # then fill in the keys
uv run examples/bot.py
```

Open http://localhost:7860/client, turn your camera on and talk. The bot logs each note the LLM gets,
as `Note: ...`, and the likeliest expression about every two seconds, as `Face face_1: ...`.

## Running Tests

```bash
uv sync --group dev
uv run pytest
```

The tests need no credentials: they run against a local stand-in for the live API that enforces its limits.

## License

BSD 2-Clause — see [LICENSE](LICENSE).
