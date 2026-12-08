# Changelog

All notable changes to **pipecat-emotisense** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-08

First release. Requires Pipecat 1.17 or later (tested with 1.18) and Python 3.11 or later.

### Added

- `EmotiSenseLiveService`: streams the user's camera to the EmotiSense live API and pushes each
  per-frame result downstream as an `EmotiSenseResultFrame`. It keeps every frame within the
  session's limits (frame rate, resolution, and size), opens a session only once video arrives, and
  opens a new one when a session ends, with backoff on failures. It skips messages from the service
  it can't read, and recovers from an unexpected error with a new session.
- `EmotiSenseLiveSettings` (also `EmotiSenseLiveService.Settings`): the service's runtime settings,
  currently `detection_sensitivity`, passed as `settings=` and changed while it runs with an
  `EmotiSenseUpdateSettingsFrame`. A change takes effect from a new session.
- Metrics: with metrics enabled, each session reports its setup as processing time and the time from
  its first frame sent to its first result as TTFB.
- `EmotiSenseStatusFrame`: pushed when the service stops reading the user's face (no API key, a
  refused or unavailable session, or a session the service closed for good) and when it works again.
- `EmotiSenseFaceExtension`: an LLM extension that tells the LLM, in each user message, what the
  user's face showed while the bot spoke, in the pause after, and while the user spoke, and adds to
  the system instruction how to read it. It works alongside Pipecat's expressive conversation. When
  the user speaks on after their turn was taken as over, before the bot starts to answer, it merges
  their next message into the last one, with what their face showed from the turn's start and, with
  expressive conversation, one RCS reading.
- `FaceInstructions`: the parts of that system instruction, to replace or extend.
- An example voice agent (`examples/bot.py`) with Deepgram, OpenAI, and Cartesia, each on Pipecat's
  default model.

[Unreleased]: https://github.com/EmotiSenseAI/pipecat-emotisense/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/EmotiSenseAI/pipecat-emotisense/releases/tag/v0.1.0
