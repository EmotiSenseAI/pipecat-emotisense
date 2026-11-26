#
# Copyright (c) 2026, EmotiSense AI, Inc.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A voice agent that sees the user's facial expressions, with EmotiSense.

Run it with `uv run examples/bot.py`, open http://localhost:7860/client in a browser,
turn your camera on and talk.
"""

import os

from dotenv import load_dotenv
from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import Frame, LLMMessagesAppendFrame, LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.deepgram.tts import DeepgramTTSService
from pipecat.services.anthropic.llm import AnthropicLLMService
from pipecat.transports.base_transport import BaseTransport, TransportParams, VideoInSourceParams
from pipecat.workers.runner import WorkerRunner

from pipecat_emotisense import EmotiSenseLiveService, EmotiSenseResultFrame

load_dotenv(override=True)

transport_params = {
    "webrtc": lambda: TransportParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
        # The camera, at the live service's rate: the service sends at most that anyway,
        # so capturing faster only makes frames it skips.
        video_in_enabled=True,
        video_in_sources={"camera": VideoInSourceParams(framerate=5)},
    ),
}


class FaceLogger(FrameProcessor):
    """Logs the notes the LLM gets, and the likeliest expression about every 2 seconds."""

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMMessagesAppendFrame):
            for message in frame.messages:
                logger.info(f"Note: {message['content']}")
        elif isinstance(frame, EmotiSenseResultFrame) and frame.seq % 10 == 0:
            for face_id, face in frame.faces.items():
                interpretation = face["expression_analysis"]["results"]["facial_interpretation"]
                if interpretation["status"]["available"]:
                    label, score = max(interpretation["results"].items(), key=lambda item: item[1])
                    logger.info(f"Face {face_id}: {label} {score:.2f}")
        await self.push_frame(frame, direction)


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    logger.info("Starting bot")

    stt = DeepgramSTTService(api_key=os.environ["DEEPGRAM_API_KEY"])

    # Reads the user's face from their camera, and notes how it changed ahead of each
    # user message. Uses EMOTISENSE_API_KEY.
    faces = EmotiSenseLiveService()

    llm = AnthropicLLMService(
        api_key=os.environ["ANTHROPIC_API_KEY"],
        settings=AnthropicLLMService.Settings(
            model="claude-haiku-5-5",  # fast to first token, which most of a spoken reply's delay is
            system_instruction="You are a helpful assistant in a voice conversation. A camera note "
            "before the user's message tells you how their face changed while you spoke and while "
            "they did: use it to read their reaction, and don't mention it unless it matters. Your "
            "responses will be spoken aloud, so avoid emojis, bullet points, or other formatting "
            "that can't be spoken. Keep your responses brief."
        ),
    )

    tts = DeepgramTTSService(api_key=os.environ["DEEPGRAM_API_KEY"])

    context = LLMContext()
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer()),
    )

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            faces,  # after the STT service, so it sees the transcriptions
            FaceLogger(),
            user_aggregator,
            llm,
            tts,
            transport.output(),
            assistant_aggregator,
        ]
    )

    worker = PipelineWorker(
        pipeline,
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
    )

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)

    await runner.add_workers(worker)

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Client connected")
        context.add_message({"role": "developer", "content": "Please introduce yourself."})
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnected")
        await runner.cancel()

    await runner.run()


async def bot(runner_args: RunnerArguments):
    """Main bot entry point compatible with Pipecat Cloud."""
    transport = await create_transport(runner_args, transport_params)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
