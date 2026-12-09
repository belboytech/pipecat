#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for services warming their connections up while the pipeline sets up."""

import asyncio
import io

import pytest
from loguru import logger

from pipecat.frames.frames import Frame, TextFrame
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.ai_service import AIService
from pipecat.services.azure.llm import AzureLLMService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.openai.responses.llm import OpenAIResponsesHttpLLMService
from pipecat.services.settings import ServiceSettings
from pipecat.tests.utils import run_test
from tests.openai_http_helpers import http


class WarmingService(AIService):
    """Passes frames on, and warms up as `warming` says."""

    def __init__(self, warming: str = "works"):
        super().__init__(settings=ServiceSettings(model=None))
        self.warming = warming
        self.warmed = False
        self.warm_up_cancelled = False

    async def warm(self):
        self.warmed = True
        if self.warming == "fails":
            raise RuntimeError("the provider is unreachable")
        if self.warming == "hangs":
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.warm_up_cancelled = True
                raise

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


@pytest.fixture
def captured():
    sink = io.StringIO()
    handler_id = logger.add(sink, level="DEBUG", format="{level}|{message}")
    yield sink
    logger.remove(handler_id)


async def run_warming_up(service: WarmingService):
    """Run a frame through `service` in a pipeline that asks for prewarming."""
    await run_test(
        service,
        frames_to_send=[TextFrame(text="Hello")],
        expected_down_frames=[TextFrame],
        pipeline_params=PipelineParams(enable_prewarming=True),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("enable_prewarming", [True, False])
async def test_a_service_warms_up_when_the_pipeline_asks(enable_prewarming):
    service = WarmingService()

    await run_test(
        service,
        frames_to_send=[TextFrame(text="Hello")],
        expected_down_frames=[TextFrame],
        pipeline_params=PipelineParams(enable_prewarming=enable_prewarming),
    )

    assert service.warmed is enable_prewarming


@pytest.mark.asyncio
async def test_a_failed_warm_up_is_logged_as_debug_and_the_pipeline_carries_on(captured):
    service = WarmingService("fails")

    await run_warming_up(service)

    lines = captured.getvalue().splitlines()
    assert (
        f"DEBUG|{service}: warming up the connection failed (ignored): the provider is unreachable"
        in lines
    )
    assert not [line for line in lines if line.startswith("ERROR|")]


@pytest.mark.asyncio
async def test_a_warm_up_still_under_way_is_cancelled_when_the_pipeline_ends():
    service = WarmingService("hangs")

    await run_warming_up(service)

    assert service.warm_up_cancelled


SERVICES = [
    pytest.param(
        lambda: OpenAILLMService(api_key="test-key"),
        "https://api.openai.com/v1/models",
        id="openai",
    ),
    pytest.param(
        lambda: AzureLLMService(
            api_key="test-key", endpoint="https://example.openai.azure.com/openai/v1"
        ),
        "https://example.openai.azure.com/openai/v1/models",
        id="azure",
    ),
    pytest.param(
        lambda: OpenAIResponsesHttpLLMService(api_key="test-key"),
        "https://api.openai.com/v1/models",
        id="responses http",
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("build", "url"), SERVICES)
async def test_an_openai_http_service_warms_up_by_listing_the_models(build, url):
    service = build()
    requests = []

    def answer(request):
        requests.append(request)
        return http.Response(200, json={"object": "list", "data": []})

    # The service's own client, so the connection opened is the one its requests use.
    service._client._client._transport = http.MockTransport(answer)

    await service.warm()

    assert [(request.method, str(request.url)) for request in requests] == [("GET", url)]
