#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests that every OpenAI-compatible LLM service keeps idle connections for the same time."""

import pytest

from pipecat.services.azure.llm import AzureLLMService
from pipecat.services.deepgram.llm import DeepgramLLMService
from pipecat.services.nvidia.omni.llm import NvidiaOmniLLMService
from pipecat.services.openai.base_llm import KEEPALIVE_EXPIRY_SECS
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.openai.responses.llm import (
    OpenAIResponsesHttpLLMService,
    OpenAIResponsesLLMService,
)


def _azure_versioned() -> AzureLLMService:
    # A dated API version is deprecated, but the service still builds a client for it.
    with pytest.warns(DeprecationWarning):
        return AzureLLMService(
            api_key="test-key",
            endpoint="https://example.openai.azure.com",
            api_version="2024-10-21",
        )


SERVICES = [
    pytest.param(lambda: OpenAILLMService(api_key="test-key"), id="openai"),
    pytest.param(
        lambda: AzureLLMService(
            api_key="test-key", endpoint="https://example.openai.azure.com/openai/v1"
        ),
        id="azure v1",
    ),
    pytest.param(_azure_versioned, id="azure versioned"),
    pytest.param(lambda: OpenAIResponsesLLMService(api_key="test-key"), id="responses websocket"),
    pytest.param(lambda: OpenAIResponsesHttpLLMService(api_key="test-key"), id="responses http"),
    pytest.param(lambda: DeepgramLLMService(api_key="test-key"), id="deepgram"),
    pytest.param(
        lambda: NvidiaOmniLLMService(base_url="http://localhost:8000/v1"), id="nvidia omni"
    ),
]


@pytest.mark.parametrize("build", SERVICES)
def test_idle_connections_are_kept_for_the_shared_expiry(build):
    service = build()

    # The SDK client's HTTP client, and its transport's connection pool.
    pool = service._client._client._transport._pool
    assert pool._keepalive_expiry == KEEPALIVE_EXPIRY_SECS
