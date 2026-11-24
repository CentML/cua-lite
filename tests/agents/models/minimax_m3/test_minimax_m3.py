"""MiniMax-M3.1-Flash family: pixel frame, OpenAI chat rendering, reply parsing, openai backend.

Run:
    uv run pytest tests/agents/models/minimax_m3/test_minimax_m3.py -v
"""

from __future__ import annotations

import json

import httpx
import pytest
from PIL import Image

from lite.agents.bootstrap import register_all
from lite.agents.core.adapter import AgentAdapterRegistry
from lite.agents.core.agent.base import AgentRegistry
from lite.agents.factory import LOCAL_AGENTS
from lite.agents.models.minimax_m3.action_space import MiniMaxM3DesktopActionSpace
from lite.agents.models.minimax_m3.adapter import MINIMAX_USE_SYSTEM_PROMPT, MiniMaxM3DesktopUseAdapter
from lite.agents.models.minimax_m3.agent import MiniMaxM3DesktopUseAgent
from lite.core import LiteCUAMetadata, LiteSample
from lite.core.tools.extra_tools import LiteFinishToolSet
from lite.infer.serving import make_openai_chat_generate_fn, openai_chat_messages

register_all()


def _md():
    return LiteCUAMetadata(
        dims=(LiteCUAMetadata.Platform.DESKTOP, LiteCUAMetadata.TaskType.USE),
        extra_tool_schemas=LiteFinishToolSet.get_tool_schemas(include=["terminate"]),
    )


def _img(color, size=(1920, 1080)):
    return Image.new("RGB", size, color)


def _click(x, y, cid=None):
    call = {"type": "function", "function": {"name": "computer",
                                             "arguments": {"actions": [{"action": "click", "coordinate": [x, y]}]}}}
    if cid:
        call["id"] = cid
    return call


def _two_turn_sample() -> LiteSample:
    """Instruction + screenshot, one click (canonical [0, 1000]), its screenshot result, pending turn 2."""
    return LiteSample(
        messages=[
            {"role": "user", "content": [{"type": "text", "text": "Open the settings."}, {"type": "image", "index": 0}]},
            {"role": "assistant",
             "content": [{"type": "action_description", "text": "Click the gear icon."}],
             "tool_calls": [_click(500, 250, "call_0000")]},
            {"role": "tool", "tool_call_id": "call_0000", "content": [{"type": "image", "index": 1}]},
        ],
        images=[_img("red"), _img("blue")],
        metadata=_md(),
    )


def _agent(generate_fn=None):
    async def _none(**_):
        raise AssertionError("not called")
    return AgentRegistry.get("minimax_m3@desktop@use", generate_fn=generate_fn or _none, metadata=_md())


# -- registry ---------------------------------------------------------------


def test_registry_and_model_entry():
    assert isinstance(AgentAdapterRegistry.get("minimax_m3@desktop@use"), MiniMaxM3DesktopUseAdapter)
    assert isinstance(AgentAdapterRegistry.get("minimax_m3@browser@use"), MiniMaxM3DesktopUseAdapter)
    assert isinstance(_agent(), MiniMaxM3DesktopUseAgent)
    assert LOCAL_AGENTS["MiniMaxAI/MiniMax-M3.1-Flash"] == {"agent_id": "minimax_m3", "backends": ["openai"]}


# -- pixel frame --------------------------------------------------------------


@pytest.mark.parametrize("px,lite", [([644, 364], [500, 500]), ([0, 0], [0, 0]), ([1287, 727], [999, 999]),
                                     ([2000, -5], [1000, 0])])
def test_model_pixels_map_to_lite_grid(px, lite):
    space = MiniMaxM3DesktopActionSpace(frame=(1288, 728))
    calls = space.convert_tool_calls_from_agent([{"name": "computer_use",
                                                   "arguments": {"action": "left_click", "coordinate": px}}])
    assert calls[0]["function"] == {"name": "computer", "arguments": {"actions": [{"action": "click",
                                                                                   "coordinate": lite}]}}


@pytest.mark.parametrize("keys,lite", [(["ctrl+c"], ["ctrl", "c"]), (["ctrl+shift+Down"], ["ctrl", "shift", "down"]),
                                       (["ctrl", "s"], ["ctrl", "s"]), (["+"], ["+"]), (["ctrl++"], ["ctrl", "+"])])
def test_plus_joined_chords_in_a_key_list_are_split(keys, lite):
    space = MiniMaxM3DesktopActionSpace(frame=(1288, 728))
    calls = space.convert_tool_calls_from_agent([{"name": "computer_use", "arguments": {"action": "key", "keys": keys}}])
    assert calls[0]["function"]["arguments"]["actions"][0]["keys"] == lite


def test_history_calls_render_in_model_pixels():
    space = MiniMaxM3DesktopActionSpace(frame=(1288, 728))
    out = space.convert_tool_calls_to_agent([_click(500, 250)])
    assert out == [{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [644, 182]}}]


def test_adapter_frame_drives_space_and_tool_text():
    adapter = MiniMaxM3DesktopUseAdapter(metadata=_md(), resolution=(1932, 1092))
    assert adapter.action_space.frame == (1932, 1092)
    desc = adapter.openai_tools()[0]["function"]["description"]
    assert "The screen's resolution is 1932x1092." in desc
    assert "1000x1000" not in desc
    # screenshots are stretched to exactly that frame
    assert adapter.process_image(_img("red")).size == (1932, 1092)


def test_terminate_is_offered_inside_computer_use_not_as_a_separate_tool():
    tools = MiniMaxM3DesktopUseAdapter(metadata=_md()).openai_tools()
    assert [t["function"]["name"] for t in tools] == ["computer_use"]
    assert "terminate" in tools[0]["function"]["parameters"]["properties"]["action"]["enum"]


# -- request rendering --------------------------------------------------------


def test_render_is_an_openai_chat_with_structured_tool_calls():
    agent = _agent()
    sample = _two_turn_sample()
    processed = [agent.adapter.process_image(i) for i in sample.images]
    _, step_images, image_indices, prompt = agent._render_generation_inputs(sample, processed)
    body = json.loads(prompt)
    msgs = body["messages"]
    assert msgs[0] == {"role": "system", "content": [{"type": "text", "text": MINIMAX_USE_SYSTEM_PROMPT}]}
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool"]
    assistant = msgs[2]
    assert assistant["content"] == [{"type": "text", "text": "Action: Click the gear icon."}]
    assert assistant["tool_calls"] == [{"id": "call_0000", "type": "function", "function": {
        "name": "computer_use", "arguments": {"action": "left_click", "coordinate": [644, 182]}}}]
    assert msgs[3]["tool_call_id"] == "call_0000"
    assert body["tools"][0]["function"]["name"] == "computer_use"
    assert image_indices == (0, 1)
    assert [i.size for i in step_images] == [(1288, 728), (1288, 728)]

    chat = openai_chat_messages(msgs, step_images)
    assert chat[1]["content"][1]["type"] == "image_url"
    assert chat[1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert json.loads(chat[2]["tool_calls"][0]["function"]["arguments"]) == {"action": "left_click",
                                                                             "coordinate": [644, 182]}
    assert chat[3]["content"][0]["type"] == "image_url"


def test_no_raw_response_sidecar_is_kept():
    """The reply is server-parsed JSON, not template text: history renders canonically."""
    agent = _agent()
    assert agent.preserve_raw_response is False
    _, lite, err = agent._parse_generation_response(json.dumps({"content": "Action: Wait.", "tool_calls": [
        {"name": "computer_use", "arguments": {"action": "wait", "time": 2}}]}), call_id_start=0)
    assert err is None and "raw_response" not in lite
    out = agent.adapter.convert_message_to_agent(lite)
    assert out["content"] == [{"type": "text", "text": "Action: Wait."}]
    assert out["tool_calls"][0]["function"] == {"name": "computer_use", "arguments": {"action": "wait", "time": 2}}


# -- reply parsing -------------------------------------------------------------


def _parse(agent, reply: dict):
    return agent._parse_generation_response(json.dumps(reply), call_id_start=1)


def test_reply_with_tool_call_becomes_a_lite_click():
    agent = _agent()
    _, lite, err = _parse(agent, {"content": "Action: Click OK.", "reasoning_content": "OK is at the bottom.",
                                  "tool_calls": [{"name": "computer_use",
                                                  "arguments": "{\"action\": \"left_click\", \"coordinate\": [644, 364]}"}]})
    assert err is None
    assert lite["tool_calls"][0]["function"] == _click(500, 500)["function"]
    assert lite["tool_calls"][0]["id"] == "call_0001"
    assert lite["content"][0] == {"type": "action_description", "text": "Click OK."}
    assert lite["reasoning_content"] == "OK is at the bottom."


def test_terminate_call_maps_to_the_finish_tool():
    agent = _agent()
    _, lite, err = _parse(agent, {"content": "Action: Done.", "tool_calls": [
        {"name": "computer_use", "arguments": {"action": "terminate", "status": "success"}}]})
    assert err is None
    assert lite["tool_calls"][0]["function"] == {"name": "terminate", "arguments": {"status": "success"}}


def test_final_answer_without_tool_call_is_plain_text():
    agent = _agent()
    _, lite, err = _parse(agent, {"content": "The file is already saved.", "tool_calls": []})
    assert err is None
    assert "tool_calls" not in lite
    assert lite["content"] == [{"type": "text", "text": "The file is already saved."}]


@pytest.mark.parametrize("reply", [
    {"content": "<minimax:tool_call><invoke name=\"computer_use\"></invoke></minimax:tool_call>"},
    {"content": "Action: x", "tool_calls": [{"name": "computer_use", "arguments": "{not json"}]},
])
def test_unparsed_or_unreadable_calls_are_model_output_errors(reply):
    _, _, err = _parse(_agent(), reply)
    assert err


# -- openai backend -------------------------------------------------------------


@pytest.mark.asyncio
async def test_openai_generate_fn_round_trip():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": "Action: Click.", "reasoning_content": "think",
            "tool_calls": [{"id": "x", "type": "function", "function": {
                "name": "computer_use", "arguments": "{\"action\": \"left_click\", \"coordinate\": [10, 20]}"}}]}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3}})

    gen = make_openai_chat_generate_fn("http://srv:8000", "MiniMaxAI/MiniMax-M3.1-Flash",
                                       {"temperature": 1.0, "top_p": 0.95, "top_k": -1, "max_new_tokens": 64},
                                       api_key="tok", transport=httpx.MockTransport(handler))
    agent = _agent(gen)
    sample = _two_turn_sample()
    processed = [agent.adapter.process_image(i) for i in sample.images]
    result = await agent._predict_with_details(sample, processed_images=processed, call_id_start=1)
    await gen.close()

    assert seen["url"] == "http://srv:8000/v1/chat/completions"
    assert seen["auth"] == "Bearer tok"
    body = seen["body"]
    assert body["model"] == "MiniMaxAI/MiniMax-M3.1-Flash"
    assert body["temperature"] == 1.0 and body["top_p"] == 0.95 and body["max_tokens"] == 64
    assert "top_k" not in body
    assert body["tool_choice"] == "auto" and body["tools"][0]["function"]["name"] == "computer_use"
    assert sum(p.get("type") == "image_url" for m in body["messages"] for p in m["content"]) == 2
    assert result.model_output_error is None
    assert result.lite_message["tool_calls"][0]["function"] == _click(8, 27)["function"]
    assert result.step.status == "completed"


@pytest.mark.asyncio
async def test_openai_generate_fn_context_overflow_is_a_truncated_turn():
    def handler(request):
        return httpx.Response(400, json={"error": {"message": "This model's maximum context length is 131072 tokens."}})

    gen = make_openai_chat_generate_fn("http://srv:8000/v1", "m", {}, transport=httpx.MockTransport(handler))
    out = await gen(prompt=json.dumps({"messages": [{"role": "user", "content": "hi"}]}), images=[])
    await gen.close()
    assert out["finish_reason"] == "length"
    assert json.loads(out["response"]) == {"content": ""}
