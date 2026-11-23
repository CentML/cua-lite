"""MiniMax-M3.1-Flash adapter: Qwen3.8's desktop surface over the OpenAI chat API.

What it shares with :class:`~lite.agents.models.qwen3_8.adapter.Qwen3_8DesktopUseAdapter`:
the ``computer_use`` action enum and finish actions, the ``Action:`` + one tool
call response format, and the Qwen3.5 history protocol (every turn's text, the
newest screenshots folded at 4).

What differs, because MiniMax-M3.1-Flash is served by vLLM with its own
``minimax_m3`` tool-call and reasoning parsers and a chat template that renders
tools and tool calls in MiniMax's own syntax:

* the turn is rendered as an OpenAI chat request, not a prompt string: a system
  message with the response format (no tools section; the template writes the
  tools), assistant turns with structured ``tool_calls`` (each with the call id
  its ``role: tool`` result answers), and the tool schemas next to the messages
  (:meth:`openai_tools`);
* the reply arrives already parsed by the server (content, reasoning, tool
  calls) and is passed to :meth:`parse_raw_assistant_response` as JSON by the
  ``openai`` generate function in :mod:`lite.infer.serving`;
* coordinates are pixels of the image the model is shown (see
  :mod:`lite.agents.models.minimax_m3.action_space`), so every screenshot is
  resized to exactly :attr:`resolution`, a size vLLM's MiniMax processor keeps
  as sent (both sides multiples of its 28-pixel grid: 1288x728 for 16:9
  screens, 1196 image tokens each).
"""

from __future__ import annotations

import copy
import dataclasses
import json
from typing import Any, ClassVar

from lite.agents.core.action_space import BaseActionSpace
from lite.agents.models.minimax_m3.action_space import (
    QWEN_GRID_TEXT,
    MiniMaxM3DesktopActionSpace,
    frame_text,
)
from lite.agents.models.qwen3_5.protocol import Qwen3_5HistoryProtocol
from lite.agents.models.qwen3_8.adapter import Qwen3_8DesktopUseAdapter
from lite.agents.types import AgentMessage
from lite.core import LiteMessage
from lite.core.messages.final import mark_model_output_error
from lite.core.tools.calls import tool_call_id
from lite.core.tools.extra_tools import LiteFinishToolSet

#: Qwen3.8's response format with the tool-call syntax left to the chat
#: template, which states it (cua-harbor's ``minimax`` entry uses the same text).
MINIMAX_USE_SYSTEM_PROMPT = """# Response format

For normal UI interaction steps:
1) Action: a short imperative describing what to do in the UI.
2) A single tool call.

For terminal steps, you may either:
- output a final natural-language response with no tool call, or
- use a terminal tool call such as call_user or terminate.

Rules:
- For non-terminal UI steps, output exactly in the order: Action, tool call.
- Be brief: one sentence for Action.
- Do not output anything after a tool call.
- Use call_user when you need user information or confirmation.
- Use terminate when you want to explicitly end the task with a success or failure status.
- If the task is infeasible, say so explicitly in the response."""

#: Pieces of MiniMax's own tool-call syntax. Seeing one in the content means the
#: server's tool parser did not take the call, so the turn is a model-output
#: error rather than a final answer.
_UNPARSED_CALL_MARKERS = ("<minimax:tool_call>", "</minimax:tool_call>", "<invoke name=", "[e~[")

#: Default frame: 1920x1080 and 1280x720 desktops scaled to vLLM's 28-pixel grid.
DEFAULT_FRAME = (1288, 728)


@dataclasses.dataclass
class MiniMaxM3DesktopUseAdapter(Qwen3_8DesktopUseAdapter, key=r"minimax_m3@(desktop|browser)@use"):
    """Desktop+browser ``use`` (multi-step rollout) for MiniMax-M3.1-Flash."""

    action_space: BaseActionSpace = dataclasses.field(default_factory=MiniMaxM3DesktopActionSpace)
    protocol: Qwen3_5HistoryProtocol = dataclasses.field(default_factory=Qwen3_5HistoryProtocol)
    system_prompt: str | None = MINIMAX_USE_SYSTEM_PROMPT
    # The chat template renders the tools from the request's ``tools``.
    render_tools_section: bool = False
    # Exact stretch to the pixel frame the model clicks in; no Qwen smart_resize.
    resolution: tuple[int, int] | None = DEFAULT_FRAME
    smart_resize_enabled: bool = False
    natively_rendered_extra_tool_names: ClassVar[frozenset[str]] = LiteFinishToolSet.get_tool_names()

    def __post_init__(self):
        super().__post_init__()
        if self.resolution is None:
            raise ValueError("MiniMaxM3DesktopUseAdapter needs a resolution: the model writes pixels of the image it sees")
        self.resolution = (int(self.resolution[0]), int(self.resolution[1]))
        if isinstance(self.action_space, MiniMaxM3DesktopActionSpace):
            self.action_space.frame = self.resolution

    # -- request side -------------------------------------------------------

    def openai_tools(self) -> list[dict[str, Any]]:
        """The OpenAI ``tools`` of this turn: the schemas Qwen3.8 would list in
        its ``<tools>`` block, with the screen size stated in this frame's pixels."""
        tools = copy.deepcopy(self._tool_schemas_for_tools_section())
        for tool in tools:
            fn = tool.get("function") if isinstance(tool, dict) else None
            if isinstance(fn, dict) and isinstance(fn.get("description"), str):
                fn["description"] = fn["description"].replace(QWEN_GRID_TEXT, frame_text(self.resolution))
        return tools

    def _convert_message_to_agent(self, message: LiteMessage, **kwargs) -> dict[str, Any]:
        """Assistant turns become ``Action: ...`` text plus structured OpenAI
        ``tool_calls``; every other message passes through (``role: tool``
        results keep their ``tool_call_id``)."""
        result = copy.deepcopy(message)
        if result.get("role") != "assistant":
            return result

        lite_calls = result.pop("tool_calls", None) or []
        content = message.get("content") or []
        lines = [f"Action: {p['text']}" for p in content if p.get("type") == "action_description" and p.get("text")]
        if not lines:
            lines = [p["text"] for p in content if p.get("type") == "text" and p.get("text")]
        result["content"] = [{"type": "text", "text": "\n".join(lines)}] if lines else []

        if lite_calls:
            agent_calls = self._tool_calls_to_agent_ordered(lite_calls)
            ids = [tool_call_id(c) or f"call_{i:04d}" for i, c in enumerate(lite_calls)]
            calls = []
            for j, call in enumerate(agent_calls):
                cid = ids[j] if j < len(ids) else f"{ids[-1]}_{j}"
                calls.append({"id": cid, "type": "function",
                              "function": {"name": call["name"], "arguments": call["arguments"]}})
            result["tool_calls"] = calls
        result.pop("reasoning_content", None)
        return result

    # -- response side ------------------------------------------------------

    def parse_raw_assistant_response(self, response: str, **kwargs) -> AgentMessage:
        """Turn the ``openai`` backend's JSON reply into an agent message.

        ``response`` is ``{"content", "reasoning_content", "tool_calls": [{"name",
        "arguments"}]}`` as parsed by the server. Arguments that are not a JSON
        object, and MiniMax call syntax left in the content, are model-output
        errors.
        """
        result: AgentMessage = {"role": "assistant"}
        try:
            reply = json.loads(response)
            if not isinstance(reply, dict):
                raise ValueError("not an object")
        except ValueError:
            reply = {"content": response}

        reasoning = reply.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning.strip():
            result["reasoning_content"] = reasoning.strip()

        calls: list[dict[str, Any]] = []
        for raw in reply.get("tool_calls") or []:
            name = raw.get("name") if isinstance(raw, dict) else None
            args = raw.get("arguments") if isinstance(raw, dict) else None
            if isinstance(args, str):
                try:
                    args = json.loads(args) if args.strip() else {}
                except ValueError:
                    args = None
            if not isinstance(name, str) or not name or not isinstance(args, dict):
                mark_model_output_error(result, f"tool call with unreadable name or arguments: {raw!r:.200}")
                continue
            calls.append({"name": name, "arguments": args})
        if calls:
            result["tool_calls"] = calls

        text = reply.get("content")
        text = text.strip() if isinstance(text, str) else ""
        if text and any(m in text for m in _UNPARSED_CALL_MARKERS):
            mark_model_output_error(result, "MiniMax tool-call markup the server did not parse")
        if text:
            result["content"] = [{"type": "text", "text": text}]
        return result
