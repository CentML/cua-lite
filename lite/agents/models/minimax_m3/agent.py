"""MiniMax-M3.1-Flash agent: builds an OpenAI chat request instead of a prompt string.

``build_generation_prompt`` returns the request body (``messages`` with
``{"type": "image", "index": i}`` parts, and ``tools``) as JSON. The
``openai`` generate function (:func:`lite.infer.serving.make_openai_chat_generate_fn`)
binds the screenshots to those parts in message order, posts to
``/v1/chat/completions`` and returns the server-parsed reply as JSON, which
:meth:`MiniMaxM3DesktopUseAdapter.parse_raw_assistant_response` reads. The
step's recorded ``prompt`` is that request body, so a trajectory shows exactly
what was sent (images by index).

Usage::

    agent = AgentRegistry.get("minimax_m3@desktop@use", generate_fn=make_openai_chat_generate_fn(...))
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from lite.agents.core.agent.base import AutoAdapterAgent


@dataclass
class MiniMaxM3DesktopUseAgent(AutoAdapterAgent, key=r"minimax_m3@(desktop|browser)@use"):
    """Desktop/browser GUI-use registry entry."""

    # The raw reply is the server's parsed JSON, not chat-template text, so it
    # cannot be replayed byte-exact: history turns always render canonically.
    preserve_raw_response: bool = False

    def build_generation_prompt(self, messages: list[dict[str, Any]]) -> str:
        return json.dumps({"messages": messages, "tools": self.adapter.openai_tools()}, ensure_ascii=False, default=str)
