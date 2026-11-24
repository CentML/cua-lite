"""MiniMax-M3.1-Flash action space: Qwen3.8's ``computer_use`` tool in pixel coordinates.

MiniMax publishes no computer-use action space of its own, so the family reuses
:class:`~lite.agents.models.qwen3_8.action_space.Qwen3_8DesktopActionSpace`
(19 action values, ``call_user`` / ``terminate`` finish actions). The one
difference is the coordinate frame: told the Qwen 0-1000 grid, MiniMax-M3.1-Flash
still clicks in pixels of the image it is shown (measured in cua-harbor's
``minimax`` model entry: 59 of 60 grounding hits read as pixels, 60 of 60 when
the tool text states the image size). So the tool text states the shown image
size and coordinates are converted between that pixel frame and CUA-Lite's
canonical ``[0, 1000]`` space here, in both directions.

The frame is the size of the screenshot the adapter sends
(:attr:`MiniMaxM3DesktopUseAdapter.resolution`); the adapter keeps the two in
sync.
"""

from __future__ import annotations

import copy
import dataclasses
import math
from typing import Any

from lite.agents.models.qwen3_8.action_space import Qwen3_8DesktopActionSpace
from lite.core.tools.action_space.keys import _split_plus_chord

#: Qwen3.8 actions whose ``keys`` list MiniMax fills with ``+``-joined chords.
KEY_ACTIONS = frozenset({"key", "key_down", "key_up"})

#: The text Qwen3.8's tool description uses for its normalized grid; the
#: adapter replaces it with the pixel size of the image the model is shown.
QWEN_GRID_TEXT = "The screen's resolution is 1000x1000."

#: CUA-Lite's canonical coordinate range (both axes).
LITE_SCALE = 1000


def _round_half_away(v: float) -> int:
    return int(math.floor(v + 0.5)) if v >= 0 else -int(math.floor(-v + 0.5))


def _is_xy(value: Any) -> bool:
    return (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value)
    )


def frame_text(frame: tuple[int, int]) -> str:
    """The tool-description sentence for a pixel frame."""
    return f"The screen's resolution is {frame[0]}x{frame[1]}."


@dataclasses.dataclass
class MiniMaxM3DesktopActionSpace(Qwen3_8DesktopActionSpace, key=r"minimax_m3@(desktop|browser)"):
    """Qwen3.8's desktop/browser action space with pixel coordinates.

    ``frame`` is ``(width, height)`` of the image the model sees. A model
    coordinate ``(x, y)`` maps to CUA-Lite ``(x * 1000 / width, y * 1000 /
    height)``, rounded half away from zero and clamped to ``[0, 1000]``; the
    reverse mapping renders history calls back into the model's pixels.
    """

    frame: tuple[int, int] = (1288, 728)

    @staticmethod
    def _split_chords(call: dict[str, Any]) -> dict[str, Any]:
        """``keys: ["ctrl+c"]`` -> ``["ctrl", "c"]``.

        MiniMax-M3.1-Flash writes a chord as one list element; CUA-Lite splits
        ``+`` chords only in a string and rejects them inside a list (seen as
        ``unknown key token 'ctrl+c'`` failures in the first end-to-end run).
        """
        args = call.get("arguments")
        if not isinstance(args, dict) or args.get("action") not in KEY_ACTIONS:
            return call
        keys = args.get("keys")
        def chord(k: Any) -> bool:
            return isinstance(k, str) and "+" in k and k.strip() != "+"

        if not isinstance(keys, list) or not any(chord(k) for k in keys):
            return call
        split: list[Any] = []
        for k in keys:
            split.extend(_split_plus_chord(k) if chord(k) else [k])
        out = copy.deepcopy(call)
        out["arguments"]["keys"] = split
        return out

    def _scale_call(self, call: dict[str, Any], to_lite: bool) -> dict[str, Any]:
        args = call.get("arguments")
        if not isinstance(args, dict) or not _is_xy(args.get("coordinate")):
            return call
        w, h = self.frame
        x, y = args["coordinate"]
        if to_lite:
            xy = [
                min(LITE_SCALE, max(0, _round_half_away(x * LITE_SCALE / w))),
                min(LITE_SCALE, max(0, _round_half_away(y * LITE_SCALE / h))),
            ]
        else:
            xy = [
                min(w - 1, max(0, _round_half_away(x * w / LITE_SCALE))),
                min(h - 1, max(0, _round_half_away(y * h / LITE_SCALE))),
            ]
        out = copy.deepcopy(call)
        out["arguments"]["coordinate"] = xy
        return out

    # Scaling lives on the plural entry points: the parent's per-call hooks
    # recurse into action-batch children, so a per-call override would scale
    # a child twice.

    def convert_tool_calls_to_agent(self, tool_calls: list[dict[str, Any]], **kwargs: Any) -> list[Any]:
        """Canonical calls -> Qwen3.8 ``computer_use`` calls in this frame's pixels."""
        return [self._scale_call(c, to_lite=False) for c in super().convert_tool_calls_to_agent(tool_calls, **kwargs)]

    def convert_tool_calls_from_agent(self, agent_tool_calls: list[Any], **kwargs: Any) -> list[dict[str, Any]]:
        """Model calls in pixels -> canonical calls in ``[0, 1000]``."""
        scaled = [
            self._scale_call(self._split_chords(c), to_lite=True) if isinstance(c, dict) else c
            for c in agent_tool_calls
        ]
        return super().convert_tool_calls_from_agent(scaled, **kwargs)
