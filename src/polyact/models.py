"""Which convention each model uses, and one call that applies it.

    from polyact import Screen, parse_any

    actions = parse_any("ByteDance-Seed/UI-TARS-1.5-7B", response_text, Screen(1920, 1080))

A response has two independent properties. The **envelope** is how the action
is packaged — a Responses item, a Messages block, a Chat Completions tool call,
a line of text — and it can be read off the payload. The **convention** is what
the numbers mean and how a text answer is written, and it cannot: UI-TARS 1.0
and UI-TARS-1.5 produce the same string and mean different places by it.

So :func:`parse_any` works the envelope out from the payload's shape and takes
the convention from this table. Every entry cites where its convention is
documented; the long form is ``docs/MODEL_CONVENTIONS.md``.

An id that is not in the table raises :class:`UnknownModelError`. It does not
fall back to a guess, because the failure a wrong guess produces is the one
this library exists to prevent: clicks that land in the wrong place, and
nothing raised.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .coordinates import CoordinateSpace, FixedGrid, Resize, Screen
from .providers.anthropic import parse_anthropic
from .providers.chat_completions import message_text, parse_chat_completions
from .providers.cogagent import parse_cogagent
from .providers.gemini import parse_gemini
from .providers.glm import parse_glm
from .providers.json_action import parse_json_actions
from .providers.openai_responses import parse_openai_responses
from .providers.pyautogui import parse_pyautogui
from .providers.qwen_xml import parse_xml_tool_calls
from .providers.ui_tars import parse_ui_tars
from .schema import NormalizedAction

_TEXT_PARSERS: dict[str, Callable[..., list[NormalizedAction]]] = {
    "tool_call": parse_xml_tool_calls,
    "ui_tars": parse_ui_tars,
    "pyautogui": parse_pyautogui,
    "glm": parse_glm,
    "cogagent": parse_cogagent,
    "json": parse_json_actions,
}

# The pixel budgets checkpoints are documented with, as visual tokens x 28 x 28.
QWEN25 = Resize(factor=28, min_pixels=3136, max_pixels=12845056)
UI_TARS_15 = Resize(factor=28, min_pixels=100 * 28 * 28, max_pixels=16384 * 28 * 28)


class UnknownModelError(LookupError):
    """The model id is not in the registry, so its convention is not known."""


@dataclass(frozen=True)
class ModelSpec:
    """One model family's convention.

    ``text_format`` names the parser used when the action arrives as text:
    ``tool_call``, ``ui_tars``, ``pyautogui``, ``glm``, ``cogagent`` or ``json``.
    """

    family: str
    text_format: str
    space: CoordinateSpace
    source: str
    resize: Resize | None = None
    grid: FixedGrid | None = None
    note: str = ""

    def __post_init__(self) -> None:
        if self.text_format not in _TEXT_PARSERS:
            raise ValueError(f"unknown text format {self.text_format!r}")
        if self.space == CoordinateSpace.RESIZED_PIXEL and self.resize is None:
            raise ValueError(f"{self.family}: resized_pixel needs a resize")
        if not self.source.strip():
            raise ValueError(f"{self.family}: a convention without a source is folklore")


_P, _N1000, _N999, _N1, _RP = (
    CoordinateSpace.PIXEL,
    CoordinateSpace.NORMALIZED_1000,
    CoordinateSpace.NORMALIZED_999,
    CoordinateSpace.NORMALIZED_1,
    CoordinateSpace.RESIZED_PIXEL,
)

_OPENAI = ModelSpec(
    "openai", "tool_call", _P,
    "https://developers.openai.com/api/docs/guides/tools-computer-use",
    note="Pixels of the screenshot sent. Pass image= when it was downscaled.",
)
_ANTHROPIC = ModelSpec(
    "anthropic", "tool_call", _P,
    "https://platform.claude.com/docs/en/agents-and-tools/tool-use/computer-use-tool",
    note="Pixels of the screenshot sent. Pass image= when it was downscaled.",
)
_GEMINI = ModelSpec(
    "gemini", "tool_call", _N1000,
    "https://ai.google.dev/gemini-api/docs/computer-use",
)
_QWEN25 = ModelSpec(
    "qwen2.5-vl", "tool_call", _RP,
    "https://github.com/QwenLM/Qwen3-VL/blob/465b320d4bc365782513d500940ec76e8e06bfb9/cookbooks/computer_use.ipynb",
    resize=QWEN25,
)
_QWEN3 = ModelSpec(
    "qwen3-vl", "tool_call", _N1000,
    "https://github.com/QwenLM/Qwen3-VL/blob/main/cookbooks/computer_use.ipynb",
    note="The computer-use cookbook divides by 1000. The mobile cookbook in the same "
         "repository divides by 999; pass space=NORMALIZED_999 for that prompt.",
)
_FARA = ModelSpec(
    "fara-7b", "tool_call", _RP,
    "https://github.com/microsoft/fara/blob/main/src/fara/fara_7b/fara_agent.py",
    resize=QWEN25,
    note="1428x896 is what the default 1440x900 viewport resizes to, not a fixed canvas.",
)
_FARA15 = ModelSpec(
    "fara1.5", "tool_call", _N1000,
    "https://github.com/microsoft/fara/blob/main/src/fara/agents/coord_spaces.py",
)
_GUI_OWL15 = ModelSpec(
    "gui-owl-1.5", "tool_call", _N1000,
    "https://github.com/X-PLUG/MobileAgent/blob/main/Mobile-Agent-v3.5/README.md",
)
_MAI_UI = ModelSpec(
    "mai-ui", "tool_call", _N999,
    "https://github.com/Tongyi-MAI/MAI-UI/blob/main/MAI-UI/src/mai_naivigation_agent.py",
)
_JEDI = ModelSpec(
    "jedi", "tool_call", _RP,
    "https://huggingface.co/xlangai/Jedi-7B-1080p",
    resize=Resize(factor=28, min_pixels=12544, max_pixels=2116800),
)
_UI_TARS_10 = ModelSpec(
    "ui-tars-1.0", "ui_tars", _N1000,
    "https://github.com/bytedance/UI-TARS/blob/main/README_v1.md",
)
_UI_TARS_15 = ModelSpec(
    "ui-tars-1.5", "ui_tars", _RP,
    "https://github.com/bytedance/UI-TARS/blob/main/README_coordinates.md",
    resize=UI_TARS_15,
)
_OPENCUA = ModelSpec(
    "opencua", "pyautogui", _RP,
    "https://huggingface.co/xlangai/OpenCUA-7B",
    resize=QWEN25,
)
_AGUVIS = ModelSpec(
    "aguvis", "pyautogui", _N1,
    "https://github.com/xlang-ai/OSWorld/blob/main/mm_agents/aguvis_agent.py",
)
_HOLO1 = ModelSpec(
    "holo1", "json", _RP,
    "https://huggingface.co/Hcompany/Holo1-7B",
    resize=Resize(factor=28, min_pixels=3136, max_pixels=1003520),
)
_HOLO15 = ModelSpec(
    "holo1.5", "json", _RP,
    "https://github.com/hcompai/hai-cookbook/blob/main/holo1_5/holo_1_5_quickstart.ipynb",
    resize=Resize(factor=28, min_pixels=3136, max_pixels=3686400),
)
_HOLO2 = ModelSpec(
    "holo2", "json", _N1000,
    "https://github.com/hcompai/hai-cookbook/blob/main/holo2/holo_2_localization_huggingface.ipynb",
)
_SHOWUI = ModelSpec(
    "showui", "json", _N1,
    "https://huggingface.co/showlab/ShowUI-2B",
)
_GLM = ModelSpec(
    "glm-v", "glm", _N1000,
    "https://github.com/zai-org/GLM-V/blob/main/examples/gui-agent/glm-45v/agent.md",
)
_COGAGENT = ModelSpec(
    "cogagent", "cogagent", _N1000,
    "https://github.com/zai-org/CogAgent/blob/main/Action_space_en.md",
)

# Exact ids, lower-cased. Hugging Face names and the hosted names that are
# documented; an id is added here only with a source for its convention.
_EXACT: dict[str, ModelSpec] = {
    "computer-use-preview": _OPENAI,
    "microsoft/fara-7b": _FARA,
    "bytedance-seed/ui-tars-1.5-7b": _UI_TARS_15,
    "bytedance-seed/ui-tars-2b-sft": _UI_TARS_10,
    "bytedance-seed/ui-tars-7b-sft": _UI_TARS_10,
    "bytedance-seed/ui-tars-72b-sft": _UI_TARS_10,
    "bytedance-seed/ui-tars-7b-dpo": _UI_TARS_10,
    "bytedance-seed/ui-tars-72b-dpo": _UI_TARS_10,
    "bytedance-research/ui-tars-2b-sft": _UI_TARS_10,
    "bytedance-research/ui-tars-7b-dpo": _UI_TARS_10,
    "bytedance-research/ui-tars-72b-dpo": _UI_TARS_10,
    "xlangai/opencua-7b": _OPENCUA,
    "xlangai/opencua-32b": _OPENCUA,
    "xlangai/opencua-72b": _OPENCUA,
    "xlangai/aguvis-7b-720p": _AGUVIS,
    "xlangai/jedi-3b-1080p": _JEDI,
    "xlangai/jedi-7b-1080p": _JEDI,
    "tongyi-mai/mai-ui-2b": _MAI_UI,
    "tongyi-mai/mai-ui-8b": _MAI_UI,
    "hcompany/holo1-7b": _HOLO1,
    "hcompany/holo1.5-7b": _HOLO15,
    "showlab/showui-2b": _SHOWUI,
    "zai-org/glm-4.5v": _GLM,
    "cogagent-9b-20241220": _COGAGENT,
}

# Families, matched on the start of the id. Order matters where one prefix
# contains another: `microsoft/fara1.5` must be tried before nothing else
# claims it, and Qwen2.5 and Qwen3 share everything but the number.
_PREFIXES: tuple[tuple[str, ModelSpec], ...] = (
    ("openai/", _OPENAI),
    ("gpt-", _OPENAI),
    ("anthropic/", _ANTHROPIC),
    ("claude-", _ANTHROPIC),
    ("google/gemini", _GEMINI),
    ("gemini-", _GEMINI),
    ("qwen/qwen2.5-vl", _QWEN25),
    ("qwen/qwen3-vl", _QWEN3),
    ("microsoft/fara1.5", _FARA15),
    ("mplug/gui-owl-1.5", _GUI_OWL15),
    ("hcompany/holo2", _HOLO2),
    ("zai-org/glm-4.1v", _GLM),
)


def lookup(model_id: str) -> ModelSpec:
    """The convention for a model id, or :class:`UnknownModelError`.

    Matching ignores case and an OpenRouter variant suffix such as ``:free``.
    A bare name with no organisation is tried against the exact ids as well.
    """
    key = (model_id or "").strip().lower().split(":", 1)[0]
    if key in _EXACT:
        return _EXACT[key]
    tail = key.rsplit("/", 1)[-1]
    if tail in _EXACT:
        return _EXACT[tail]
    # A bare name, or the same checkpoint under another organisation. Taken
    # only when every listed id with that name agrees on the convention.
    same_name = {spec for known, spec in _EXACT.items() if known.rsplit("/", 1)[-1] == tail}
    if len(same_name) == 1:
        return same_name.pop()
    for prefix, spec in _PREFIXES:
        if key.startswith(prefix):
            return spec
    raise UnknownModelError(
        f"no convention recorded for model {model_id!r}. polyact does not guess a "
        "coordinate space: call the parser for its format directly and pass space= "
        "(and resize= for a Qwen2.5-VL based checkpoint), or add the model with its "
        "source to polyact/models.py. Known families: "
        + ", ".join(sorted({spec.family for spec in known_models().values()}))
    )


def known_models() -> dict[str, ModelSpec]:
    """Every id and prefix in the registry. Prefixes end in ``*``."""
    table = dict(_EXACT)
    table.update({f"{prefix}*": spec for prefix, spec in _PREFIXES})
    return table


def parse_any(
    model_id: str,
    payload: dict | str,
    screen: Screen,
    *,
    image: Screen | None = None,
    space: CoordinateSpace | None = None,
    resize: Resize | None = None,
    grid: FixedGrid | None = None,
) -> list[NormalizedAction]:
    """Parse a response from ``model_id``, whatever it arrived in.

    ``payload`` is the raw response: a dict from any of the supported APIs, or
    the model's text. ``image`` is the size of the screenshot that was sent,
    for the hosted APIs, when it was downscaled from ``screen``.

    ``space``, ``resize`` and ``grid`` override the registry. They are for a
    deployment that differs from the documented one — a server configured with
    a smaller ``max_pixels`` changes the resized image and with it every
    coordinate — not for making an unknown model parse.
    """
    spec = lookup(model_id)
    space = space or spec.space
    resize = resize or spec.resize
    grid = grid or spec.grid
    text_parser = _TEXT_PARSERS[spec.text_format]
    provider = spec.family

    if isinstance(payload, str):
        return text_parser(payload, screen, space=space, provider=provider,
                           grid=grid, resize=resize)
    if not isinstance(payload, dict):
        raise TypeError(f"payload must be a dict or a str, got {type(payload).__name__}")

    if isinstance(payload.get("output"), list):
        return parse_openai_responses(payload, screen, image=image, space=space,
                                      grid=grid, resize=resize)
    if "candidates" in payload or "steps" in payload or (
        isinstance(payload.get("content"), dict) and "parts" in payload["content"]
    ):
        return parse_gemini(payload, screen)
    if "choices" in payload or isinstance(payload.get("message"), dict):
        return parse_chat_completions(payload, screen, space=space, grid=grid, resize=resize,
                                      provider=provider, text_parser=text_parser)
    if isinstance(payload.get("content"), list):
        return parse_anthropic(payload, screen, image=image, space=space,
                               grid=grid, resize=resize)
    raise ValueError(
        "payload is not a shape polyact recognises: expected a Responses API body "
        "('output'), a Messages API body ('content'), a Gemini body ('candidates' or "
        "'steps'), a Chat Completions body ('choices' or 'message'), or the model's text"
    )


__all__ = [
    "QWEN25",
    "UI_TARS_15",
    "ModelSpec",
    "UnknownModelError",
    "known_models",
    "lookup",
    "message_text",
    "parse_any",
]
