# Model conventions

What each computer-use model writes, what its numbers mean, and where that is
documented. Every row was read from the linked source on 2026-12-17.

Two columns decide whether a model is in `polyact.models`:

- **Verified** means the output format and the coordinate conversion are both
  stated by the model's own documentation or reference code.
- **Registered** means `parse_any` accepts the id. A convention that is not
  verified is not registered.

A convention is per checkpoint, not per vendor. UI-TARS 1.0 and UI-TARS-1.5
write the same string and mean different places by it. Qwen2.5-VL and Qwen3-VL
do the same.

## Coordinate spaces

| Space | Rule | Used by |
|---|---|---|
| `pixel` | the value is a pixel of the screenshot that was sent | OpenAI, Anthropic |
| `normalized_1000` | `value / 1000 * dimension` | Gemini, Qwen3-VL, UI-TARS 1.0, Fara1.5, GUI-Owl 1.5, GLM-4.1V/4.5V, CogAgent, Holo2 |
| `normalized_999` | `value / 999 * dimension` | MAI-UI, the Qwen3-VL mobile cookbook |
| `normalized_1` | `value * dimension` | Aguvis, ShowUI |
| `resized_pixel` | `value / resized_dimension * dimension` | Qwen2.5-VL, UI-TARS-1.5, OpenCUA, Fara-7B, Holo1, Holo1.5, Jedi |
| `fixed_grid` | `value / grid_dimension * dimension` | a screenshot the caller downscaled to a known size |

`resized_pixel` needs the size of the image the model's processor produced.
That size is `smart_resize(height, width, factor, min_pixels, max_pixels)`, and
the three numbers belong to the checkpoint. A 3840x2160 screenshot is a
3836x2156 image under Qwen2.5-VL's budget and a 1316x728 image under Holo1's.

The reference implementations convert back with `int()`, `round()` or no
rounding at all, depending on the repository. polyact rounds, sending an exact
half to the even pixel, and publishes the unrounded value as `exact` in
`conformance/coordinates.json`.

## Hosted APIs

| Model | Format | Space | Verified | Registered | Source |
|---|---|---|---|---|---|
| OpenAI computer use | Responses `computer_call` with `actions[]`; the preview tool sends one `action` | `pixel` of the screenshot sent | yes | `gpt-*`, `openai/*`, `computer-use-preview` | [guide](https://developers.openai.com/api/docs/guides/tools-computer-use) |
| Anthropic computer use | Messages `tool_use`. `computer_toolset_20260801` puts the action in `name` with `toolset_name: "computer"`. Earlier tool versions use `name: "computer"` and `input.action` | `pixel` of the screenshot sent | yes | `claude-*`, `anthropic/*` | [guide](https://platform.claude.com/docs/en/agents-and-tools/tool-use/computer-use-tool) |
| Gemini computer use | `functionCall` parts, or Interactions `steps[]` of type `function_call`. Two vocabularies: `click_at`, `type_text_at`, … and `click`, `type`, `hotkey`, … | `normalized_1000` for every action that takes a point | yes | `gemini-*`, `google/gemini*` | [guide](https://ai.google.dev/gemini-api/docs/computer-use) |
| Chat Completions (OpenAI, OpenRouter, vLLM, Ollama) | `choices[].message.tool_calls[].function`; `arguments` is a JSON string, or an object from Ollama | the model's own | yes | by model id | [reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create), [Ollama](https://github.com/ollama/ollama/blob/main/docs/api.md) |
| Amazon Nova Act | the SDK runs the loop; no raw action output is documented | — | no | no | [docs](https://docs.aws.amazon.com/nova-act/) |

Both OpenAI and Anthropic tell callers to downscale large screenshots. The
answer is then in pixels of the downscaled image. Pass `image=Screen(w, h)`
with the size that was sent and the parser scales back to the real screen.

Anthropic's other toolsets reuse member names such as `left_click` and have
their own coordinate frame. `parse_anthropic` returns those as `UNKNOWN` with
no point.

## Qwen and models built on it

All of these write `<tool_call>{"name": ..., "arguments": {...}}</tool_call>`
in the assistant text. The action is `arguments.action`; `name` is the tool,
`computer_use` or `mobile_use`.

| Model | Space | Resize | Verified | Registered | Source |
|---|---|---|---|---|---|
| Qwen2.5-VL | `resized_pixel` | 28 / 3136 / 12845056 | yes | `Qwen/Qwen2.5-VL*` | [cookbook](https://github.com/QwenLM/Qwen3-VL/blob/465b320d4bc365782513d500940ec76e8e06bfb9/cookbooks/computer_use.ipynb) |
| Qwen3-VL, computer use | `normalized_1000` | none needed | yes | `Qwen/Qwen3-VL*` | [cookbook](https://github.com/QwenLM/Qwen3-VL/blob/main/cookbooks/computer_use.ipynb) |
| Qwen3-VL, mobile cookbook | `normalized_999` | none needed | yes | override `space=` | [cookbook](https://github.com/QwenLM/Qwen3-VL/blob/main/cookbooks/mobile_agent.ipynb) |
| Fara-7B | `resized_pixel` | 28 / 3136 / 12845056 | yes | `microsoft/Fara-7B` | [fara_agent.py](https://github.com/microsoft/fara/blob/main/src/fara/fara_7b/fara_agent.py) |
| Fara1.5 | `normalized_1000` | none needed | yes | `microsoft/Fara1.5*` | [coord_spaces.py](https://github.com/microsoft/fara/blob/main/src/fara/agents/coord_spaces.py) |
| GUI-Owl 1.5 | `normalized_1000` | none needed | yes | `mPLUG/GUI-Owl-1.5*` | [README](https://github.com/X-PLUG/MobileAgent/blob/main/Mobile-Agent-v3.5/README.md) |
| GUI-Owl 7B / 32B | `resized_pixel` | mobile 28 / 3136 / 10035200, desktop 28 / 78400 / 10035200 | format yes; the budget depends on the prompt | no | [model card](https://huggingface.co/mPLUG/GUI-Owl-7B) |
| MAI-UI 2B / 8B | `normalized_999` | none needed | yes | `Tongyi-MAI/MAI-UI-2B`, `-8B` | [agent](https://github.com/Tongyi-MAI/MAI-UI/blob/main/MAI-UI/src/mai_naivigation_agent.py) |
| Jedi 3B / 7B | `resized_pixel` | 28 / 12544 / 2116800 | conversion yes; no response is printed | `xlangai/Jedi-3B-1080p`, `-7B-1080p` | [model card](https://huggingface.co/xlangai/Jedi-7B-1080p), [OSWorld agent](https://github.com/xlang-ai/OSWorld/blob/main/mm_agents/jedi_7b_agent.py) |
| Qwen-CUA | "0..999 grid"; the conversion is not printed | — | no | no | [model card](https://huggingface.co/xlangai/Qwen-CUA) |

Fara-7B is often described as answering in a fixed 1428x896 canvas. Its
reference agent does not do that. It calls `smart_resize` on the viewport and
rescales by the result, and 1428x896 is what its default 1440x900 viewport
resizes to. On a 1920x1080 screenshot the same code produces 1932x1092.

Qwen-CUA writes its call as
`<tool_call><function=computer_use><parameter=action>…</parameter></function></tool_call>`.
`parse_xml_tool_calls` reads that form. The model is not registered because its
card does not say whether 999 or 1000 is the divisor.

Details that differ inside the family:

- `scroll` takes `pixels`, and positive is up. polyact reports scroll with
  positive y meaning down, so the sign is flipped.
- `terminate` carries `status` (`success` or `failure`). Fara1.5 carries
  `answer` instead.
- Fara's reference parser falls back to `ast.literal_eval` when the block is
  not JSON. So does `parse_xml_tool_calls`.
- MAI-UI may put a four-value box in `coordinate`. The centre becomes the point
  and the box is kept in `metadata["raw_box"]`.

## UI-TARS

Output is `Thought: …` then `Action: name(arg='…')`. Several actions in one
turn are separated by a blank line.

| Model | Space | Resize | Verified | Registered | Source |
|---|---|---|---|---|---|
| UI-TARS 1.0 (2B, 7B, 72B; SFT and DPO) | `normalized_1000` | none needed | yes | the `ByteDance-Seed/UI-TARS-*` and `bytedance-research/UI-TARS-*` ids | [README_v1](https://github.com/bytedance/UI-TARS/blob/main/README_v1.md) |
| UI-TARS-1.5-7B | `resized_pixel` | 28 / 78400 / 12845056 | yes | `ByteDance-Seed/UI-TARS-1.5-7B` | [README_coordinates](https://github.com/bytedance/UI-TARS/blob/main/README_coordinates.md) |
| Doubao-hosted UI-TARS | `normalized_1000`; also a `<seed:tool_call>` XML form | none needed | yes | no; hosted ids vary by account | [Volcengine](https://www.volcengine.com/docs/82379/1584296) |
| UI-TARS-2 | not published | — | no | no | — |

A position is written five ways across versions and `parse_ui_tars` reads all
of them: `'(x,y)'`, `'<|box_start|>(x,y)<|box_end|>'`, `'<point>x y</point>'`,
`'<bbox>x1 y1 x2 y2</bbox>'` and `'[x1, y1, x2, y2]'`.

`hotkey(key='ctrl c')` separates keys with a space. `press(key=…)` and
`release(key=…)` hold and let go of a key; they are `KEY_DOWN` and `KEY_UP`,
not a key press.

## Models that answer in pyautogui code

| Model | Space | Resize | Verified | Registered | Source |
|---|---|---|---|---|---|
| OpenCUA 7B / 32B / 72B | `resized_pixel` | 28 / 3136 / 12845056 | yes | `xlangai/OpenCUA-7B`, `-32B`, `-72B` | [model card](https://huggingface.co/xlangai/OpenCUA-7B) |
| Aguvis-7B-720P | `normalized_1` | none needed | yes | `xlangai/Aguvis-7B-720P` | [OSWorld agent](https://github.com/xlang-ai/OSWorld/blob/main/mm_agents/aguvis_agent.py), [training data](https://huggingface.co/datasets/xlangai/aguvis-stage2) |

`parse_pyautogui` reads the code with `ast` and runs none of it. It binds
positional arguments by pyautogui 0.9.54's signatures. A call with a variable
in it, a loop, an import of anything, or a call it does not know comes back as
`UNKNOWN` with the reason.

`pyautogui.scroll(n)` scrolls up for positive `n`. `pyautogui.hscroll` comes
back as a `SCROLL` action with `scroll` of `None` and its amount in metadata,
because no source states which way a positive value goes.

OpenCUA and Aguvis also write `computer.terminate(status=…, answer=…)`,
`computer.wait()`, `computer.triple_click(x, y)` and `mobile.*` calls. OSWorld
agents write the bare words `WAIT`, `DONE` and `FAIL`.

## Models that answer in JSON or a short call

| Model | Format | Space | Resize | Verified | Registered | Source |
|---|---|---|---|---|---|---|
| Holo1-7B | `Click(x, y)` | `resized_pixel` | 28 / 3136 / 1003520 | yes | `Hcompany/Holo1-7B` | [model card](https://huggingface.co/Hcompany/Holo1-7B) |
| Holo1.5-7B | `{"action": "click_absolute", "x": …, "y": …}` | `resized_pixel` | 28 / 3136 / 3686400 | yes, 7B only | `Hcompany/Holo1.5-7B` | [cookbook](https://github.com/hcompai/hai-cookbook/blob/main/holo1_5/holo_1_5_quickstart.ipynb) |
| Holo2 | `{"x": …, "y": …}` | `normalized_1000` | none needed | yes | `Hcompany/Holo2*` | [cookbook](https://github.com/hcompai/hai-cookbook/blob/main/holo2/holo_2_localization_huggingface.ipynb) |
| ShowUI-2B | a Python dict, `{'action': 'CLICK', 'value': None, 'position': [x, y]}` | `normalized_1` | none needed | yes | `showlab/ShowUI-2B` | [model card](https://huggingface.co/showlab/ShowUI-2B) |

## Models that answer with a box

| Model | Format | Space | Verified | Registered | Source |
|---|---|---|---|---|---|
| GLM-4.1V, GLM-4.5V | desktop: `Action: left_click(start_box='[x, y]', element_info='…')`. Mobile: `Action: {"action_type": "click", "box_2d": [[x1, y1, x2, y2]]}`. Either may sit inside `<\|begin_of_box\|>…<\|end_of_box\|>` | `normalized_1000` | yes | `zai-org/GLM-4.5V`, `zai-org/GLM-4.1V*` | [agent.md](https://github.com/zai-org/GLM-V/blob/main/examples/gui-agent/glm-45v/agent.md) |
| GLM-4.6V | GUI agent format not published | — | no | no | [model card](https://huggingface.co/zai-org/GLM-4.6V) |
| CogAgent-9B | `Grounded Operation: CLICK(box=[[x1,y1,x2,y2]], element_type='…', element_info='…')` | `normalized_1000` | yes | `cogagent-9b-20241220` | [action space](https://github.com/zai-org/CogAgent/blob/main/Action_space_en.md) |

A box becomes its centre point. The four raw values stay on the action in
`metadata["raw_box"]`. CogAgent pads its numbers with zeros, `[[000,086,999,932]]`,
which is not a Python literal; the parser reads the digits.

CogAgent ends a response with `<<敏感操作>>` or `<<一般操作>>`. The first marks
an operation it considers sensitive, and is reported as `metadata["sensitive"]`.

## Grounding-only models

These answer with a position and no action. None is registered.

| Model | Format | Space | Verified | Source |
|---|---|---|---|---|
| OS-Atlas Base | `<\|box_start\|>(x1,y1),(x2,y2)<\|box_end\|>` | `normalized_1000` | 7B yes; the 4B output is not printed | [model card](https://huggingface.co/OS-Copilot/OS-Atlas-Base-7B) |
| OS-Atlas Pro | `actions:\nCLICK <point>[[x,y]]</point>` | `normalized_1000` | yes | [model card](https://huggingface.co/OS-Copilot/OS-Atlas-Pro-7B) |
| UGround-V1 | `(x, y)` | `[0, 1000)` | conversion yes; no response is printed | [model card](https://huggingface.co/osunlp/UGround-V1-7B) |
| GTA1 | `(x,y)` | `resized_pixel`; the card and the OSWorld agent use different budgets | conversion yes; the budget is ambiguous | [model card](https://huggingface.co/HelloKKMe/GTA1-7B) |
| Phi-Ground | a box, times 1000, of a 1008x672 canvas the image is letterboxed onto | none of the spaces above | no response is printed | [model card](https://huggingface.co/microsoft/Phi-Ground) |

Phi-Ground is the one convention here that no existing space expresses. Its
coordinates are relative to a padded canvas, so the conversion needs the
letterbox ratio as well as the screen size.

## What is not here

No official computer-use output format was found for xAI, Mistral or Moonshot
models. Molmo and MolmoPoint point at image positions and were not checked
against a reference conversion.

## Adding a row

Write the row first, with the link. Then follow
[CONTRIBUTING.md](../CONTRIBUTING.md). A row whose Verified column says no does
not get a registry entry.
