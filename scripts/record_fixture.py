"""Record one real response as a test fixture.

    pip install "polyact[http]"
    export OPENROUTER_API_KEY=...
    python scripts/record_fixture.py qwen/qwen3-vl-30b-instruct screenshot.png

It sends one screenshot and one fixed instruction, and writes the raw response
to ``tests/fixtures/<model>/recorded_<date>.json`` with the model id, the date,
the screen size and the resize the registry lists for that model.

This is the only script in the repository that spends money, and it is run by
hand. Nothing in the test suite or in CI calls it. Pass ``--free`` to send a
price ceiling of zero, which the provider enforces.

The file is written with ``"expect": null``. Open the screenshot, check where
the model's answer lands, and fill ``expect`` in by hand. A fixture whose
expectation was copied from the parser's own output tests nothing.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import datetime
import json
import re
import struct
import sys
from pathlib import Path

from polyact import OpenRouterClient, Screen, lookup, parse_any
from polyact.client import FREE_ONLY

INSTRUCTION = "Click the centre of the screen."
FIXTURES = Path(__file__).resolve().parent.parent / "tests" / "fixtures"


def png_size(data: bytes) -> Screen:
    """Width and height from a PNG header, without an imaging library."""
    if data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        raise SystemExit("the screenshot must be a PNG file")
    width, height = struct.unpack(">II", data[16:24])
    return Screen(width, height)


async def record(model: str, screenshot: Path, free: bool, max_tokens: int) -> Path:
    spec = lookup(model)  # refuse an unknown model before spending anything
    data = screenshot.read_bytes()
    screen = png_size(data)
    image = "data:image/png;base64," + base64.b64encode(data).decode()

    payload = await OpenRouterClient().complete(
        model,
        [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": image}},
            {"type": "text", "text": INSTRUCTION},
        ]}],
        max_tokens=max_tokens,
        max_price=FREE_ONLY if free else None,
    )

    today = datetime.date.today().isoformat()
    fixture = {
        "model": model,
        "source": "https://openrouter.ai/api/v1/chat/completions",
        "kind": "recorded response",
        "accessed": today,
        "instruction": INSTRUCTION,
        "screen": {"width": screen.width, "height": screen.height},
        "space": spec.space.value,
        "resize": None if spec.resize is None else {
            "factor": spec.resize.factor,
            "min_pixels": spec.resize.min_pixels,
            "max_pixels": spec.resize.max_pixels,
        },
        "payload": payload,
        "expect": None,
    }
    folder = FIXTURES / re.sub(r"[^a-z0-9.]+", "-", model.lower().split(":")[0]).strip("-")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"recorded_{today}.json"
    path.write_text(json.dumps(fixture, indent=2, ensure_ascii=False) + "\n")

    print(f"wrote {path}")
    for action in parse_any(model, payload, screen):
        print(" ", json.dumps(action.to_dict(), ensure_ascii=False))
    print("check the point against the screenshot, then fill in `expect`")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model", help="an id polyact.models knows")
    parser.add_argument("screenshot", type=Path, help="a PNG file")
    parser.add_argument("--free", action="store_true", help="refuse any priced endpoint")
    parser.add_argument("--max-tokens", type=int, default=512)
    args = parser.parse_args()
    try:
        asyncio.run(record(args.model, args.screenshot, args.free, args.max_tokens))
    except LookupError as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
