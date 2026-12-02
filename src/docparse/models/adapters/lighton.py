"""LightOnOCR-3-4B page reads, used as a juror on pages without a text layer (`docparse.fixes.jury`).

The request is the one ParseBench's `lightonocr3_4b_vllm` pipeline sends (run-llama/ParseBench@6e4479a,
`providers/parse/lightonocr-3.py`): the page image capped at 5M pixels, then the model's `grounding` prompt,
temperature 0.1, up to 12288 new tokens, thinking off. The model answers in blocks,

    ![<label>](x1,y1,x2,y2) <text>

where table text is HTML and formula text is LaTeX. Only the text is used here; the boxes are dropped.

Serving: `vllm serve lightonai/LightOnOCR-3-4B --revision <REVISION> --max-model-len 24576
--limit-mm-per-prompt '{"image": 1}'` (a 5M-pixel page is about 4.9k image tokens).
"""

from __future__ import annotations

import math
import re
from collections import ChainMap
from collections.abc import Mapping
from typing import Any

from PIL import Image

from docparse.core.hashing import sha256_hex
from docparse.models.adapters.ocria import LazyBlobs
from docparse.models.adapters.vlm_specialists import RUNTIME
from docparse.models.calls import ModelCall, ModelRef, ModelResult
from docparse.pdf.render import pixel_hash

LIGHTON3_4B = ModelRef(
    repo="lightonai/LightOnOCR-3-4B",
    revision="b71010f095dc3735de7ee6b9969bff8f8f50b39a",
    dtype="bf16",
)
PROMPT_ID = "lightonocr-3/grounding"
PROMPT = "grounding"
MAX_PIXELS = 5_000_000
PARAMS: dict[str, Any] = {"temperature": 0.1, "max_tokens": 12288, "enable_thinking": False}

_BLOCK = re.compile(r"!\[([a-zA-Z_+]+)\]\(\s*\d+\s*,\s*\d+\s*,\s*\d+\s*,\s*\d+\s*\)[ \t]*")
_HEADING = re.compile(r"^[ \t]*#{1,6}[ \t]+")


def fit_page(image: Image.Image, max_pixels: int = MAX_PIXELS) -> Image.Image:
    """The page no larger than `max_pixels`, its shape kept."""
    if image.width * image.height <= max_pixels:
        return image
    scale = math.sqrt(max_pixels / (image.width * image.height))
    size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
    return image.resize(size, Image.Resampling.LANCZOS)


def build_page_call(
    image: Image.Image, model: ModelRef = LIGHTON3_4B, runtime: str = RUNTIME
) -> tuple[ModelCall, Mapping[str, bytes]]:
    image = fit_page(image)
    name, text = pixel_hash(image), PROMPT.encode("utf-8")
    call = ModelCall(
        model=model,
        runtime=runtime,
        prompt_id=PROMPT_ID,
        prompt_sha=sha256_hex(text),
        params=dict(PARAMS),
        inputs=[name, sha256_hex(text)],
    )
    return call, ChainMap(LazyBlobs(image, name), {call.inputs[1]: text})


def blocks(answer: str) -> list[tuple[str, str]]:
    """The answer's blocks in order, as (label, text); the label is lower-case without its `+` suffix."""
    marks = list(_BLOCK.finditer(answer))
    ends = [m.start() for m in marks[1:]] + [len(answer)] * bool(marks)
    return [(m[1].lower().rstrip("+"), answer[m.end() : end].strip()) for m, end in zip(marks, ends, strict=True)]


def page_markdown(answer: str) -> str:
    """Markdown of a grounding answer: block texts in reading order; titles and sections become headings."""
    found = blocks(answer)
    if not found:  # an answer without block marks is a plain transcription
        return answer.strip()
    parts = []
    for label, text in found:
        if not text:
            continue
        if label in ("title", "section") and not _HEADING.match(text):
            text = f"{'#' if label == 'title' else '##'} {text}"
        elif label == "formula":
            text = f"$$\n{text.strip('$').strip()}\n$$"
        parts.append(text)
    return "\n\n".join(parts)


def read_page(result: ModelResult) -> tuple[str, bool]:
    """`(markdown, usable)`: an empty or cut-off answer is not usable."""
    out = result.output
    text = page_markdown(str(out.get("answer") or ""))
    return text, bool(text) and out.get("finish_reason") == "stop"
