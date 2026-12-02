"""dots.mocr page reads, used as a juror on pages without a text layer (`docparse.fixes.jury`).

The request is the one ParseBench's `dots_ocr_1_5_parse` pipeline sends, the leaderboard's "dots.mocr" row
(run-llama/ParseBench@6e4479a, `providers/parse/dots_ocr.py`): the layout prompt below, then the page image as
rendered (300 DPI), temperature 0.1, top_p 0.9, up to 16384 new tokens. The model answers with one JSON list of
`{"bbox": [x1, y1, x2, y2], "category": ..., "text": ...}` in reading order; table text is HTML, formula text
LaTeX, everything else Markdown. Only the text is used here; the boxes are dropped.

Serving, as the model card says: `vllm serve dots-studio/dots.mocr --revision <REVISION> --trust-remote-code
--chat-template-content-format string`.
"""

from __future__ import annotations

import json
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

DOTS_MOCR = ModelRef(
    repo="dots-studio/dots.mocr",
    revision="7c53434cd403d2e7f5f1d745eb2a2467a6473423",
    dtype="bf16",
)
PROMPT_ID = "dots.mocr/layout-all-en-v1.5"
# ParseBench's `PROMPT_LAYOUT_ALL_EN_V1_5`, verbatim: the model card's `prompt_layout_all_en` with chart
# pictures read as tables
PROMPT = (
    "Please output the layout information from the PDF image, "
    "including each layout element's bbox, its category, and the "
    "corresponding text content within the bbox.\n"
    "\n"
    "1. Bbox format: [x1, y1, x2, y2]\n"
    "\n"
    "2. Layout Categories: The possible categories are "
    "['Caption', 'Footnote', 'Formula', 'List-item', 'Page-footer', "
    "'Page-header', 'Picture', 'Section-header', 'Table', 'Text', 'Title'].\n"
    "\n"
    "3. Text Extraction & Formatting Rules:\n"
    "    - Picture: If the picture is a chart or graph, extract all data points "
    "and format as an HTML table with flat combined column headers "
    "(e.g., 'Revenue 2023' not nested header rows). Include axis labels "
    "as column/row headers. For non-chart pictures, the text field should "
    "be omitted.\n"
    "    - Formula: Format its text as LaTeX.\n"
    "    - Table: Format its text as HTML.\n"
    "    - All Others (Text, Title, etc.): Format their text as Markdown.\n"
    "\n"
    "4. Constraints:\n"
    "    - The output text must be the original text from the image, "
    "with no translation.\n"
    "    - All layout elements must be sorted according to human reading order.\n"
    "\n"
    "5. Final Output: The entire output must be a single JSON object.\n"
)
# `text_first`: the prompt comes before the image in the user turn, as ParseBench sends it
PARAMS: dict[str, Any] = {"temperature": 0.1, "top_p": 0.9, "max_tokens": 16384, "text_first": True}

_FENCE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```")
_LIST = re.compile(r"\[[\s\S]*\]")


def build_page_call(
    image: Image.Image, model: ModelRef = DOTS_MOCR, runtime: str = RUNTIME
) -> tuple[ModelCall, Mapping[str, bytes]]:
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


def layout_items(answer: str) -> list[tuple[str, str]] | None:
    """The answer's layout elements in order, as (category, text); None when the answer is not such a list."""
    candidates = [answer]
    for pattern in (_FENCE, _LIST):
        m = pattern.search(answer)
        if m:
            candidates.append(m.group(m.lastindex or 0))
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(data, list) and all(isinstance(item, dict) and "category" in item for item in data):
            return [(str(item["category"]).strip().lower(), str(item.get("text") or "")) for item in data]
    return None


def page_markdown(answer: str) -> str:
    """Markdown of a layout answer: element texts in reading order; titles and section headers become headings."""
    parts = []
    for category, text in layout_items(answer) or []:
        if not text:
            continue
        if category in ("title", "section-header"):
            text = f"## {text}"
        elif category == "formula":
            text = f"$${text}$$"
        parts.append(text)
    return "\n\n".join(parts)


def read_page(result: ModelResult) -> tuple[str, bool]:
    """`(markdown, usable)`: an answer that is cut off, or is not the JSON list asked for, is not usable."""
    out = result.output
    text = page_markdown(str(out.get("answer") or ""))
    return text, bool(text.strip()) and out.get("finish_reason") == "stop"
