"""Arbiter calls with Qwen3.8-27B (the arbiter is a model that picks between readings): the page image (and a zoomed
crop) and two or three candidate readings of the same table or chart; the model names the reading the image
supports, or SAME.

Each request shows the candidates in one order. The caller asks every cyclic order (A/B and B/A for two) and acts
only when all orders name the same candidate, so a preference for a position never decides anything.

Lessons of the 2026-11-27 pilot (849 calls, 205 cut off at its 6,000-token limit, most on long table pages):
- the pilot pasted whole page transcriptions (up to 26,000 characters each) and left the model to find the
  differences itself, which is where the thinking ran long. Here only the tables are shown, in a compact form, and
  the places where they differ are computed beforehand and listed, so the model checks a short list on the image;
- the answer is one closing line, `ANSWER: A`, `ANSWER: B` (`C`) or `ANSWER: SAME`;
- `max_tokens` is 16,384 with thinking; an answer that is still cut off, or has no answer line, is asked once more
  without thinking (`build_*_call(..., enable_thinking=False)`, at most 1,024 tokens).

Request shape (as in `qwen_tier2`): input blobs 0..n-1 are the images, each keyed by its pixels; the last blob is
the UTF-8 user prompt. Sampling, the seed and the system prompt live in `params`, so they enter the key too. The
key therefore depends only on the pixels, the candidates in their shown order, and the settings.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from PIL import Image

from docparse.core.hashing import sha256_hex
from docparse.models.adapters.qwen_tier2 import QWEN38_27B_FP8
from docparse.models.adapters.vlm_specialists import RUNTIME
from docparse.models.calls import ModelCall, ModelRef, ModelResult
from docparse.pdf.render import pixel_hash, png_bytes

TABLE_PROMPT_ID = "qwen/arbiter-table-v1"
CHART_PROMPT_ID = "qwen/arbiter-chart-v1"
LETTERS = "ABC"
MAX_IMAGE_SIDE = 2048
MAX_TOKENS = 16384  # the pilot's 6,000 cut off 24% of its answers
PLAIN_MAX_TOKENS = 1024  # the no-thinking retry: a few lines, then the answer line

SYSTEM = (
    "You compare machine transcriptions of a document page against the page image and decide which one the image "
    "supports. You answer with one final line."
)

TABLE_PROMPT = """\
{lead}. Two OCR systems transcribed its table(s); their HTML is below \
(styling removed, one row per line).

{candidates}

A cell-by-cell comparison found these differences:
{differences}

Decide which reading matches the image. What matters, most important first:
1. Each value is the one printed and sits in its row and under its column header; no value is shifted into a \
neighbouring cell.
2. The rows, columns, merged cells (rowspan/colspan), header rows and separate tables are those of the page; \
nothing is missing, repeated or invented.
3. Labels and headers are worded as printed.
Ignore bold, italics, whitespace and HTML syntax.

Check the listed places on the image; keep your reasoning short (a sentence or two per place). Then end with \
exactly one line: `ANSWER: A`, `ANSWER: B`, or `ANSWER: SAME` when the image does not favour either."""

CHART_PROMPT = """\
{lead}. Several readings extracted the data behind its chart as HTML \
tables; they disagree on the table's structure. The readings are below (styling removed, one row per line).

{candidates}

A comparison of the readings found these differences:
{differences}

Decide which reading matches the chart in the image. What matters, most important first:
1. Every category (axis label) and every series (legend entry) drawn in the chart is there, and nothing that is \
not drawn: no invented totals, rows or series.
2. Each panel or chart has its own table; one row per category, one column per series.
3. Values are close to what the chart shows (printed data labels exactly; otherwise read off the axis).
4. Labels, series names and titles are worded as printed.

Check the listed differences on the image; keep your reasoning short. Then end with exactly one line: \
{answers}, or `ANSWER: SAME` when the image does not favour any reading."""

_ANSWER = re.compile(r"ANSWER\s*[:：]\s*\**\s*`?\s*(SAME|[ABC])\b", re.IGNORECASE)
_JSON = re.compile(r"""["']?(?:better|answer|pick)["']?\s*:\s*["']?(SAME|[ABC])\b""", re.IGNORECASE)


@dataclass(frozen=True)
class ArbiterAnswer:
    pick: str | None  # "A", "B", "C", "SAME", or None when the answer has no answer line
    finish_reason: str | None
    complete: bool  # has an answer line: no retry needed


def _cap(image: Image.Image) -> Image.Image:
    w, h = image.size
    if max(w, h) <= MAX_IMAGE_SIDE:
        return image
    scale = MAX_IMAGE_SIDE / max(w, h)
    return image.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)


def _lead(n_images: int) -> str:
    if n_images > 1:
        return "The images show a document page and a zoomed crop of the part in question"
    return "The image shows a document page"


def _candidates_block(candidates: Sequence[str], kind: str) -> str:
    return "\n\n".join(f"<{kind}_{LETTERS[i]}>\n{c.strip()}\n</{kind}_{LETTERS[i]}>" for i, c in enumerate(candidates))


def _params(enable_thinking: bool, max_tokens: int | None, seed: int) -> dict[str, Any]:
    if enable_thinking:  # Qwen's recommended thinking sampling; the seed makes the request repeatable
        return {
            "system_prompt": SYSTEM,
            "enable_thinking": True,
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "presence_penalty": 1.0,
            "max_tokens": max_tokens or MAX_TOKENS,
            "seed": seed,
        }
    return {
        "system_prompt": SYSTEM,
        "enable_thinking": False,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": max_tokens or PLAIN_MAX_TOKENS,
        "seed": seed,
    }


def _build(
    images: Sequence[Image.Image],
    prompt_id: str,
    template: str,
    user: str,
    model: ModelRef,
    runtime: str,
    params: dict[str, Any],
) -> tuple[ModelCall, dict[str, bytes]]:
    capped = [_cap(im.convert("RGB")) for im in images]
    names, text = [pixel_hash(im) for im in capped], user.encode("utf-8")
    call = ModelCall(
        model=model,
        runtime=runtime,
        prompt_id=prompt_id,
        prompt_sha=sha256_hex((SYSTEM + "\n" + template).encode("utf-8")),
        params={"n_images": len(capped), **params},
        inputs=[*names, sha256_hex(text)],
    )
    blobs = {name: png_bytes(im) for name, im in zip(names, capped, strict=True)}
    blobs[call.inputs[-1]] = text
    return call, blobs


def build_table_call(
    images: Sequence[Image.Image],
    candidates: Sequence[str],
    differences: Sequence[str],
    *,
    model: ModelRef = QWEN38_27B_FP8,
    runtime: str = RUNTIME,
    enable_thinking: bool = True,
    max_tokens: int | None = None,
    seed: int = 0,
) -> tuple[ModelCall, dict[str, bytes]]:
    """Two candidate table readings (A, B) in the order given, with their precomputed differences."""
    if len(candidates) != 2:
        raise ValueError(f"a table arbiter call takes 2 candidates, got {len(candidates)}")
    if not images:
        raise ValueError("a table arbiter call needs the page image")
    user = TABLE_PROMPT.format(
        lead=_lead(len(images)),
        candidates=_candidates_block(candidates, "reading"),
        differences="\n".join(f"- {d}" for d in differences) or "- (none found by the comparison)",
    )
    params = _params(enable_thinking, max_tokens, seed)
    return _build(images, TABLE_PROMPT_ID, TABLE_PROMPT, user, model, runtime, params)


def build_chart_call(
    images: Sequence[Image.Image],
    candidates: Sequence[str],
    differences: Sequence[str],
    *,
    model: ModelRef = QWEN38_27B_FP8,
    runtime: str = RUNTIME,
    enable_thinking: bool = True,
    max_tokens: int | None = None,
    seed: int = 0,
) -> tuple[ModelCall, dict[str, bytes]]:
    """Two or three candidate chart tables (A, B[, C]) in the order given, with their precomputed differences."""
    if not 2 <= len(candidates) <= len(LETTERS):
        raise ValueError(f"a chart arbiter call takes 2 or 3 candidates, got {len(candidates)}")
    if not images:
        raise ValueError("a chart arbiter call needs the page or chart image")
    answers = ", ".join(f"`ANSWER: {LETTERS[i]}`" for i in range(len(candidates)))
    user = CHART_PROMPT.format(
        lead=_lead(len(images)),
        candidates=_candidates_block(candidates, "reading"),
        differences="\n".join(f"- {d}" for d in differences) or "- (none found by the comparison)",
        answers=answers,
    )
    params = _params(enable_thinking, max_tokens, seed)
    return _build(images, CHART_PROMPT_ID, CHART_PROMPT, user, model, runtime, params)


def read_answer(result: ModelResult, n_candidates: int = 2) -> ArbiterAnswer:
    """The pick of an arbiter answer: the last `ANSWER:` line (or a JSON-style `"answer": "A"`) in the visible
    answer; a letter beyond the candidates shown, or no answer line, is no pick."""
    out: dict[str, Any] = result.output if isinstance(result.output, dict) else {}
    answer = out.get("answer")
    answer = answer if isinstance(answer, str) else ""
    finish = out.get("finish_reason")
    if "</think>" in answer:  # served without a reasoning parser: the thought leads the answer
        answer = answer.rsplit("</think>", 1)[1]
    found = _ANSWER.findall(answer) or _JSON.findall(answer)
    pick = found[-1].upper() if found else None
    if pick is not None and pick != "SAME" and LETTERS.index(pick) >= n_candidates:
        pick = None
    if pick is None and finish != "length":  # a bare letter as the whole answer
        bare = answer.strip().strip("`*. ").upper()
        if bare == "SAME" or (len(bare) == 1 and bare in LETTERS[:n_candidates]):
            pick = bare
    return ArbiterAnswer(pick, finish if isinstance(finish, str) else None, pick is not None)
