"""A jury of other readers for pages without a text layer (`select_options.jury`).

On a born-digital page the PDF's text layer says which of the pipeline's two readings is right
(`select.prefer_alternative`). A scan has no such evidence, so other open-weight readers read the page too, and the
other reading replaces the primary one only when every juror's reading resembles it more (`select.jury_choice`).
A juror's reading is never shown: it only votes.

A juror is asked only when its vote can matter: both readings exist, they differ in their words, and the page is
in scope (no healthy text layer; no table in either reading unless `jury_tables`).

`jury_standin: true` is for offline estimates only. Each juror's reading is then the one its authors published
for the page, used in place of running that model (stored in the model-call cache by
`evalkit.standin.import_juror`, keyed by the page's pixel hash), and a juror with no published reading for a page is
simply absent. A name that is not in `JURORS` is taken as a published pipeline name, so readers without an adapter
here can be tried through their published output.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from PIL import Image

from docparse.fixes.select import _TABLE, jury_choice, page_similarity, reading_similarity, reading_tokens
from docparse.models.adapters import dots_mocr, lighton
from docparse.models.calls import CacheMiss, ModelCall, ModelClient, ModelRef, ModelResult, Pending
from docparse.pdf.render import RenderedPage

PUBLISHED_RUNTIME = "published"
PUBLISHED_PROMPT_ID = "juror/page"


@dataclass(frozen=True)
class Juror:
    build: Callable[[Image.Image], tuple[ModelCall, Mapping[str, bytes]]]  # the page image -> its call and blobs
    read: Callable[[ModelResult], tuple[str, bool]]  # a result -> (markdown, usable)
    standin: str  # the leaderboard pipeline whose published readings can replace running it, offline


JURORS: dict[str, Juror] = {
    "lighton3_4b": Juror(lighton.build_page_call, lighton.read_page, "lightonocr3_4b_vllm"),
    "dots_mocr": Juror(dots_mocr.build_page_call, dots_mocr.read_page, "dots_ocr_1_5_parse"),
}


def published_call(name: str, page_hash: str) -> ModelCall:
    """The call that holds the published pipeline `name`'s reading of the page with this pixel hash."""
    return ModelCall(
        model=ModelRef(repo=f"published/{name}", revision="parsebench-2-results", dtype="na"),
        runtime=PUBLISHED_RUNTIME,
        prompt_id=PUBLISHED_PROMPT_ID,
        prompt_sha="published",
        params={},
        inputs=[page_hash],
    )


def in_scope(primary_md: str, alt_md: str, rendered: RenderedPage, options: dict[str, Any]) -> bool:
    """Is this a page the jury decides: no healthy text layer, two readings with different words, and no table
    in either unless `jury_tables`."""
    from docparse.fixes.verify import has_healthy_text_layer

    if not primary_md.strip() or not alt_md.strip():
        return False
    if rendered.hidden is not None and has_healthy_text_layer(rendered):
        return False
    if not options.get("jury_tables") and any(_TABLE.search(m) for m in (primary_md, alt_md)):
        return False
    return reading_tokens(primary_md) != reading_tokens(alt_md)


def _standin_readings(names: list[str], page_hash: str, client: ModelClient) -> list[str]:
    out = []
    cache = getattr(client, "cache", None)
    for name in names:
        call = published_call(JURORS[name].standin if name in JURORS else name, page_hash)
        if cache is not None:  # looked up directly: a missing published reading must never become a planned model call
            res = cache.get(call.key())
        else:
            try:
                res = client.get(call, {}, None)
            except CacheMiss:
                res = None
        if res is not None and not isinstance(res, Pending):
            out.append(str(res.output.get("markdown") or ""))
    return out


def readings(
    names: list[str], rendered: RenderedPage, page_hash: str, client: ModelClient, meta: dict | None, standin: bool
) -> tuple[list[str], list[str]]:
    """The jurors' readings of the page, and the keys of the juror calls still to be run. A juror whose answer
    is unusable (empty, cut off, not in its format) is absent."""
    if standin:
        return _standin_readings(names, page_hash, client), []
    unknown = [n for n in names if n not in JURORS]
    if unknown:
        raise ValueError(f"unknown juror(s) {unknown}; known: {sorted(JURORS)}")
    out, waiting = [], []
    for name in names:
        juror = JURORS[name]
        call, blobs = juror.build(rendered.image)
        res = client.get(call, blobs, meta)
        if isinstance(res, Pending):
            waiting.append(res.key)
            continue
        text, usable = juror.read(res)
        if usable:
            out.append(text)
    return out, waiting


def consult(
    primary_md: str,
    alt_md: str,
    rendered: RenderedPage,
    page_hash: str,
    options: dict[str, Any],
    client: ModelClient,
    meta: dict | None = None,
) -> tuple[bool | None, list[str]]:
    """The jury's verdict on the page's two readings, and the keys of juror calls still to be run.

    The verdict is True for the alternative reading, False for the primary one, and None when the page is out of
    scope, a juror call is still to be run, fewer than `jury_min` jurors have a usable reading, or the jurors do
    not all side with the same reading by more than `jury_margin`."""
    names = list(options.get("jury") or [])
    if not names or not in_scope(primary_md, alt_md, rendered, options):
        return None, []
    juror_mds, waiting = readings(names, rendered, page_hash, client, meta, bool(options.get("jury_standin")))
    if waiting:
        return None, waiting
    if len([j for j in juror_mds if j.strip()]) < int(options.get("jury_min", 1)):
        return None, []
    tabular = any(_TABLE.search(m) for m in (primary_md, alt_md))
    similarity = page_similarity if tabular else reading_similarity
    return jury_choice(primary_md, alt_md, juror_mds, float(options.get("jury_margin", 0.0)), similarity), []
