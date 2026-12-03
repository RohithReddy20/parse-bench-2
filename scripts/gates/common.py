"""Shared helpers for the open91 gate scripts: data paths, the dev-only guard, one-PDF-at-a-time reading.

Everything here is CPU-light and single-process. A PDF is opened, read and closed inside `open_page`; callers
never hold two documents at once. No scorer, no model, no `check`-fold page is ever touched: `dev_ids` raises
if an id is not in the dev fold of `src/evalkit/splits_data/v1.json`.
"""

from __future__ import annotations

import gc
import json
import os
import resource
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("DOCPARSE_DATA") or Path.home() / ".cache" / "docparse-v2")
GT_REVISION = "2e95407575ba1ad6aa90842258482a561fae1b33"  # llamaindex/ParseBench-2
GT_DIR = DATA / "gt" / GT_REVISION
RUN_DEV = DATA / "runs" / "fable90" / "v6-final-dev"
SPLITS = REPO / "src" / "evalkit" / "splits_data" / "v1.json"
PAGESTATS = DATA / "pagestats" / f"{GT_REVISION}.json"
GATES_OUT = DATA / "runs" / "gates"

TABLE_SUBSETS = ("tables", "complex_table_headers", "dense_tables", "financial_tables", "insurance_filing_tables")
METRIC = {
    **dict.fromkeys(TABLE_SUBSETS, "table_next"),
    "text": "text_next",
    "charts": "chart_next",
    "forms": "forms_v2",
}
HAS_TEXT_LAYER = 50  # characters, as `evalkit.pagestats`


def load_json(path: Path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


_FOLDS: dict[str, str] | None = None


def folds() -> dict[str, str]:
    global _FOLDS
    if _FOLDS is None:
        _FOLDS = load_json(SPLITS)["folds"]
    return _FOLDS


def assert_dev(example_id: str) -> str:
    fold = folds().get(example_id)
    if fold != "dev":
        raise RuntimeError(f"refusing to touch a non-dev page: {example_id!r} (fold={fold!r})")
    return example_id


def dev_scores() -> dict[str, float]:
    """example id -> the page's baseline `open90_v6` score on its primary metric (dev pages only)."""
    per = load_json(RUN_DEV / "scores.json")["per_example"]
    out: dict[str, float] = {}
    for eid, metrics in per.items():
        metric = METRIC.get(eid.split("/", 1)[0])
        if folds().get(eid) != "dev":
            # `v6-final-dev` holds one check-fold page (`text/text_simple__1colmit.test`: its files matched the
            # glob of the dev page `text_simple__1colmit`). It is dropped here and never opened.
            continue
        if metric and metric in metrics:
            out[eid] = float(metrics[metric])
    return out


def dev_ids(subsets: tuple[str, ...] | list[str]) -> list[str]:
    return sorted(e for e in dev_scores() if e.split("/", 1)[0] in subsets)


def text_layer_chars() -> dict[str, int]:
    return load_json(PAGESTATS)


def gt_json(example_id: str) -> dict:
    return load_json(RUN_DEV / "gt" / f"{assert_dev(example_id)}.test.json")


def pdf_path(example_id: str) -> Path:
    return RUN_DEV / "gt" / f"{assert_dev(example_id)}.pdf"


def output_markdown(example_id: str) -> str:
    subset, stem = assert_dev(example_id).split("/", 1)
    return load_json(RUN_DEV / "out" / subset / "v6-final-dev" / f"{stem}.result.json")["output"]["markdown"]


@dataclass
class PtWord:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def h(self) -> float:
        return self.y1 - self.y0


@contextmanager
def open_page(path: Path, index: int = 0) -> Iterator[object]:
    """One page of one PDF; page and document handles are closed on exit."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(path))
    page = None
    try:
        page = pdf[index]
        yield page
    finally:
        if page is not None:
            page.close()
        pdf.close()


def page_size(page) -> tuple[float, float]:
    """Displayed page size in points (CropBox and /Rotate applied)."""
    x0, y0, x1, y1 = page.get_cropbox()
    w, h = x1 - x0, y1 - y0
    return (h, w) if page.get_rotation() % 360 in (90, 270) else (w, h)


def words_pt(page) -> list[PtWord]:
    """Text-layer words in display points (origin top-left), split at the spaces PDFium reports."""
    from docparse.pdf.render import page_text_words

    return [PtWord(w.text, *w.box) for w in page_text_words(page, dpi=72.0)]


def rss_mb() -> float:
    """Peak resident set size of this process, MB (macOS reports bytes, Linux kilobytes)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e6 if sys.platform == "darwin" else peak / 1e3


class Pacer:
    """`tick()` after each page: collect garbage every `every` pages and stop if RSS passes the cap."""

    def __init__(self, cap_mb: float = 400.0, every: int = 20):
        self.cap_mb, self.every, self.n = cap_mb, every, 0

    def tick(self) -> None:
        self.n += 1
        if self.n % self.every == 0:
            gc.collect()
            if rss_mb() > self.cap_mb:
                raise MemoryError(f"RSS {rss_mb():.0f} MB passed the {self.cap_mb:.0f} MB cap after {self.n} pages")
