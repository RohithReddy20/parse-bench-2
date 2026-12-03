"""Gate 0A: can a born-digital chart page be calibrated from its own text layer and paths?

For each dev chart page tagged `need_estimate` that is drawn with vector paths (60 or more painted paths, the
split that gives the 156 pages of the loss analysis), this measures:

    calibration   numeric tick labels aligned in a column (a vertical value axis) or a row (a horizontal one),
                  fitted by RANSAC over label boxes: position = a * value + b, or a * log10(value) + b.
                  A page passes when one value axis has 3 or more inlier ticks with R^2 > 0.999.
    colours       distinct fill / stroke colour clusters among the page's marks (12 or fewer passes).

Nothing here reads a model output or the reference values; the reference chart type is used only to label
the failures afterwards.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from itertools import combinations

from common import PtWord, gt_json, open_page, page_size, pdf_path, words_pt

VECTOR_MIN_PATHS = 60
ALIGN_PT = 2.5  # labels of one axis share an edge or a centre to this
INLIER_PT = 1.5  # a tick is an inlier when its label sits this close to the fitted position
MIN_SPAN_PT = 30.0  # an axis is at least this long
R2_MIN = 0.999
MAX_CLUSTERS = 12
COLOR_DIST = 32.0  # RGB distance under which two paints are one cluster
WHITE = 246

_NUM = re.compile(
    r"^[(]?(?P<sign>[−–\-+]?)[$€£¥]?(?P<num>\d{1,3}(?:[,  ]\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
    r"\s?(?P<suf>%|bn|tn|mn|[kKmMbBtT])?[)]?$"
)
_MULT = {"k": 1e3, "m": 1e6, "mn": 1e6, "b": 1e9, "bn": 1e9, "t": 1e12, "tn": 1e12}


def tick_value(text: str) -> float | None:
    """The number a tick label prints: "−20%", "1,000", "$5", "(3.5)", "50k"; None for anything else."""
    t = text.strip()
    m = _NUM.match(t)
    if m is None:
        return None
    v = float(re.sub(r"[,  ]", "", m.group("num")))
    v *= _MULT.get((m.group("suf") or "").lower(), 1.0)
    neg = m.group("sign") in ("-", "−", "–") or (t.startswith("(") and t.endswith(")"))
    return -v if neg else v


@dataclass
class AxisFit:
    orient: str  # "v": labels in a column; "h": labels in a row
    n: int  # labels in the aligned group
    inliers: int
    r2: float
    log: bool
    span_pt: float
    year_like: bool  # consecutive calendar years: a time or category axis, not a value axis
    values: tuple[float, ...] = ()


def _r2(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0 or syy == 0:
        return 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    return (sxy * sxy) / (sxx * syy)


def _ransac(coords: list[float], values: list[float]) -> tuple[list[int], float]:
    """The largest set of labels on one line coord = a * value + b (each within INLIER_PT), and its R^2."""
    best: list[int] = []
    best_err = math.inf
    idx = range(len(coords))
    for i, j in combinations(idx, 2):
        if values[i] == values[j] or coords[i] == coords[j]:
            continue
        a = (coords[j] - coords[i]) / (values[j] - values[i])
        b = coords[i] - a * values[i]
        errs = [abs(coords[k] - (a * values[k] + b)) for k in idx]
        inl = [k for k in idx if errs[k] <= INLIER_PT]
        err = sum(errs[k] for k in inl)
        if len(inl) > len(best) or (len(inl) == len(best) and err < best_err):
            best, best_err = inl, err
    if len(best) < 2:
        return [], 0.0
    if len({values[k] for k in best}) != len(best):
        return [], 0.0  # one value printed twice on the line: not a scale
    return best, _r2([values[k] for k in best], [coords[k] for k in best])


def _year_like(values: list[float]) -> bool:
    return all(v == int(v) and 1900 <= v <= 2100 for v in values)


def _fit_group(members: list[tuple[float, float]], orient: str) -> AxisFit | None:
    """members: (coordinate along the axis, value)."""
    members = sorted(set(members))[:40]
    if len(members) < 2:
        return None
    coords = [m[0] for m in members]
    values = [m[1] for m in members]
    inl, r2 = _ransac(coords, values)
    log = False
    if all(v > 0 for v in values) and len(members) >= 3:
        inl_log, r2_log = _ransac(coords, [math.log10(v) for v in values])
        if len(inl_log) > len(inl) and len(inl_log) >= 3:
            inl, r2, log = inl_log, r2_log, True
    if len(inl) < 2:
        return None
    span = max(coords[k] for k in inl) - min(coords[k] for k in inl)
    if span < MIN_SPAN_PT:
        return None
    vals = [values[k] for k in inl]
    return AxisFit(orient, len(members), len(inl), r2, log, span, _year_like(vals), tuple(vals))


def _groups(nums: list[tuple[PtWord, float]], key) -> list[list[tuple[PtWord, float]]]:
    ordered = sorted(nums, key=lambda m: key(m[0]))
    out: list[list[tuple[PtWord, float]]] = []
    for m in ordered:
        if out and key(m[0]) - key(out[-1][-1][0]) <= ALIGN_PT:
            out[-1].append(m)
        else:
            out.append([m])
    return [g for g in out if len(g) >= 2]


def find_axes(words: list[PtWord]) -> list[AxisFit]:
    nums = [(w, v) for w in words if (v := tick_value(w.text)) is not None]
    fits: list[AxisFit] = []
    seen: set[tuple[str, tuple[float, ...]]] = set()
    keys = {
        "v": (lambda w: w.x1, lambda w: w.x0, lambda w: w.cx),
        "h": (lambda w: w.cy, lambda w: w.y1),
    }
    for orient, fns in keys.items():
        for key in fns:
            for g in _groups(nums, key):
                fit = _fit_group([((w.cy if orient == "v" else w.cx), v) for w, v in g], orient)
                if fit is None:
                    continue
                sig = (orient, tuple(sorted(fit.values)))
                if sig not in seen:
                    seen.add(sig)
                    fits.append(fit)
    return fits


def colour_clusters(shapes: list, page_w: float, page_h: float) -> tuple[int, int]:
    """(clusters, chromatic clusters) among the paints of the page's marks. Page-sized panels and white fills
    are background; a cluster needs two shapes, or one in a hundred of them."""
    paints: Counter = Counter()
    for s in shapes:
        pts = [p for sub in s.subpaths for p in sub]
        if not pts:
            continue
        w = max(p[0] for p in pts) - min(p[0] for p in pts)
        h = max(p[1] for p in pts) - min(p[1] for p in pts)
        if w * h > 0.5 * page_w * page_h:
            continue
        colour = s.fill if s.fill is not None else s.stroke
        if colour is None or min(colour) >= WHITE:
            continue
        paints[colour] += 1
    centres: list[list[float]] = []
    counts: list[int] = []
    for colour, n in paints.most_common():
        for i, c in enumerate(centres):
            if math.dist(colour, c) <= COLOR_DIST:
                counts[i] += n
                break
        else:
            centres.append(list(colour))
            counts.append(n)
    total = sum(counts)
    keep = [c for c, n in zip(centres, counts, strict=True) if n >= max(2, 0.01 * total)]
    chroma = [c for c in keep if max(c) - min(c) > 40]
    return len(keep), len(chroma)


def count_paths(example_id: str) -> int:
    from docparse.pdf.graphics import page_shapes

    with open_page(pdf_path(example_id)) as page:
        return len(page_shapes(page))


def audit_page(example_id: str) -> dict:
    from docparse.pdf.graphics import page_shapes

    with open_page(pdf_path(example_id)) as page:
        pw, ph = page_size(page)
        words = words_pt(page)
        shapes = page_shapes(page)
    axes = find_axes(words)
    n_numeric = sum(1 for w in words if tick_value(w.text) is not None)
    value_axes = [a for a in axes if not a.year_like]
    good3 = [a for a in value_axes if a.inliers >= 3 and a.r2 > R2_MIN]
    good2 = [a for a in value_axes if a.inliers >= 2 and a.r2 > R2_MIN]
    clusters, chroma = colour_clusters(shapes, pw, ph)
    meta = gt_json(example_id)  # labels the outcome only; never an input to the fit
    tables = (meta.get("metadata") or {}).get("chart_tables") or []
    if good3:
        reason = "pass"
    elif n_numeric < 2:
        reason = "no numeric text (labels drawn as outlines, or none printed)"
    elif not axes:
        reason = "numbers printed but none aligned as an axis"
    elif not value_axes:
        reason = "only a year / time axis calibrates (no value ticks)"
    elif good2:
        reason = "value axis has only 2 ticks (fit not falsifiable)"
    else:
        reason = "aligned numbers are not linear or log (R^2 below 0.999)"
    return {
        "id": example_id,
        "paths": len(shapes),
        "numeric_words": n_numeric,
        "value_axes_3": len(good3),
        "value_axes_2": len(good2),
        "log_axes": sum(a.log for a in good3),
        "best_inliers": max((a.inliers for a in value_axes), default=0),
        "clusters": clusters,
        "chroma_clusters": chroma,
        "pass_3": bool(good3),
        "pass_2": bool(good2),
        "colours_ok": 1 <= clusters <= MAX_CLUSTERS,
        "reason": reason,
        "gt_charts": len(tables),
        "gt_types": sorted({str(t.get("chart_type") or "") for t in tables}),
        "tag_3d": "3d_chart" in (meta.get("tags") or []),
    }
