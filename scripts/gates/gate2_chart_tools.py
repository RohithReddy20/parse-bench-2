"""Gate 2 chart measurement tools: what the model's Python session can call on one chart crop.

Standalone on purpose (pypdfium2, numpy and Pillow only): the same file runs on the Colab VM and in the unit
tests. All coordinates are pixels of the chart crop, origin top-left.

    load_chart(pdf, page, box)   one chart region of one page: the crop at 2048 px or more on its long side,
                                 the text-layer words and the vector paths inside it
    ChartTools(chart)            the session's tools:
        paths() words() crop() color_at() color_mask() profile() trace_line_columns()
        fit_axis() axes() legend() overlay_markers() verify() submit()
    primed_image(chart)          the crop with value-calibrated ruler lines and numbered tags (ticks, swatches)
    fit_axis / find_axes         linear or log pixel-to-value mapping by RANSAC over tick labels
    verify_marks                 the deterministic mark-hit check behind the acceptance rule
    ensemble_tables              the fallback: several reads of one crop -> per-cell MAD-filtered median
    LoopStopper                  stops a generation that repeats itself
    serve(dir)                   the sandbox worker: runs code blocks from stdin in one persistent namespace

    python gate2_chart_tools.py --serve <session dir>     (started by the runner, one per chart episode)
"""

from __future__ import annotations

import contextlib
import ctypes
import io
import json
import math
import re
import signal
import sys
import traceback
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

MIN_LONG_SIDE = 2048  # pixels of the crop's long side
MAX_PX_PER_PT = 8.0
MAX_PAGE_PIXELS = 12_000_000  # a rotated page is rendered whole, then cropped
ALIGN_PT = 2.5  # tick labels of one axis share an edge or a centre to this
INLIER_PT = 1.5  # a tick is an inlier when its label sits this close to the fitted position
MIN_SPAN_PT = 30.0
R2_MIN = 0.999
HIT_PX = 3.0  # a plotted point counts as on a mark within this distance
HIT_RATE = 0.95
VALUE_TOL = 0.01  # a value may differ from the axis reading of its own pixel by this share of the axis range
STDOUT_LIMIT = 6000
MAX_IMAGES_PER_CALL = 2

_NUM = re.compile(
    r"^[(]?(?P<sign>[−–\-+]?)[$€£¥]?"
    r"(?P<num>\d{1,3}(?:[,   ]\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
    r"\s?(?P<suf>%|bn|tn|mn|[kKmMbBtT])?[)]?$"
)
_MULT = {"k": 1e3, "m": 1e6, "mn": 1e6, "b": 1e9, "bn": 1e9, "t": 1e12, "tn": 1e12}


def tick_value(text: str) -> float | None:
    """The number a tick label prints: "-20%", "1,000", "$5", "(3.5)", "50k"; None for anything else."""
    t = text.strip()
    m = _NUM.match(t)
    if m is None:
        return None
    v = float(re.sub(r"[,   ]", "", m.group("num")))
    v *= _MULT.get((m.group("suf") or "").lower(), 1.0)
    neg = m.group("sign") in ("-", "−", "–") or (t.startswith("(") and t.endswith(")"))
    return -v if neg else v


# --------------------------------------------------------------------------- axis calibration


@dataclass(frozen=True)
class AxisFit:
    """pixel = a * f(value) + b, with f the identity ("linear") or log10 ("log")."""

    scale: str
    a: float
    b: float
    r2: float
    inliers: tuple[int, ...]
    n: int

    @property
    def ok(self) -> bool:
        return len(self.inliers) >= 3 and self.r2 > R2_MIN

    def to_pixel(self, value: float) -> float:
        return self.a * (math.log10(value) if self.scale == "log" else value) + self.b

    def to_value(self, pixel: float) -> float:
        t = (pixel - self.b) / self.a
        return 10.0**t if self.scale == "log" else t

    def summary(self) -> dict:
        return {"scale": self.scale, "a": self.a, "b": self.b, "r2": round(self.r2, 6), "inliers": len(self.inliers),
                "ticks": self.n, "ok": self.ok}  # fmt: skip


def _lstsq(ts: list[float], ps: list[float]) -> tuple[float, float, float]:
    n = len(ts)
    mt, mp = sum(ts) / n, sum(ps) / n
    stt = sum((t - mt) ** 2 for t in ts)
    spp = sum((p - mp) ** 2 for p in ps)
    stp = sum((t - mt) * (p - mp) for t, p in zip(ts, ps, strict=True))
    if stt == 0 or spp == 0:
        return 0.0, mp, 0.0
    a = stp / stt
    return a, mp - a * mt, (stp * stp) / (stt * spp)


def _ransac(ps: list[float], ts: list[float], tol: float) -> list[int]:
    """The largest set of ticks on one line p = a * t + b (each within tol); [] when none is a scale."""
    best: list[int] = []
    best_err = math.inf
    idx = range(len(ps))
    for i, j in combinations(idx, 2):
        if ts[i] == ts[j] or ps[i] == ps[j]:
            continue
        a = (ps[j] - ps[i]) / (ts[j] - ts[i])
        b = ps[i] - a * ts[i]
        errs = [abs(ps[k] - (a * ts[k] + b)) for k in idx]
        inl = [k for k in idx if errs[k] <= tol]
        err = sum(errs[k] for k in inl)
        if len(inl) > len(best) or (len(inl) == len(best) and err < best_err):
            best, best_err = inl, err
    if len(best) < 2 or len({ts[k] for k in best}) != len(best):
        return []  # fewer than two ticks, or one value printed twice on the line
    return best


def fit_axis(pixels, values, scale: str = "auto", tol_px: float | None = None) -> AxisFit:
    """The mapping between pixel positions and tick values. `scale`: "linear", "log" or "auto" (log only when
    it explains strictly more ticks, and at least three). Outlier ticks are left out (RANSAC)."""
    ps = [float(p) for p in pixels]
    vs = [float(v) for v in values]
    if len(ps) != len(vs) or len(ps) < 2:
        raise ValueError("fit_axis needs two or more (pixel, value) pairs of equal length")
    if scale not in ("auto", "linear", "log"):
        raise ValueError('scale is "auto", "linear" or "log"')
    tol = tol_px if tol_px is not None else max(2.0, 0.004 * (max(ps) - min(ps)))
    best: AxisFit | None = None
    if scale in ("auto", "linear"):
        inl = _ransac(ps, vs, tol)
        if inl:
            a, b, r2 = _lstsq([vs[k] for k in inl], [ps[k] for k in inl])
            best = AxisFit("linear", a, b, r2, tuple(inl), len(ps))
    if scale in ("auto", "log") and all(v > 0 for v in vs) and len(ps) >= (3 if scale == "auto" else 2):
        ts = [math.log10(v) for v in vs]
        inl = _ransac(ps, ts, tol)
        if inl and (best is None or (len(inl) > len(best.inliers) and len(inl) >= 3)):
            a, b, r2 = _lstsq([ts[k] for k in inl], [ps[k] for k in inl])
            best = AxisFit("log", a, b, r2, tuple(inl), len(ps))
    if best is None or best.a == 0:
        raise ValueError("no two ticks agree on a scale")
    return best


def _year_like(values: list[float]) -> bool:
    return all(v == int(v) and 1900 <= v <= 2100 for v in values)


def find_axes(words: list[dict], px_per_pt: float) -> list[dict]:
    """Candidate value axes from numeric words aligned in a column (orient "y": the value runs along y) or in
    a row (orient "x"). Best first: calibrated axes, then more inlier ticks."""
    nums = [(w, w["value"]) for w in words if w.get("value") is not None]
    keys = {
        "y": (lambda w: w["bbox"][2], lambda w: w["bbox"][0], lambda w: (w["bbox"][0] + w["bbox"][2]) / 2),
        "x": (lambda w: (w["bbox"][1] + w["bbox"][3]) / 2, lambda w: w["bbox"][3]),
    }
    out: list[dict] = []
    seen: set[tuple[str, tuple[int, ...]]] = set()
    for orient, fns in keys.items():
        for key in fns:
            ordered = sorted(nums, key=lambda m: key(m[0]))
            groups: list[list[tuple[dict, float]]] = []
            for m in ordered:
                if groups and key(m[0]) - key(groups[-1][-1][0]) <= ALIGN_PT * px_per_pt:
                    groups[-1].append(m)
                else:
                    groups.append([m])
            for g in groups:
                g = g[:40]
                if len(g) < 2:
                    continue
                along = 1 if orient == "y" else 0
                ps = [(w["bbox"][along] + w["bbox"][along + 2]) / 2 for w, _ in g]
                try:
                    fit = fit_axis(ps, [v for _, v in g], tol_px=INLIER_PT * px_per_pt)
                except ValueError:
                    continue
                inl = [g[k] for k in fit.inliers]
                span = max(ps[k] for k in fit.inliers) - min(ps[k] for k in fit.inliers)
                sig = (orient, tuple(sorted(w["i"] for w, _ in inl)))
                if span < MIN_SPAN_PT * px_per_pt or sig in seen:
                    continue
                seen.add(sig)
                out.append(
                    {
                        "orient": orient,
                        "ticks": [w["i"] for w, _ in inl],
                        "values": [v for _, v in inl],
                        "pixels": [round(ps[k], 1) for k in fit.inliers],
                        "year_like": _year_like([v for _, v in inl]),
                        "fit": fit,
                    }
                )
    out.sort(key=lambda a: (not a["fit"].ok, a["year_like"], -len(a["ticks"]), -a["fit"].r2))
    for n, a in enumerate(out, 1):
        a["id"] = f"A{n}"
    return out


# --------------------------------------------------------------------------- one chart crop


@dataclass
class Chart:
    image: Image.Image  # the unprimed crop, RGB
    px_per_pt: float
    words: list[dict] = field(default_factory=list)  # {i, text, bbox, value}
    paths: list[dict] = field(default_factory=list)  # {i, kind, fill, stroke, width, bbox, subpaths, closed}
    source: str = "vector"  # "vector": words and paths from the PDF; "raster": pixels only

    @property
    def size(self) -> tuple[int, int]:
        return self.image.size

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.image.save(folder / "crop.png")
        meta = {"px_per_pt": self.px_per_pt, "words": self.words, "paths": self.paths, "source": self.source}
        (folder / "chart.json").write_text(json.dumps(meta), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> Chart:
        meta = json.loads((folder / "chart.json").read_text(encoding="utf-8"))
        with Image.open(folder / "crop.png") as im:
            image = im.convert("RGB")
        return cls(image, meta["px_per_pt"], meta["words"], meta["paths"], meta["source"])


def _display(crop, rot: int):
    cx0, cy0, cx1, cy1 = crop

    def disp(ux: float, uy: float) -> tuple[float, float]:
        if rot == 90:
            return uy - cy0, ux - cx0
        if rot == 180:
            return cx1 - ux, uy - cy0
        if rot == 270:
            return cy1 - uy, cx1 - ux
        return ux - cx0, cy1 - uy

    return disp


def _page_words(page, disp) -> list[tuple[str, list[float]]]:
    """Text-layer words in display points, split at the spaces PDFium reports and at line changes."""
    tp = page.get_textpage()
    out: list[tuple[str, list[float]]] = []
    cur: list | None = None
    try:
        for i in range(tp.count_chars()):
            ch = tp.get_text_range(i, 1)
            if not ch or ch.isspace() or ch in "\r\n\x00￾":
                if cur:
                    out.append((cur[0], cur[1]))
                    cur = None
                continue
            left, bottom, right, top = tp.get_charbox(i)
            (xa, ya), (xb, yb) = disp(left, bottom), disp(right, top)
            box = [min(xa, xb), min(ya, yb), max(xa, xb), max(ya, yb)]
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            if cur:
                height = max(cur[1][3] - cur[1][1], box[3] - box[1])
                if not (box[1] < cur[1][3] + 0.3 * height and box[3] > cur[1][1] - 0.3 * height):
                    out.append((cur[0], cur[1]))
                    cur = None
            if cur:
                cur[0] += ch
                cb = cur[1]
                cur[1] = [min(cb[0], box[0]), min(cb[1], box[1]), max(cb[2], box[2]), max(cb[3], box[3])]
            else:
                cur = [ch, box]
        if cur:
            out.append((cur[0], cur[1]))
    finally:
        tp.close()
    return out


def _mul(m1, m2):
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (a1 * a2 + b1 * c2, a1 * b2 + b1 * d2, c1 * a2 + d1 * c2, c1 * b2 + d1 * d2,
            e1 * a2 + f1 * c2 + e2, e1 * b2 + f1 * d2 + f2)  # fmt: skip


def _page_shapes(page, disp) -> list[dict]:
    """Every painted path in display points. Bezier segments keep their end points only."""
    import pypdfium2.raw as raw

    def matrix(obj):
        m = obj.get_matrix()
        return (m.a, m.b, m.c, m.d, m.e, m.f)

    def colour(fn, obj):
        r, g, b, a = ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint()
        if not fn(obj, ctypes.byref(r), ctypes.byref(g), ctypes.byref(b), ctypes.byref(a)):
            return None
        return [r.value, g.value, b.value]

    out: list[dict] = []
    x, y = ctypes.c_float(), ctypes.c_float()
    for obj in page.get_objects(filter=[raw.FPDF_PAGEOBJ_PATH], max_depth=8):
        m = matrix(obj)
        cont = obj.container
        while cont is not None:
            m = _mul(m, matrix(cont))
            cont = cont.container
        mode, stroke_on = ctypes.c_int(), ctypes.c_int()
        if not raw.FPDFPath_GetDrawMode(obj, ctypes.byref(mode), ctypes.byref(stroke_on)):
            continue
        fill = colour(raw.FPDFPageObj_GetFillColor, obj) if mode.value else None
        stroke = colour(raw.FPDFPageObj_GetStrokeColor, obj) if stroke_on.value else None
        if fill is None and stroke is None:
            continue
        w = ctypes.c_float()
        raw.FPDFPageObj_GetStrokeWidth(obj, ctypes.byref(w))
        a, b, c, d, e, f = m
        subs: list[list[tuple[float, float]]] = []
        closed: list[bool] = []
        bezier = 0
        for i in range(raw.FPDFPath_CountSegments(obj)):
            seg = raw.FPDFPath_GetPathSegment(obj, i)
            kind = raw.FPDFPathSegment_GetType(seg)
            raw.FPDFPathSegment_GetPoint(seg, ctypes.byref(x), ctypes.byref(y))
            p = disp(a * x.value + c * y.value + e, b * x.value + d * y.value + f)
            if kind == raw.FPDF_SEGMENT_MOVETO or not subs:
                subs.append([p])
                closed.append(False)
                bezier = 0
            elif kind == raw.FPDF_SEGMENT_BEZIERTO:
                bezier += 1
                if bezier % 3 == 0:
                    subs[-1].append(p)
            else:
                bezier = 0
                subs[-1].append(p)
            if raw.FPDFPathSegment_GetClose(seg):
                closed[-1] = True
        if subs:
            out.append({"fill": fill, "stroke": stroke, "width": w.value * abs(a * d - b * c) ** 0.5,
                        "subpaths": subs, "closed": closed})  # fmt: skip
    return out


def _kind(shape: dict) -> str:
    subs = shape["subpaths"]
    if shape["fill"] is not None and len(subs) == 1:
        pts = subs[0][:-1] if len(subs[0]) > 1 and subs[0][0] == subs[0][-1] else subs[0]
        if len(pts) == 4:
            xs = sorted({round(p[0], 1) for p in pts})
            ys = sorted({round(p[1], 1) for p in pts})
            if len(xs) == 2 and len(ys) == 2:
                return "rect"
    if shape["fill"] is None:
        return "line"
    return "poly"


def load_chart(pdf_path: str | Path, page_index: int, box: list[float] | None, pad: float = 0.02) -> Chart:
    """One chart region. `box` is [x0, y0, x1, y1] as fractions of the displayed page (None: the whole page).
    The document is opened, read and closed here."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(pdf_path))
    page = None
    try:
        page = pdf[page_index]
        crop_box = page.get_cropbox()
        rot = page.get_rotation() % 360
        disp = _display(crop_box, rot)
        pw, ph = crop_box[2] - crop_box[0], crop_box[3] - crop_box[1]
        if rot in (90, 270):
            pw, ph = ph, pw
        x0, y0, x1, y1 = box or [0.0, 0.0, 1.0, 1.0]
        x0, y0 = max(0.0, x0 - pad) * pw, max(0.0, y0 - pad) * ph
        x1, y1 = min(1.0, x1 + pad) * pw, min(1.0, y1 + pad) * ph
        s = min(MAX_PX_PER_PT, MIN_LONG_SIDE / max(x1 - x0, y1 - y0))
        if rot == 0:  # render the region only: a tenth of the memory of the whole page at this scale
            bitmap = page.render(scale=s, crop=(x0, ph - y1, pw - x1, y0))
            image = bitmap.to_pil().convert("RGB").copy()
        else:
            s = min(s, (MAX_PAGE_PIXELS / (pw * ph)) ** 0.5)
            bitmap = page.render(scale=s)
            full = bitmap.to_pil().convert("RGB")
            image = full.crop((round(x0 * s), round(y0 * s), round(x1 * s), round(y1 * s)))
            full.close()
        bitmap.close()  # the bitmap is not freed with the document
        raw_words = _page_words(page, disp)
        shapes = _page_shapes(page, disp)
    finally:
        if page is not None:
            page.close()
        pdf.close()
    w_px, h_px = image.size

    def to_px(px: float, py: float) -> list[float]:
        return [round((px - x0) * s, 2), round((py - y0) * s, 2)]

    words: list[dict] = []
    for text, b in raw_words:
        bb = to_px(b[0], b[1]) + to_px(b[2], b[3])
        cx, cy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
        if 0 <= cx <= w_px and 0 <= cy <= h_px:
            words.append({"i": len(words), "text": text, "bbox": bb, "value": tick_value(text)})
    paths: list[dict] = []
    for sh in shapes:
        subs = [[to_px(*p) for p in sub] for sub in sh["subpaths"]]
        pts = [p for sub in subs for p in sub]
        bb = [min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)]
        if bb[2] < 0 or bb[3] < 0 or bb[0] > w_px or bb[1] > h_px:
            continue
        paths.append(
            {
                "i": len(paths),
                "kind": _kind(sh),
                "fill": sh["fill"],
                "stroke": sh["stroke"],
                "width": round(sh["width"] * s, 2),
                "bbox": bb,
                "subpaths": subs,
                "closed": sh["closed"],
            }
        )
    marks = [p for p in paths if not _is_guide(p, w_px, h_px)]
    return Chart(image, s, words, paths, "vector" if len(marks) >= 8 else "raster")


def ocr_words(image: Image.Image) -> list[dict]:
    """Words of a raster crop by Tesseract, when it is installed ([] otherwise: the model then reads the tick
    labels itself and calls fit_axis with what it read)."""
    try:
        import pytesseract

        d = pytesseract.image_to_data(image, config="--psm 11", output_type=pytesseract.Output.DICT)
    except Exception:
        return []
    out: list[dict] = []
    for text, conf, x, y, w, h in zip(d["text"], d["conf"], d["left"], d["top"], d["width"], d["height"], strict=True):
        t = text.strip()
        if t and float(conf) >= 40:
            out.append({"i": len(out), "text": t, "bbox": [x, y, x + w, y + h], "value": tick_value(t), "ocr": True})
    return out


# --------------------------------------------------------------------------- geometry of the marks


def _is_white(c) -> bool:
    return c is None or min(c) >= 246


def _is_guide(path: dict, w: float, h: float) -> bool:
    """Frames, backgrounds, axis lines and gridlines: long axis-aligned strokes and panels."""
    x0, y0, x1, y1 = path["bbox"]
    bw, bh = x1 - x0, y1 - y0
    if path["kind"] in ("rect", "poly") and bw * bh > 0.5 * w * h:
        return True
    if _is_white(path["fill"]) and _is_white(path["stroke"]):
        return True
    n = sum(len(s) for s in path["subpaths"])
    if path["kind"] == "line" and n <= 2 and ((bh <= 1.5 and bw > 0.5 * w) or (bw <= 1.5 and bh > 0.5 * h)):
        return True
    return False


def _colour_of(path: dict):
    return path["fill"] if path["fill"] is not None else path["stroke"]


def _segments(paths: list[dict]) -> np.ndarray:
    segs: list[list[float]] = []
    for p in paths:
        for sub, closed in zip(p["subpaths"], p["closed"], strict=True):
            pts = sub + [sub[0]] if (closed or p["kind"] != "line") and len(sub) > 2 else sub
            if len(pts) == 1:
                segs.append([*pts[0], *pts[0]])
            for a, b in zip(pts, pts[1:], strict=False):
                segs.append([a[0], a[1], b[0], b[1]])
    return np.asarray(segs, dtype=np.float64).reshape(-1, 4)


def _dist_to_segments(x: float, y: float, segs: np.ndarray) -> float:
    if len(segs) == 0:
        return math.inf
    ax, ay, bx, by = segs[:, 0], segs[:, 1], segs[:, 2], segs[:, 3]
    dx, dy = bx - ax, by - ay
    den = dx * dx + dy * dy
    t = np.clip(((x - ax) * dx + (y - ay) * dy) / np.where(den == 0, 1.0, den), 0.0, 1.0)
    return float(np.sqrt((ax + t * dx - x) ** 2 + (ay + t * dy - y) ** 2).min())


def _background(arr: np.ndarray) -> np.ndarray:
    """The crop's background colour: the most common colour on a coarse grid."""
    small = arr[::8, ::8].reshape(-1, 3).astype(np.int64) // 8
    codes = small[:, 0] * 1024 + small[:, 1] * 32 + small[:, 2]
    top = np.bincount(codes).argmax()
    return np.array([(top // 1024) * 8 + 4, ((top // 32) % 32) * 8 + 4, (top % 32) * 8 + 4], dtype=np.float64)


def verify_marks(chart: Chart, table: dict, axes: list[dict] | None = None, tol: float = HIT_PX) -> dict:
    """The deterministic acceptance checks on a measured table.

    mark hit      each point's `px` lies within `tol` pixels of a real mark: an edge of a vector path of the
                  series colour (any non-guide path when the series has no colour or none matches), or, on a
                  raster crop, a pixel of the series colour (any non-background pixel without one).
    value         each `value` equals the reading of its own `px` on the table's value axis, to VALUE_TOL of
                  the axis range (only when the table names an axis: {"axis": "A1"} or {"axis": {...fit...}}).
    """
    arr = np.asarray(chart.image, dtype=np.float64)
    h, w = arr.shape[:2]
    marks = [p for p in chart.paths if not _is_guide(p, w, h)]
    use_vector = chart.source == "vector" and len(marks) > 0
    fit, along = _table_axis(table, axes)
    bg = _background(arr)
    points = hits = consistent = checked = 0
    misses: list[dict] = []
    unbound: list[str] = []
    for series in table.get("series") or []:
        colour = series.get("color")
        name = str(series.get("name", ""))
        pts = series.get("points") or []
        if not pts:
            unbound.append(name)
        cand = marks
        if use_vector and colour is not None:
            same = [p for p in marks if _colour_of(p) is not None and math.dist(_colour_of(p), colour) <= 48]
            cand = same or marks
        segs = _segments(cand) if use_vector else None
        for pt in pts:
            points += 1
            px = pt.get("px")
            if not px or len(px) != 2:
                misses.append({"series": name, "x": pt.get("x"), "why": "no px"})
                continue
            x, y = float(px[0]), float(px[1])
            if segs is not None:
                d = _dist_to_segments(x, y, segs)
            else:
                xa, xb = int(max(0, x - tol)), int(min(w, x + tol + 1))
                ya, yb = int(max(0, y - tol)), int(min(h, y + tol + 1))
                win = arr[ya:yb, xa:xb].reshape(-1, 3)
                ref = np.asarray(colour, dtype=np.float64) if colour is not None else None
                if len(win) == 0:
                    near = False
                elif ref is not None:
                    near = bool((np.linalg.norm(win - ref, axis=1) <= 60).any())
                else:
                    near = bool((np.linalg.norm(win - bg, axis=1) > 60).any())
                d = 0.0 if near else math.inf
            if d <= tol:
                hits += 1
            else:
                misses.append({"series": name, "x": pt.get("x"), "px": [round(x, 1), round(y, 1)],
                               "dist": None if math.isinf(d) else round(d, 1)})  # fmt: skip
            if fit is not None and isinstance(pt.get("value"), (int, float)):
                checked += 1
                lo, hi = fit.to_value(0.0), fit.to_value(float(h if along == 1 else w))
                reading = fit.to_value(y if along == 1 else x)
                if abs(reading - float(pt["value"])) <= VALUE_TOL * abs(hi - lo):
                    consistent += 1
    rate = hits / points if points else 0.0
    return {
        "points": points,
        "hits": hits,
        "hit_rate": round(rate, 4),
        "value_checked": checked,
        "value_consistent": consistent,
        "axis_ok": bool(fit is not None and fit.ok),
        "unbound_series": unbound,
        "misses": misses[:12],
        "pass": bool(
            points > 0 and rate >= HIT_RATE and not unbound and fit is not None and fit.ok and consistent == checked
        ),  # fmt: skip
    }


def _table_axis(table: dict, axes: list[dict] | None) -> tuple[AxisFit | None, int]:
    ref = table.get("axis")
    if isinstance(ref, str):
        for a in axes or []:
            if a["id"] == ref:
                return a["fit"], 1 if a["orient"] == "y" else 0
        return None, 1
    if isinstance(ref, dict) and {"a", "b"} <= set(ref):
        fit = AxisFit(ref.get("scale", "linear"), float(ref["a"]), float(ref["b"]), float(ref.get("r2", 0.0)),
                      tuple(range(int(ref.get("inliers", 0)))), int(ref.get("ticks", 0)))  # fmt: skip
        return fit, 0 if ref.get("orient") == "x" else 1
    return None, 1


# --------------------------------------------------------------------------- drawing


def _font(size: int):
    for name in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _tag(draw: ImageDraw.ImageDraw, x: float, y: float, text: str, font, fill, ink=(255, 255, 255)) -> None:
    left, top, right, bottom = draw.textbbox((x, y), text, font=font)
    draw.rectangle([left - 2, top - 1, right + 2, bottom + 1], fill=fill)
    draw.text((x, y), text, font=font, fill=ink)


def _fmt(v: float) -> str:
    return f"{v:.6g}"


def find_legend(chart: Chart) -> list[dict]:
    """Legend swatches: a small coloured path with a word just to its right on the same line."""
    s = chart.px_per_pt
    w, h = chart.size
    out: list[dict] = []
    seen: set[str] = set()
    for p in chart.paths:
        colour = _colour_of(p)
        x0, y0, x1, y1 = p["bbox"]
        if colour is None or _is_white(colour) or _is_guide(p, w, h):
            continue
        if not (2 * s <= max(x1 - x0, y1 - y0) <= 28 * s and min(x1 - x0, y1 - y0) <= 14 * s):
            continue
        cy = (y0 + y1) / 2
        right = [wd for wd in chart.words if wd["bbox"][1] - 2 * s <= cy <= wd["bbox"][3] + 2 * s
                 and 0 <= wd["bbox"][0] - x1 <= 14 * s and wd["value"] is None]  # fmt: skip
        if not right:
            continue
        first = min(right, key=lambda wd: wd["bbox"][0])
        label, end = [first["text"]], first["bbox"][2]
        line_h = first["bbox"][3] - first["bbox"][1]
        for wd in sorted(chart.words, key=lambda wd: wd["bbox"][0]):
            same = abs((wd["bbox"][1] + wd["bbox"][3]) / 2 - (first["bbox"][1] + first["bbox"][3]) / 2) < 0.5 * line_h
            if wd is not first and same and 0 <= wd["bbox"][0] - end <= 0.9 * line_h:
                label.append(wd["text"])
                end = wd["bbox"][2]
        text = " ".join(label)
        if text in seen:
            continue
        seen.add(text)
        out.append({"id": f"L{len(out) + 1}", "label": text, "rgb": list(colour), "bbox": [x0, y0, x1, y1],
                    "path": p["i"]})  # fmt: skip
    return out


def _ruler_values(fit: AxisFit, ticks: list[float]) -> tuple[list[float], list[float]]:
    """Major ruler values (the labelled ticks) and four minor ones between neighbours (linear axes)."""
    major = sorted(set(ticks))
    minor: list[float] = []
    if fit.scale == "linear":
        for a, b in zip(major, major[1:], strict=False):
            minor += [a + (b - a) * k / 5 for k in range(1, 5)]
    return major, minor


def primed_image(chart: Chart, axes: list[dict] | None = None, legend: list[dict] | None = None) -> Image.Image:
    """The crop with (a) light ruler lines at the calibrated tick values, each labelled with its value, and
    (b) numbered tags: T<n> on tick labels (n is the word index) and L<n> on legend swatches."""
    axes = find_axes(chart.words, chart.px_per_pt) if axes is None else axes
    legend = find_legend(chart) if legend is None else legend
    base = chart.image.convert("RGBA")
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    w, h = base.size
    font = _font(max(12, round(w / 150)))
    drawn: set[str] = set()
    tagged: set[int] = set()
    for axis in axes:
        if not axis["fit"].ok or axis["orient"] in drawn:
            continue
        drawn.add(axis["orient"])
        major, minor = _ruler_values(axis["fit"], axis["values"])
        for values, alpha, width in ((minor, 45, 1), (major, 110, 2)):
            for v in values:
                p = axis["fit"].to_pixel(v)
                if axis["orient"] == "y" and 0 <= p <= h:
                    draw.line([(0, p), (w, p)], fill=(0, 160, 220, alpha), width=width)
                elif axis["orient"] == "x" and 0 <= p <= w:
                    draw.line([(p, 0), (p, h)], fill=(0, 160, 220, alpha), width=width)
        for v in major:
            p = axis["fit"].to_pixel(v)
            if axis["orient"] == "y" and 0 <= p <= h:
                _tag(draw, w - 8 * len(_fmt(v)) - 20, p - 8, _fmt(v), font, (0, 110, 170, 200))
            elif axis["orient"] == "x" and 0 <= p <= w:
                _tag(draw, p + 3, 4, _fmt(v), font, (0, 110, 170, 200))
        for i in axis["ticks"]:
            if i in tagged:
                continue
            tagged.add(i)
            x0, y0, x1, y1 = chart.words[i]["bbox"]
            draw.rectangle([x0 - 2, y0 - 2, x1 + 2, y1 + 2], outline=(220, 0, 160, 230), width=2)
            _tag(draw, x0 - 2, y0 - 2 - font.size, f"T{i}", font, (220, 0, 160, 230))
    for sw in legend:
        x0, y0, x1, y1 = sw["bbox"]
        draw.rectangle([x0 - 3, y0 - 3, x1 + 3, y1 + 3], outline=(255, 120, 0, 240), width=2)
        _tag(draw, x0 - 3, y0 - 3 - font.size, sw["id"], font, (255, 120, 0, 240))
    return Image.alpha_composite(base, layer).convert("RGB")


def overlay_markers(chart: Chart, table: dict) -> Image.Image:
    """The measured points drawn back onto the UNPRIMED crop: a crosshair at every `px`, numbered per series,
    with the value next to it. What the checking turn looks at."""
    out = chart.image.copy()
    draw = ImageDraw.Draw(out)
    w, _ = out.size
    r = max(8, round(w / 170))
    font = _font(max(12, round(w / 140)))
    palette = [(255, 0, 200), (0, 200, 255), (255, 140, 0), (120, 255, 0), (160, 80, 255), (255, 60, 60)]
    for si, series in enumerate(table.get("series") or []):
        ink = palette[si % len(palette)]
        for pi, pt in enumerate(series.get("points") or []):
            px = pt.get("px")
            if not px or len(px) != 2:
                continue
            x, y = float(px[0]), float(px[1])
            for width, colour in ((5, (0, 0, 0)), (2, ink)):
                draw.line([(x - r, y), (x + r, y)], fill=colour, width=width)
                draw.line([(x, y - r), (x, y + r)], fill=colour, width=width)
            draw.ellipse([x - r / 2, y - r / 2, x + r / 2, y + r / 2], outline=ink, width=2)
            value = pt.get("value")
            label = f"{si + 1}.{pi + 1}" + (f" {_fmt(float(value))}" if isinstance(value, (int, float)) else "")
            _tag(draw, x + r + 2, y - r - font.size, label, font, (0, 0, 0), ink)
    return out


# --------------------------------------------------------------------------- the model's tools


class ChartTools:
    """The functions of one chart's Python session. `images` collects what a call wants shown to the model."""

    def __init__(self, chart: Chart):
        self.chart = chart
        self.arr = np.asarray(chart.image)
        self._axes = find_axes(chart.words, chart.px_per_pt)
        self._legend = find_legend(chart)
        self.images: list[Image.Image] = []
        self.submitted: dict | None = None
        self.last_verify: dict | None = None
        self.gave_up: str | None = None

    # reading the chart ---------------------------------------------------------------------------
    def _in(self, bbox, box) -> bool:
        return box is None or not (bbox[2] < box[0] or bbox[3] < box[1] or bbox[0] > box[2] or bbox[1] > box[3])

    def paths(self, color=None, tol: float = 40, kind: str | None = None, box=None, guides: bool = False) -> list:
        """Vector paths as dicts: i, kind ("rect", "line", "poly"), fill, stroke, width, bbox, n (points).
        Filter by colour (RGB distance to fill or stroke within tol), kind and box. Frames, axis lines and
        gridlines are left out unless guides=True. Empty on a raster chart."""
        w, h = self.chart.size
        out = []
        for p in self.chart.paths:
            if not guides and _is_guide(p, w, h):
                continue
            if kind is not None and p["kind"] != kind:
                continue
            c = _colour_of(p)
            if color is not None and (c is None or math.dist(c, color) > tol):
                continue
            if not self._in(p["bbox"], box):
                continue
            out.append({"i": p["i"], "kind": p["kind"], "fill": p["fill"], "stroke": p["stroke"],
                        "width": p["width"], "bbox": [round(v, 1) for v in p["bbox"]],
                        "n": sum(len(s) for s in p["subpaths"])})  # fmt: skip
        return out

    def path_points(self, i: int) -> np.ndarray:
        """All points of path i as an (n, 2) array of [x, y] (a line chart's data points are its vertices)."""
        p = self.chart.paths[i]
        return np.asarray([pt for sub in p["subpaths"] for pt in sub], dtype=np.float64).reshape(-1, 2)

    def words(self, box=None, numeric: bool = False) -> list:
        """Words as dicts: i, text, bbox, value (the number a tick label prints, else None)."""
        return [dict(w) for w in self.chart.words
                if self._in(w["bbox"], box) and (not numeric or w["value"] is not None)]  # fmt: skip

    def crop(self, box, zoom: float = 2.0) -> str:
        """Show a zoomed view of box = [x0, y0, x1, y1]. The image comes back with this call's result."""
        if len(self.images) >= MAX_IMAGES_PER_CALL:
            return f"not shown: at most {MAX_IMAGES_PER_CALL} images per call"
        w, h = self.chart.size
        x0, y0, x1, y1 = (max(0, int(box[0])), max(0, int(box[1])), min(w, int(box[2])), min(h, int(box[3])))
        if x1 - x0 < 4 or y1 - y0 < 4:
            raise ValueError("crop box is empty")
        view = self.chart.image.crop((x0, y0, x1, y1))
        z = max(0.25, min(float(zoom), 8.0, 1536 / max(view.size)))
        view = view.resize((max(1, round(view.width * z)), max(1, round(view.height * z))), Image.LANCZOS)
        self.images.append(view)
        return f"image {len(self.images)}: box {[x0, y0, x1, y1]} at zoom {z:.2f}"

    def color_at(self, x: float, y: float) -> list[int]:
        """The median RGB of the 3x3 pixels around (x, y)."""
        h, w = self.arr.shape[:2]
        xi, yi = int(min(max(x, 1), w - 2)), int(min(max(y, 1), h - 2))
        return [int(v) for v in np.median(self.arr[yi - 1 : yi + 2, xi - 1 : xi + 2].reshape(-1, 3), axis=0)]

    def color_mask(self, rgb, tol: float = 40, box=None) -> np.ndarray:
        """A boolean (height, width) array: pixels within RGB distance tol of rgb (inside box, when given)."""
        d = np.linalg.norm(self.arr.astype(np.int32) - np.asarray(rgb, dtype=np.int32), axis=2)
        mask = d <= tol
        if box is not None:
            keep = np.zeros_like(mask)
            keep[max(0, int(box[1])) : int(box[3]), max(0, int(box[0])) : int(box[2])] = True
            mask &= keep
        return mask

    def profile(self, mask: np.ndarray, axis: str = "x") -> np.ndarray:
        """Mask pixels per column (axis "x") or per row (axis "y")."""
        return mask.sum(axis=0 if axis == "x" else 1)

    def trace_line_columns(self, mask: np.ndarray, xs, y_hint: float | None = None, band: int = 1) -> list:
        """The y of one curve at each x of xs (ascending), from a colour mask. Where several curves cross the
        column, the run closest to the curve's own continuation (last y plus its slope) is taken, so a trace
        keeps its line through an intersection. None where the column holds no mask pixel."""
        return trace_line_columns(mask, xs, y_hint, band)

    # calibrating and reporting -------------------------------------------------------------------
    def fit_axis(self, pixels, values, scale: str = "auto") -> AxisFit:
        """pixel <-> value mapping from tick positions; .to_value(px), .to_pixel(v), .r2, .scale, .ok."""
        return fit_axis(pixels, values, scale)

    def axes(self) -> list:
        """Axes already fitted from the tick labels: id, orient ("y": value along y), ticks (word indices),
        values, pixels, year_like, fit (an AxisFit). Best first."""
        return self._axes

    def legend(self) -> list:
        """Legend swatches found next to words: id, label, rgb, bbox."""
        return self._legend

    def overlay_markers(self, table) -> str:
        """Draw the points of a table (or of a list of tables) back onto the chart and show it. Use it before
        submit."""
        if len(self.images) >= MAX_IMAGES_PER_CALL:
            return f"not shown: at most {MAX_IMAGES_PER_CALL} images per call"
        tables = _as_tables(table)
        merged = {"series": [s for t in tables for s in t.get("series") or []]}
        self.images.append(overlay_markers(self.chart, merged))
        return (
            f"image {len(self.images)}: overlay of {sum(len(s.get('points') or []) for s in merged['series'])} points"
        )

    def verify(self, table) -> dict:
        """The deterministic check: how many points sit on a real mark, and whether each value matches the
        axis reading of its pixel. For a list of tables: one result each, and "pass" only when all pass.
        submit() runs it too."""
        results = [verify_marks(self.chart, t, self._axes) for t in _as_tables(table)]
        self.last_verify = results[0] if isinstance(table, dict) else {
            "pass": all(r["pass"] for r in results), "tables": results}  # fmt: skip
        return self.last_verify

    def submit(self, table) -> dict:
        """Hand in the final table, or a list with one table per chart when the crop holds several charts
        (see the task for the shape). Returns the verification result."""
        tables = _as_tables(table)
        for t in tables:
            check_table(t)
        self.submitted = {"tables": tables}
        return self.verify(table)

    def give_up(self, reason: str) -> str:
        """Say that this chart cannot be measured with these tools (3D perspective, a pie, no axis). The page
        then keeps the reading-based table."""
        self.gave_up = str(reason)[:300]
        return "noted"

    def hints(self) -> dict:
        """What is known before the first turn: the fitted axes, the legend and what kind of marks exist."""
        w, h = self.chart.size
        marks = [p for p in self.chart.paths if not _is_guide(p, w, h)]
        colours: dict[tuple, dict] = {}
        for p in marks:
            c = _colour_of(p)
            key = next((k for k in colours if math.dist(k, c) <= 32), tuple(c))
            entry = colours.setdefault(key, {"rgb": list(key), "rect": 0, "line": 0, "poly": 0})
            entry[p["kind"]] += 1
        top = sorted(colours.values(), key=lambda e: -(e["rect"] + e["line"] + e["poly"]))[:10]
        return {
            "width": w,
            "height": h,
            "source": self.chart.source,
            "words": len(self.chart.words),
            "axes": [{"id": a["id"], "orient": a["orient"], "values": a["values"], "ticks": a["ticks"],
                      "year_like": a["year_like"], **a["fit"].summary()} for a in self._axes[:6]],
            "legend": [{k: sw[k] for k in ("id", "label", "rgb")} for sw in self._legend],
            "mark_colours": top,
        }  # fmt: skip

    def namespace(self) -> dict:
        names = (
            "paths path_points words crop color_at color_mask profile trace_line_columns fit_axis axes legend "
            "overlay_markers verify submit give_up"
        ).split()
        ns: dict[str, Any] = {n: getattr(self, n) for n in names}
        ns.update(np=np, math=math, WIDTH=self.chart.size[0], HEIGHT=self.chart.size[1], SOURCE=self.chart.source)
        return ns


def _as_tables(table) -> list[dict]:
    tables = table if isinstance(table, list) else [table]
    if not tables or not all(isinstance(t, dict) for t in tables):
        raise ValueError("a table is a dict; several charts in one crop are a list of tables")
    return tables


def check_table(table: dict) -> None:
    if not isinstance(table, dict) or not isinstance(table.get("series"), list) or not table["series"]:
        raise ValueError('a table is {"title": ..., "axis": "A1", "series": [{"name", "color", "points": [...]}]}')
    for s in table["series"]:
        if not isinstance(s, dict) or not isinstance(s.get("points"), list):
            raise ValueError('each series is {"name": str, "color": [r, g, b] or None, "points": [...]}')
        for p in s["points"]:
            if not isinstance(p, dict) or "x" not in p or not isinstance(p.get("value"), (int, float)):
                raise ValueError('each point is {"x": label, "value": number, "px": [x_px, y_px]}')
            if not math.isfinite(float(p["value"])):
                raise ValueError("a value is not finite")


def trace_line_columns(mask: np.ndarray, xs, y_hint: float | None = None, band: int = 1) -> list:
    h, w = mask.shape
    out: list[float | None] = []
    prev: tuple[float, float] | None = None  # (x, y) of the last traced point
    slope = 0.0
    for x in xs:
        xi = int(round(float(x)))
        if not 0 <= xi < w:
            out.append(None)
            continue
        col = mask[:, max(0, xi - band) : xi + band + 1].any(axis=1)
        edges = np.flatnonzero(np.diff(np.concatenate(([0], col.view(np.int8), [0]))))
        runs = [((a + b - 1) / 2.0) for a, b in zip(edges[::2], edges[1::2], strict=True)]
        if not runs:
            out.append(None)
            continue
        if prev is not None:
            want = prev[1] + slope * (xi - prev[0])
        elif y_hint is not None:
            want = float(y_hint)
        else:
            want = None
        y = min(runs, key=lambda r: abs(r - want)) if want is not None else runs[0] if len(runs) == 1 else None
        if y is None:  # several curves and nothing to choose by yet
            out.append(None)
            continue
        if prev is not None and xi != prev[0]:
            slope = 0.5 * slope + 0.5 * (y - prev[1]) / (xi - prev[0])
        prev = (xi, y)
        out.append(round(float(y), 2))
    return out


# --------------------------------------------------------------------------- fallback: several reads, one table


def mad_median(values: list[float], k: float = 3.0) -> float:
    """The median of the values that lie within k scaled MADs of the median (all of them when the MAD is 0
    and they agree; the plain median when nothing else can be said)."""
    vs = sorted(float(v) for v in values)
    med = float(np.median(vs))
    mad = float(np.median([abs(v - med) for v in vs]))
    if mad == 0:
        return med
    kept = [v for v in vs if abs(v - med) <= k * 1.4826 * mad]
    return float(np.median(kept or vs))


def _name(text: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text).lower())


def ensemble_tables(samples: list[list[dict]]) -> tuple[list[dict], int]:
    """One table list from several independent reads of the same chart crop. Each read is a list of tables
    {"title", "categories": [...], "series": [{"name", "values": [...]}]}. Reads are grouped by structure
    (chart count, series names, category labels); the largest group wins (the earliest on a tie) and each cell
    is its MAD-filtered median. Returns the tables and how many reads were used."""
    groups: dict[tuple, list[list[dict]]] = {}
    for tables in samples:
        try:
            sig = tuple(
                (tuple(_name(c) for c in t["categories"]), tuple(_name(s["name"]) for s in t["series"])) for t in tables
            )
            ok = all(len(s["values"]) == len(t["categories"]) for t in tables for s in t["series"])
        except (KeyError, TypeError):
            continue
        if ok and sig:
            groups.setdefault(sig, []).append(tables)
    if not groups:
        return [], 0
    best = max(groups.values(), key=len)
    out: list[dict] = []
    for ti, first in enumerate(best[0]):
        series = []
        for si, s in enumerate(first["series"]):
            values: list[float | None] = []
            for ci in range(len(first["categories"])):
                cell = [m[ti]["series"][si]["values"][ci] for m in best]
                nums = [float(v) for v in cell if isinstance(v, (int, float)) and math.isfinite(float(v))]
                values.append(mad_median(nums) if len(nums) * 2 > len(cell) else None)
            series.append({"name": s["name"], "values": values})
        out.append({**{k: first.get(k, "") for k in ("title", "x_label", "y_label", "unit")},
                    "categories": list(first["categories"]), "series": series})  # fmt: skip
    return out, len(best)


# --------------------------------------------------------------------------- loop stopper


class LoopStopper:
    """Feed it the text of a generation as it streams; `feed` returns a reason once the model is looping:
    the tail is one unit repeated, one line keeps coming back, or the output passed its length budget."""

    def __init__(self, max_chars: int = 24000, repeats: int = 4, min_unit: int = 16, max_unit: int = 400,
                 line_repeats: int = 6):  # fmt: skip
        self.max_chars, self.repeats, self.min_unit, self.max_unit = max_chars, repeats, min_unit, max_unit
        self.line_repeats = line_repeats
        self.text = ""
        self._checked = 0
        self.reason: str | None = None

    def feed(self, chunk: str) -> str | None:
        if self.reason:
            return self.reason
        self.text += chunk
        if len(self.text) > self.max_chars:
            self.reason = "length"
        elif len(self.text) - self._checked >= 64:
            self._checked = len(self.text)
            self.reason = self._periodic() or self._lines()
        return self.reason

    def _periodic(self) -> str | None:
        t = self.text
        for unit in range(self.min_unit, min(self.max_unit, len(t) // self.repeats) + 1):
            tail = t[-unit * self.repeats :]
            if tail == tail[:unit] * self.repeats and len(set(tail[:unit])) > 2:
                return "repeat"
        return None

    def _lines(self) -> str | None:
        lines = [ln.strip() for ln in self.text[-6000:].splitlines() if len(ln.strip()) >= 24]
        if lines and max(lines.count(ln) for ln in set(lines[-40:])) >= self.line_repeats:
            return "line-repeat"
        return None


# --------------------------------------------------------------------------- the sandbox worker


class _Timeout(Exception):
    pass


def run_code(tools: ChartTools, ns: dict, code: str, timeout: int = 20) -> dict:
    """Run one code block in the session namespace. Returns stdout (truncated), the error if any, the images
    the block asked to show, and the submitted table with its verification when submit() was called."""
    tools.images = []
    before = tools.submitted
    buf = io.StringIO()
    error = None

    def on_alarm(_signum, _frame):
        raise _Timeout()

    use_alarm = hasattr(signal, "SIGALRM") and timeout > 0
    old = signal.signal(signal.SIGALRM, on_alarm) if use_alarm else None
    if use_alarm:
        signal.alarm(timeout)
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            tree = compile(code, "<chart>", "exec", flags=0x400)  # PyCF_ONLY_AST: echo a last expression
            last = tree.body[-1] if tree.body else None
            import ast

            if isinstance(last, ast.Expr):
                tree.body.pop()
                exec(compile(tree, "<chart>", "exec"), ns)
                value = eval(compile(ast.Expression(last.value), "<chart>", "eval"), ns)
                if value is not None:
                    print(repr(value))
            else:
                exec(compile(tree, "<chart>", "exec"), ns)
    except _Timeout:
        error = f"TimeoutError: the block ran longer than {timeout} s"
    except BaseException as exc:  # noqa: BLE001 - the model's code may raise anything, SystemExit included
        error = "".join(traceback.format_exception_only(type(exc), exc)).strip()[-800:]
    finally:
        if use_alarm:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)
    out = buf.getvalue()
    if len(out) > STDOUT_LIMIT:
        out = (
            out[: STDOUT_LIMIT // 2]
            + f"\n... [{len(out) - STDOUT_LIMIT} characters cut] ...\n"
            + out[-STDOUT_LIMIT // 2 :]
        )
    fresh = tools.submitted is not before
    return {
        "stdout": out,
        "error": error,
        "images": list(tools.images),
        "submitted": tools.submitted if fresh else None,
        "verify": tools.last_verify if fresh else None,
        "gave_up": tools.gave_up,
    }


def _no_network() -> None:
    import socket

    def refuse(*_a, **_k):
        raise OSError("the chart sandbox has no network")

    socket.socket = refuse  # type: ignore[assignment,misc]
    socket.create_connection = refuse  # type: ignore[assignment]


def serve(folder: Path, stdin=None, stdout=None) -> None:
    """One request per line on stdin: {"code": str, "timeout": int}. One reply per line on stdout; images are
    written into the session folder and named in the reply."""
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    _no_network()
    chart = Chart.load(folder)
    tools = ChartTools(chart)
    ns = tools.namespace()
    n = 0
    for line in stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        res = run_code(tools, ns, req["code"], int(req.get("timeout", 20)))
        names = []
        for im in res["images"]:
            n += 1
            name = f"view_{n:03d}.png"
            im.save(folder / name)
            names.append(name)
        res["images"] = names
        stdout.write(json.dumps(res, default=str) + "\n")
        stdout.flush()


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--serve":
        serve(Path(sys.argv[2]))
    else:
        print(__doc__)
