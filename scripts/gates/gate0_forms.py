"""Gate 0C: how many form fields can be found from PDF geometry alone?

Candidate fields come from the page's own drawing, never from a model run here:

    widget     AcroForm widget annotations
    box        closed rectangles, and rectangles formed by separate ruled lines (cells of a ruled grid)
    checkbox   small square boxes and small circles
    comb       runs of equal adjacent small cells, merged into one field
    underline  a horizontal rule that is not an edge of a box: the writing space above it
    leader     (text layer) runs of underscores or dots
    heron      cached `docling-layout-heron` detections of checkbox classes (read from the call cache)

The reference field boxes (`metadata.form_synth.fields[*].field_bbox`, normalised x, y, w, h from the top
left) are used only to count how many fields the candidates cover. Matching is one to one.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import random
import sqlite3
from collections import Counter
from dataclasses import dataclass

from common import DATA, PtWord, dev_ids, gt_json, open_page, page_size, pdf_path, words_pt

SEED = 42
SAMPLE = 50
SNAP = 2.0  # points: line ends meet to this
Rect = tuple[float, float, float, float]


@dataclass
class Cand:
    kind: str
    box: Rect


def sample_ids() -> list[str]:
    return sorted(random.Random(SEED).sample(dev_ids(("forms",)), SAMPLE))


# --------------------------------------------------------------------------- geometry


def _area(b: Rect) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def iou(a: Rect, b: Rect) -> float:
    inter = _area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
    union = _area(a) + _area(b) - inter
    return inter / union if union > 0 else 0.0


def _inside(pt: tuple[float, float], b: Rect, pad: float = 0.0) -> bool:
    return b[0] - pad <= pt[0] <= b[2] + pad and b[1] - pad <= pt[1] <= b[3] + pad


def _centre(b: Rect) -> tuple[float, float]:
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def widgets(page) -> list[Rect]:
    import pypdfium2.raw as raw

    _, ph = page_size(page)
    x0, y0, _x1, y1 = page.get_cropbox()
    out = []
    for i in range(raw.FPDFPage_GetAnnotCount(page.raw)):
        ann = raw.FPDFPage_GetAnnot(page.raw, i)
        try:
            if raw.FPDFAnnot_GetSubtype(ann) != raw.FPDF_ANNOT_WIDGET:
                continue
            r = raw.FS_RECTF()
            if raw.FPDFAnnot_GetRect(ann, ctypes.byref(r)):
                out.append((r.left - x0, y1 - max(r.top, r.bottom), r.right - x0, y1 - min(r.top, r.bottom)))
        finally:
            raw.FPDFPage_CloseAnnot(ann)
    return [b for b in out if _area(b) > 4 and b[3] <= ph + 5]


def _segments(
    shapes: list,
) -> tuple[list[Rect], list[tuple[float, float, float]], list[tuple[float, float, float]], list[Rect]]:
    """(closed rectangles, horizontal segments (y, x0, x1), vertical segments (x, y0, y1), small round shapes)."""
    rects: list[Rect] = []
    hs: list[tuple[float, float, float]] = []
    vs: list[tuple[float, float, float]] = []
    rounds: list[Rect] = []
    for s in shapes:
        for sub, closed in zip(s.subpaths, s.closed, strict=True):
            if len(sub) < 2:
                continue
            xs, ys = [p[0] for p in sub], [p[1] for p in sub]
            b = (min(xs), min(ys), max(xs), max(ys))
            w, h = b[2] - b[0], b[3] - b[1]
            axis = all(abs(p[0] - q[0]) < 0.3 or abs(p[1] - q[1]) < 0.3 for p, q in zip(sub, sub[1:], strict=False))
            if axis and len(sub) >= 4 and (closed or sub[0] == sub[-1]) and w > 3 and h > 3:
                rects.append(b)
                continue
            if axis and (w <= 2.5 or h <= 2.5) and len(sub) >= 4 and s.fill is not None:
                # a thin filled rectangle is a ruled line
                if w >= h:
                    hs.append(((b[1] + b[3]) / 2, b[0], b[2]))
                else:
                    vs.append(((b[0] + b[2]) / 2, b[1], b[3]))
                continue
            if axis and s.stroke is not None:
                for p, q in zip(sub, sub[1:], strict=False):
                    if abs(p[1] - q[1]) < 0.3 and abs(p[0] - q[0]) > 3:
                        hs.append((p[1], min(p[0], q[0]), max(p[0], q[0])))
                    elif abs(p[0] - q[0]) < 0.3 and abs(p[1] - q[1]) > 3:
                        vs.append((p[0], min(p[1], q[1]), max(p[1], q[1])))
                continue
            if not axis and (closed or len(sub) >= 4) and 4 <= w <= 20 and 4 <= h <= 20 and 0.75 <= w / h <= 1.33:
                rounds.append(b)
    return rects, hs, vs, rounds


def _merge_collinear(segs: list[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
    """Join pieces of one ruled line (same level, touching or overlapping)."""
    out: list[list[float]] = []
    for lvl, a, b in sorted(segs, key=lambda s: (round(s[0]), s[1])):
        if out and abs(out[-1][0] - lvl) <= 1.0 and a <= out[-1][2] + SNAP:
            out[-1][2] = max(out[-1][2], b)
        else:
            out.append([lvl, a, b])
    return [(s[0], s[1], s[2]) for s in out]


def _grid_cells(hs, vs) -> list[Rect]:
    """Rectangles bounded by two ruled horizontals and the verticals that cross both."""
    cells: list[Rect] = []
    hs = sorted(hs)
    for i, (y0, a0, b0) in enumerate(hs):
        for y1, a1, b1 in hs[i + 1 :]:
            if y1 - y0 < 5:
                continue
            if y1 - y0 > 120:
                break
            lo, hi = max(a0, a1), min(b0, b1)
            if hi - lo < 5:
                continue
            xs = sorted(
                {round(x, 1) for x, v0, v1 in vs if lo - SNAP <= x <= hi + SNAP and v0 <= y0 + SNAP and v1 >= y1 - SNAP}
            )
            found = False
            for xa, xb in zip(xs, xs[1:], strict=False):
                if xb - xa >= 5:
                    cells.append((xa, y0, xb, y1))
                    found = True
            if found:
                break  # the nearest horizontal below closes the cell
    return cells


def _same(a: Rect, b: Rect) -> bool:
    """One drawn thing: boxes that overlap strongly, or two small boxes one inside the other (a square drawn
    as a fill and an outline, a tick box and its inner mark)."""
    if iou(a, b) > 0.7:
        return True
    small = max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1]) <= 24
    return small and (_inside(_centre(a), b) or _inside(_centre(b), a))


def _dedupe(cands: list[Cand]) -> list[Cand]:
    out: list[Cand] = []
    for c in cands:
        if not any(_same(c.box, o.box) for o in out):
            out.append(c)
    return out


def _text_cover(box: Rect, words: list[PtWord]) -> float:
    """Share of the box's width covered by text-layer words lying inside it."""
    spans = sorted((max(w.x0, box[0]), min(w.x1, box[2])) for w in words if _inside((w.cx, w.cy), box))
    covered, reach = 0.0, box[0]
    for a, b in spans:
        if b > reach:
            covered += b - max(a, reach)
            reach = b
    width = box[2] - box[0]
    return covered / width if width > 0 else 0.0


def _combs(boxes: list[Rect]) -> tuple[list[Rect], set[int]]:
    """Runs of three or more equal small cells side by side: one comb field each."""
    small = [(i, b) for i, b in enumerate(boxes) if 6 <= b[2] - b[0] <= 26 and 8 <= b[3] - b[1] <= 34]
    small.sort(key=lambda ib: (round(ib[1][1] / 3), ib[1][0]))
    runs: list[list[tuple[int, Rect]]] = []
    for i, b in small:
        if runs:
            last = runs[-1][-1][1]
            same_row = abs(last[1] - b[1]) <= 2 and abs(last[3] - b[3]) <= 2
            adjacent = -1.5 <= b[0] - last[2] <= 4 and abs((b[2] - b[0]) - (last[2] - last[0])) <= 2
            if same_row and adjacent:
                runs[-1].append((i, b))
                continue
        runs.append([(i, b)])
    merged, used = [], set()
    for run in runs:
        if len(run) >= 3:
            merged.append((run[0][1][0], run[0][1][1], run[-1][1][2], run[-1][1][3]))
            used.update(i for i, _ in run)
    return merged, used


def leaders(words: list[PtWord]) -> list[Rect]:
    out = []
    for w in words:
        t = w.text
        if (t.count("_") >= 4 and t.count("_") >= 0.6 * len(t)) or (
            len(t) >= 6 and (t.count(".") + t.count("…")) >= 0.9 * len(t)
        ):
            out.append((w.x0, w.y0 - 8, w.x1, w.y1))
    return out


def geometry_candidates(page, shapes: list, words: list[PtWord], strict: bool = False) -> list[Cand]:
    """`strict` adds the two non-field filters (print-filled boxes, underlined text, page-wide rules). They are
    measured as their own tier: on typed forms the value is text too, so they also drop real fields."""
    pw, ph = page_size(page)
    rects, hs, vs, rounds = _segments(shapes)
    for b in rects:  # a drawn rectangle also rules its four edges
        hs += [(b[1], b[0], b[2]), (b[3], b[0], b[2])]
        vs += [(b[0], b[1], b[3]), (b[2], b[1], b[3])]
    hs, vs = _merge_collinear(hs), _merge_collinear(vs)
    boxes = [b for b in rects + _grid_cells(hs, vs) if _area(b) < 0.25 * pw * ph]
    uniq: list[Rect] = []
    for b in sorted(boxes, key=_area):
        if not any(iou(b, u) > 0.7 for u in uniq):
            uniq.append(b)
    # a frame that holds two or more smaller boxes is a container, not a field
    fields = [
        b for b in uniq if sum(1 for o in uniq if o is not b and _area(o) < _area(b) and _inside(_centre(o), b)) < 2
    ]
    comb_boxes, used = _combs(fields)
    cands = [Cand("widget", b) for b in widgets(page)]
    cands += [Cand("comb", b) for b in comb_boxes]
    for i, b in enumerate(fields):
        if i in used:
            continue
        w, h = b[2] - b[0], b[3] - b[1]
        if 4 <= w <= 20 and 4 <= h <= 20 and 0.75 <= w / h <= 1.33:
            cands.append(Cand("checkbox", b))
        elif w >= 12 and 6 <= h <= 120 and (strict is False or _text_cover(b, words) < 0.9):
            cands.append(Cand("box", b))  # strict: a box filled edge to edge with print is a label
    cands += [Cand("checkbox", b) for b in rounds]
    edges = [(b[1], b[0], b[2]) for b in uniq] + [(b[3], b[0], b[2]) for b in uniq]
    for y, a, b in hs:
        if b - a < 18 or b - a > (0.6 if strict else 0.95) * pw:
            continue  # a tick mark, or a rule across the page
        if strict and _text_cover((a, y - 14.0, b, y), words) >= 0.9:
            continue  # strict: underlined text, not a writing line
        if any(abs(y - ey) <= SNAP and a >= ea - SNAP and b <= eb + SNAP for ey, ea, eb in edges):
            continue
        cands.append(Cand("underline", (a, y - 14.0, b, y)))
    return _dedupe(cands)


# --------------------------------------------------------------------------- cached Heron detections

HERON_FIELD = ("checkbox_selected", "checkbox_unselected")
HERON_REGION = ("form", "key_value_region")


def heron_cached(path, page_w: float) -> dict[str, list[Rect]] | None:
    """Cached detections for this PDF's first page, in points; None when the page is not in the call cache.
    Reads the cache files only: no model is loaded."""
    import zstandard

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    db = sqlite3.connect(f"file:{DATA / 'cache' / 'index.sqlite'}?mode=ro", uri=True)
    try:
        row = db.execute(
            "select key from calls where model = 'docling-project/docling-layout-heron' and meta like ? limit 1",
            (f'%"doc": "{digest}"%"page": 0%',),
        ).fetchone()
    finally:
        db.close()
    if row is None:
        return None
    key = row[0]
    blob = (DATA / "cache" / "calls" / key[:2] / f"{key}.json.zst").read_bytes()
    out = json.loads(zstandard.ZstdDecompressor().decompress(blob))["output"]
    scale = page_w / float(out["width"])
    by: dict[str, list[Rect]] = {}
    for d in out.get("detections") or []:
        x0, y0, x1, y1 = (float(v) * scale for v in d["box"])
        by.setdefault(str(d["label"]), []).append((x0, y0, x1, y1))
    return by


# --------------------------------------------------------------------------- matching


def _compatible(gt: Rect, cand: Rect) -> float:
    """Match strength of a reference field and a candidate (0 when they are not the same field)."""
    v = iou(gt, cand)
    if v >= 0.2:
        return v
    ag, ac = _area(gt), _area(cand)
    if ag <= 0 or ac <= 0:
        return 0.0
    if _inside(_centre(gt), cand, 1.0) and ac <= 8 * ag:
        return max(v, 0.1)
    if _inside(_centre(cand), gt, 1.0) and ag <= 8 * ac:
        return max(v, 0.1)
    return 0.0


def match(gts: list[Rect], cands: list[Cand]) -> tuple[dict[int, int], set[int]]:
    """One-to-one greedy matching, strongest pairs first. Returns (gt index -> candidate index, matched cands)."""
    pairs = sorted(
        ((s, gi, ci) for gi, g in enumerate(gts) for ci, c in enumerate(cands) if (s := _compatible(g, c.box)) > 0),
        reverse=True,
    )
    got: dict[int, int] = {}
    used: set[int] = set()
    for _s, gi, ci in pairs:
        if gi not in got and ci not in used:
            got[gi] = ci
            used.add(ci)
    return got, used


def audit_page(example_id: str) -> dict:
    from docparse.pdf.graphics import page_shapes

    gt = gt_json(example_id)
    fields = gt["metadata"]["form_synth"]["fields"]
    rules = {r["id"]: r for r in gt["test_rules"]}
    path = pdf_path(example_id)
    with open_page(path) as page:
        pw, ph = page_size(page)
        words = words_pt(page)
        shapes = page_shapes(page)
        geo = geometry_candidates(page, shapes, words)
        geo_strict = geometry_candidates(page, shapes, words, strict=True)
        import pypdfium2.raw as raw

        n_images = sum(1 for _ in page.get_objects(filter=[raw.FPDF_PAGEOBJ_IMAGE], max_depth=4))
    lead = [Cand("leader", b) for b in leaders(words)]
    heron = heron_cached(path, pw)
    heron_boxes = [Cand("heron", b) for k in HERON_FIELD for b in (heron or {}).get(k, [])]
    regions = [b for k in HERON_REGION for b in (heron or {}).get(k, [])]

    ids = [i for i in rules if i in fields]
    gts: list[Rect] = []
    for i in ids:
        x, y, w, h = fields[i]["field_bbox"]
        gts.append((x * pw, y * ph, (x + w) * pw, (y + h) * ph))
    types = [str(rules[i].get("value_type") or fields[i].get("field_type")) for i in ids]

    tiers = {
        "geometry (strict filters)": geo_strict,
        "geometry": geo,
        "geometry+leaders": _dedupe(geo + lead),
        "geometry+leaders+heron": _dedupe(geo + lead + heron_boxes),
    }
    out: dict = {
        "id": example_id,
        "fields": len(gts),
        "rules_without_box": len(rules) - len(ids),
        "types": dict(Counter(types)),
        "heron_cached": heron is not None,
        "heron_classes": {k: len(v) for k, v in (heron or {}).items()},
        "n_paths": len(shapes),
        "n_images": n_images,
        "text_words": len(words),
        "tiers": {},
    }
    for name, cands in tiers.items():
        got, used = match(gts, cands)
        by_type = Counter(types[g] for g in got)
        out["tiers"][name] = {
            "candidates": len(cands),
            "matched": len(got),
            "spurious": len(cands) - len(used),
            "matched_by_type": dict(by_type),
            "kinds": dict(Counter(c.kind for c in cands)),
            "matched_kinds": dict(Counter(cands[c].kind for c in got.values())),
        }
    # why the full tier missed what it missed
    cands = tiers["geometry+leaders+heron"]
    got, used = match(gts, cands)
    hs_all = _merge_collinear(_segments(shapes)[1])
    miss = Counter()
    for gi, g in enumerate(gts):
        if gi in got:
            continue
        c = _centre(g)
        if any(_inside(c, cands[ci].box, 1.0) for ci in used):
            why = "shares a box with another field (box not split per field)"
        elif any(_inside(c, cd.box, 1.0) for cd in cands):
            why = "inside a much larger box (over 8x the field)"
        elif any(g[0] - 4 <= (a + b) / 2 <= g[2] + 4 and g[1] - 4 <= y <= g[3] + 6 for y, a, b in hs_all):
            why = "a ruled line is there but was filtered (too short, too long, or a box edge)"
        elif any(_inside((w.cx, w.cy), g, 1.0) for w in words):
            why = "only text at the field (typed value or label, nothing drawn)"
        elif any(_inside(c, r) for r in regions):
            why = "bare blank space inside a Heron form / key-value region"
        elif n_images and len(shapes) < 10:
            why = "raster page (no vector drawing)"
        else:
            why = "bare blank space (nothing drawn, no text)"
        miss[(types[gi], why)] += 1
    out["missed"] = [[t, why, n] for (t, why), n in miss.items()]
    out["fields_in_heron_region"] = sum(1 for g in gts if any(_inside(_centre(g), r) for r in regions))
    return out
