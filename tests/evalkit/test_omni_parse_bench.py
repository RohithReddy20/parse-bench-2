"""The Omni Parse Bench harness: block serialization, labels, the sampler, the per-page config, and (when the OPB
scorer venv and a downloaded gold page exist) a synthetic Document graded by OPB's own `opb score`."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from docparse.core.config import Config
from docparse.core.ir import Box, Candidate, Document, LayoutItem, Page, Region
from evalkit.external import omni_parse_bench as opb
from evalkit.external.opb_side import _scores

OPB_PS = {"Text", "Title", "Section-header", "Page-header", "Page-footer", "List-item", "Caption", "Footnote",
          "Formula", "Code", "Table", "Picture", "Chart"}  # fmt: skip
OCRIA_TYPES = {"Text", "Section-header", "List-item", "Picture", "Page-header", "Page-footer", "Caption", "Footnote",
               "Table", "Formula", "Title", "Code", "Document Index", "Form", "Key-Value Region"}  # fmt: skip
OPB_LABELS = {"text", "heading", "page_furniture", "list", "caption", "footnote", "equation", "code", "table", "form",
              "figure"}  # fmt: skip


def _page(items, w=612.0, h=792.0, md="Hello world\n"):
    region = Region(id="r0", kind="paragraph", order=0, selected="c0",
                    candidates=[Candidate(id="c0", reader="ocria.base", raw=md)])  # fmt: skip
    return Page(index=0, width=w, height=h, regions=[region], layout=items)


def _item(t, x0, y0, x1, y1, md="x"):
    return LayoutItem(type=t, label="text", md=md, bbox=Box(x0=x0, y0=y0, x1=x1, y1=y1))


def test_headline_averages_unrounded_family_rates():
    # Averaging the displayed rates would give 91.10 for these published verdicts.
    scores = _scores({"text": [7313, 8499], "tables": [4925, 5386], "layout": [2302, 2403]})
    assert scores["headline"] == 91.09
    assert scores["text"] == 86.05
    assert _scores({"tables": [1, 3], "layout": [0, 0], "format": [0, 1]})["headline"] == 33.33


def test_labels_cover_every_item_type_and_map_to_opb_labels():
    assert OCRIA_TYPES | OPB_PS <= set(opb.LABELS)
    assert set(opb.LABELS.values()) <= OPB_LABELS
    assert opb.LABELS["Chart"] == "figure"


def test_unknown_item_type_stops_the_run():
    with pytest.raises(ValueError, match="no OPB label"):
        opb.page_blocks(_page([_item("Sticker", 0, 0, 10, 10)]))


def test_blocks_are_fractions_clamped_and_zero_area_dropped():
    blocks = opb.page_blocks(_page([_item("Text", 61.2, 79.2, 306, 396, "a"), _item("Table", -5, 700, 700, 900),
                                    _item("Picture", 50, 50, 50, 90)]))  # fmt: skip
    assert [b["label"] for b in blocks] == ["text", "table"]
    assert blocks[0]["bbox"] == pytest.approx([0.1, 0.1, 0.5, 0.5])
    assert blocks[1]["bbox"] == pytest.approx([0.0, 700 / 792, 1.0, 1.0])
    assert blocks[0]["md"] == "a"


def test_image_page_boxes_use_points_of_the_image():
    w, h = 1700 * 72 / 200, 2200 * 72 / 200  # a 1700 x 2200 px PNG read at 200 dpi
    blocks = opb.page_blocks(_page([_item("Title", w / 4, h / 4, w / 2, h / 2)], w=w, h=h))
    assert blocks[0]["label"] == "heading" and blocks[0]["bbox"] == pytest.approx([0.25, 0.25, 0.5, 0.5])


def test_document_outputs_markdown_and_blocks_only_when_asked():
    doc = Document(sha256="0", n_pages=1, pages=[_page([_item("Text", 0, 0, 10, 10)])])
    assert opb.document_outputs(doc, False) == {"markdown": "Hello world\n", "blocks": None}
    assert len(opb.document_outputs(doc, True)["blocks"]) == 1
    two = Document(sha256="0", n_pages=2, pages=[_page(None), _page(None)])
    with pytest.raises(ValueError):
        opb.document_outputs(two, False)


def test_select_is_opbs_evenly_spaced_sample():
    rows = [{"page_id": str(i)} for i in range(10)]
    assert [r["page_id"] for r in opb.select(rows, 4)] == ["0", "2", "5", "7"]
    assert opb.select(rows, 0) == rows and opb.select(rows, 50) == rows


def test_page_config_drops_layout_only_where_blocks_are_not_read():
    cfg = Config.load(Path("configs/open90_v6.yaml"), [])
    assert cfg.layout != "none"
    assert opb.page_config(cfg, True) is cfg
    assert opb.page_config(cfg, False, blocks_everywhere=True) is cfg
    assert opb.page_config(cfg, False).layout == "none"
    assert opb.page_config(cfg, False).model_copy(update={"layout": cfg.layout}) == cfg


GOLD_ID = "olmo_arxiv_math-2502.15977_pg21-p1"


@pytest.mark.skipif(
    not opb.scorer_python("1.10.0").exists() or not (opb.dataset_dir() / "gold" / f"{GOLD_ID}.json").exists(),
    reason="needs the OPB 1.10.0 scorer venv and the downloaded gold page",
)
def test_synthetic_document_is_read_and_graded_by_opb(tmp_path):
    """A Document's blocks go through `opb_side predictions` (OPB's `views.blocks` check) and `opb score`: a block
    placed over a gold line with the gold label passes that line's `layout_kind` test, so the box convention
    (fractions, origin top left) and the label table are the ones OPB reads."""
    w, h = 612.0, 792.0
    line = "Notice that if all but one of these decorations is nonzero, then the decorated fan"
    place = [0.14952, 0.47142, 0.87912, 0.48562]
    item = _item("Text", (place[0] - 0.01) * w, (place[1] - 0.003) * h, (place[2] + 0.01) * w, (place[3] + 0.003) * h,
                 line)  # fmt: skip
    doc = Document(sha256="0", n_pages=1, pages=[_page([item], w, h, md=line + "\n")])
    (tmp_path / "outputs.json").write_text(json.dumps({GOLD_ID: opb.document_outputs(doc, True)}))
    out = json.loads(opb.opb_side(["predictions", str(tmp_path / "outputs.json"), str(tmp_path)], "1.10.0"))
    assert out == {"written": 1, "malformed_blocks": 0}
    page = json.loads((tmp_path / "predictions" / f"{GOLD_ID}.json").read_text())["pages"][0]
    assert page["blocks"][0]["label"] == "text" and page["blocks"][0]["text"] == line
    (tmp_path / "page.json").write_text(json.dumps(page))
    venv_bin = opb.scorer_python("1.10.0").parent
    done = subprocess.run([str(venv_bin / "opb"), "score", "--pred", str(tmp_path / "page.json"), "--gold",
                           str(opb.dataset_dir() / "gold" / f"{GOLD_ID}.json")], capture_output=True, text=True,
                          env=opb._single_thread_env(), check=True)  # fmt: skip
    found = json.loads(done.stdout)
    rows = found if isinstance(found, list) else found.get("tests") or found.get("verdicts") or []
    verdict = next(r for r in rows if r.get("id") == f"{GOLD_ID}_line3_kind")
    assert verdict["result"] == "pass", verdict
