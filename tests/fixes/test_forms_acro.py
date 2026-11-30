from docparse.core.config import Config
from docparse.fixes.forms import apply_edits
from docparse.fixes.forms_acro import acro_checkbox_edits, repair_acroform
from docparse.pdf.render import render_pages
from tests.pdfgen import make_pdf


def test_acro_checkbox_edits_inserts_boxes_beside_aligned_words():
    data = make_pdf([{"texts": [(100, 700, 11, "Attendance"), (260, 700, 11, "Demographics")]}])
    rendered = render_pages(data)[0]
    # Top-down coords of words are around y=80..95 (page height 792 -> 792-711 = 81)
    y0 = rendered.text_words[0].box[1] * rendered.scale
    y1 = rendered.text_words[0].box[3] * rendered.scale
    x0_a = rendered.text_words[0].box[0] * rendered.scale
    x0_b = rendered.text_words[1].box[0] * rendered.scale
    cboxes = [(x0_a - 16, y0, x0_a - 6, y1, False), (x0_b - 16, y0, x0_b - 6, y1, True)]
    md = "<table><tr><td>Attendance</td><td>Demographics</td></tr></table>"
    out = apply_edits(md, acro_checkbox_edits(md, rendered, cboxes))
    assert "<td>[ ] Attendance</td><td>[x] Demographics</td>" in out


def test_repair_acroform_leaves_non_acroform_pdf_unchanged():
    data = make_pdf([{"texts": [(72, 700, 11, "1 Wages")]}])
    rendered = render_pages(data)[0]
    md = "<table><tr><td>1</td><td>Wages</td><td></td></tr><tr><td>2</td><td>Tax</td><td></td></tr></table>"
    assert repair_acroform(md, rendered, data, 0) == md


def test_acroform_option_is_validated():
    assert Config.load("configs/standin.yaml", ["form_options.acroform=true"]).form_options == {"acroform": True}


def test_acroform_widgets_on_image_or_unreadable_bytes_finds_none():
    from docparse.fixes.forms_acro import acroform_widgets

    assert acroform_widgets(b"\x89PNG\r\n\x1a\n" + b"\0" * 64, 0) == (0, [])
    assert acroform_widgets(b"%PDF-1.4 not really a pdf", 0) == (0, [])
