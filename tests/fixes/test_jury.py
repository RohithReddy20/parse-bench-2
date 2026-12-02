import json

import pytest
from PIL import Image

from docparse.fixes import jury
from docparse.fixes.select import jury_choice, page_similarity, reading_similarity, table_similarity
from docparse.models.adapters import dots_mocr, lighton
from docparse.models.calls import ModelResult, Pending
from docparse.pdf.render import RenderedPage

TABLE = (
    "<table><tr><th>Item</th><th>2023</th><th>2024</th></tr>"
    "<tr><td>Revenue</td><td>10</td><td>12</td></tr><tr><td>Cost</td><td>4</td><td>5</td></tr></table>"
)
PRIMARY = "Samuel Pinsky bought the line in 1954 and ended passenger service"
ALT = "Samuel Pinsly bought the line in 1954 and ended passenger service a year later"
JUROR = "Samuel Pinsly bought the line in 1954 and ended passenger service a year later."


def _scan(size=(200, 300)) -> RenderedPage:
    return RenderedPage(image=Image.new("RGB", size, "white"), dpi=72, width_pt=size[0], height_pt=size[1])


def _answer(call, text: str, finish: str = "stop") -> ModelResult:
    return ModelResult(key=call.key(), output={"answer": text, "finish_reason": finish})


class FakeClient:
    """Answers the calls it was given; any other call is pending."""

    def __init__(self, results=()):
        self.results = {r.key: r for r in results}
        self.asked = []

    def get(self, call, blobs, meta=None):
        self.asked.append(call)
        return self.results.get(call.key()) or Pending(key=call.key())


class FakeCache:
    def __init__(self, results=()):
        self.results = {r.key: r for r in results}

    def get(self, key):
        return self.results.get(key)


# --------------------------------------------------------------------------- similarity and the vote


def test_identical_readings_are_fully_alike():
    text = "Total due 1,250 on 3 March"
    assert reading_similarity(text, text) == 1.0
    assert reading_similarity(text, "nothing in common here") < 0.2


def test_a_changed_number_costs_more_than_a_changed_word():
    base = "The invoice total is 1250 euros payable in 30 days"
    changed_number = reading_similarity(base, base.replace("1250", "1280"))
    assert changed_number < reading_similarity(base, base.replace("payable", "due"))


def test_values_under_the_wrong_heading_lower_table_similarity():
    swapped = TABLE.replace("<td>10</td><td>12</td>", "<td>12</td><td>10</td>")
    assert table_similarity(TABLE, TABLE) == 1.0
    assert 0.5 < table_similarity(TABLE, swapped) < 1.0
    assert table_similarity("no table", "none here") is None


def test_pipe_and_html_tables_compare_equal():
    pipe = "| Item | 2023 | 2024 |\n|---|---|---|\n| Revenue | 10 | 12 |\n| Cost | 4 | 5 |\n"
    assert table_similarity(TABLE, pipe) == 1.0
    assert page_similarity(TABLE, pipe) == 1.0


def test_jury_picks_the_reading_the_others_resemble():
    jurors = [JUROR, "Samuel Pinsly bought the line in 1954"]
    assert jury_choice(PRIMARY, ALT, jurors) is True
    assert jury_choice(ALT, PRIMARY, jurors) is False


def test_jury_abstains_without_jurors_or_within_the_margin():
    assert jury_choice("a b c", "a b d", []) is None
    assert jury_choice("a b c", "a b d", ["", "  "]) is None
    assert jury_choice("a b c", "a b d", ["a b"], margin=0.5) is None


def test_jury_abstains_when_the_jurors_disagree():
    with_primary = "Samuel Pinsky bought the line in 1954 and ended passenger service"
    assert jury_choice(PRIMARY, ALT, [JUROR, JUROR]) is True
    assert jury_choice(PRIMARY, ALT, [JUROR, with_primary]) is None
    assert jury_choice(PRIMARY, ALT, [with_primary, with_primary]) is False


# --------------------------------------------------------------------------- the juror adapters


def test_lighton_call_is_the_grounding_request_on_a_page_of_at_most_5m_pixels():
    big = Image.new("RGB", (2550, 3300), "white")
    assert big.width * big.height > lighton.MAX_PIXELS
    fitted = lighton.fit_page(big)
    assert fitted.width * fitted.height <= lighton.MAX_PIXELS
    assert abs(fitted.width / fitted.height - big.width / big.height) < 0.002
    small = Image.new("RGB", (800, 1000), "white")
    assert lighton.fit_page(small) is small

    call, blobs = lighton.build_page_call(big)
    assert call.model.repo == "lightonai/LightOnOCR-3-4B" and len(call.model.revision) == 40
    assert call.params == {"temperature": 0.1, "max_tokens": 12288, "enable_thinking": False}
    assert len(call.inputs) == 2 and blobs[call.inputs[1]] == b"grounding"  # image first, then the prompt
    assert blobs[call.inputs[0]][:4] == b"\x89PNG"
    assert call.key() == lighton.build_page_call(big)[0].key()
    assert call.key() != lighton.build_page_call(small)[0].key()


def test_lighton_answer_becomes_markdown_without_its_boxes():
    answer = (
        "![title](80,40,920,90) Annual Report\n\n"
        "![section](80,120,500,150) 1. Overview\n\n"
        "![text](80,160,920,300) Revenue rose 12% to 1,250.\n\n"
        "![table+](80,320,920,600) <table><tr><td>a</td><td>1</td></tr></table>\n\n"
        "![image](80,620,400,800)\n\n"
        "![formula](80,820,400,860) $$E = mc^2$$"
    )
    call, _ = lighton.build_page_call(_scan().image)
    md, usable = lighton.read_page(_answer(call, answer))
    assert usable
    assert md.split("\n\n") == [
        "# Annual Report",
        "## 1. Overview",
        "Revenue rose 12% to 1,250.",
        "<table><tr><td>a</td><td>1</td></tr></table>",
        "$$\nE = mc^2\n$$",
    ]
    assert lighton.read_page(_answer(call, "plain transcription")) == ("plain transcription", True)
    assert lighton.read_page(_answer(call, answer, finish="length"))[1] is False
    assert lighton.read_page(_answer(call, "")) == ("", False)


def test_dots_call_is_the_layout_request_with_the_prompt_before_the_page():
    page = _scan().image
    call, blobs = dots_mocr.build_page_call(page)
    assert call.model.repo == "dots-studio/dots.mocr" and len(call.model.revision) == 40
    assert call.params == {"temperature": 0.1, "top_p": 0.9, "max_tokens": 16384, "text_first": True}
    prompt = blobs[call.inputs[1]].decode()
    assert prompt.startswith("Please output the layout information from the PDF image")
    assert "'Section-header', 'Table', 'Text', 'Title']" in prompt and prompt.endswith("single JSON object.\n")
    # the page goes as rendered: the same image blob as the page readers' calls
    assert call.inputs[0] == lighton.build_page_call(page)[0].inputs[0]
    assert call.key() != lighton.build_page_call(page)[0].key()


def test_dots_answer_becomes_markdown_without_its_boxes():
    items = [
        {"bbox": [10, 10, 500, 40], "category": "Title", "text": "Annual Report"},
        {"bbox": [10, 50, 500, 90], "category": "Text", "text": "Revenue rose 12% to 1,250."},
        {"bbox": [10, 100, 500, 300], "category": "Table", "text": "<table><tr><td>a</td></tr></table>"},
        {"bbox": [10, 310, 500, 400], "category": "Picture"},
        {"bbox": [10, 410, 500, 440], "category": "Formula", "text": "E = mc^2"},
    ]
    expected = "## Annual Report\n\nRevenue rose 12% to 1,250.\n\n<table><tr><td>a</td></tr></table>\n\n$$E = mc^2$$"
    call, _ = dots_mocr.build_page_call(_scan().image)
    assert dots_mocr.read_page(_answer(call, json.dumps(items))) == (expected, True)
    assert dots_mocr.read_page(_answer(call, f"```json\n{json.dumps(items)}\n```")) == (expected, True)
    assert dots_mocr.read_page(_answer(call, json.dumps(items)[:-30], finish="length")) == ("", False)
    assert dots_mocr.read_page(_answer(call, "Sorry, I cannot read this page.")) == ("", False)


# --------------------------------------------------------------------------- consulting the jury


def test_the_jury_decides_a_scan_once_every_juror_has_answered():
    page = _scan()
    options = {"jury": ["lighton3_4b", "dots_mocr"]}
    l_call, _ = lighton.build_page_call(page.image)
    d_call, _ = dots_mocr.build_page_call(page.image)

    client = FakeClient()
    verdict, waiting = jury.consult(PRIMARY, ALT, page, "hash", options, client)
    assert verdict is None and sorted(waiting) == sorted([l_call.key(), d_call.key()])

    dots_answer = json.dumps([{"bbox": [0, 0, 1, 1], "category": "Text", "text": JUROR}])
    client = FakeClient([_answer(l_call, f"![text](0,0,9,9) {JUROR}"), _answer(d_call, dots_answer)])
    assert jury.consult(PRIMARY, ALT, page, "hash", options, client) == (True, [])
    assert jury.consult(ALT, PRIMARY, page, "hash", options, client) == (False, [])


def test_an_unusable_juror_is_absent_and_too_few_jurors_abstain():
    page = _scan()
    l_call, _ = lighton.build_page_call(page.image)
    d_call, _ = dots_mocr.build_page_call(page.image)
    client = FakeClient([_answer(l_call, f"![text](0,0,9,9) {JUROR}"), _answer(d_call, "not json", "length")])
    options = {"jury": ["lighton3_4b", "dots_mocr"]}
    assert jury.consult(PRIMARY, ALT, page, "hash", options, client) == (True, [])
    assert jury.consult(PRIMARY, ALT, page, "hash", {**options, "jury_min": 2}, client) == (None, [])


def test_no_juror_is_asked_when_the_vote_cannot_matter():
    page = _scan()
    options = {"jury": ["lighton3_4b"]}
    client = FakeClient()
    assert jury.consult(PRIMARY, PRIMARY.upper() + ".", page, "hash", options, client) == (None, [])  # same words
    assert jury.consult(PRIMARY, "", page, "hash", options, client) == (None, [])
    assert jury.consult(PRIMARY, ALT, page, "hash", {}, client) == (None, [])  # no jury configured
    assert jury.consult(PRIMARY + TABLE, ALT, page, "hash", options, client) == (None, [])  # a table page
    assert client.asked == []
    _, waiting = jury.consult(PRIMARY + TABLE, ALT, page, "hash", {**options, "jury_tables": True}, client)
    assert len(waiting) == 1


def test_a_page_with_a_healthy_text_layer_is_left_to_the_layer(monkeypatch):
    from docparse.fixes import verify

    page = _scan()
    page.hidden = 0.0
    monkeypatch.setattr(verify, "has_healthy_text_layer", lambda rendered, **kw: True)
    client = FakeClient()
    assert jury.consult(PRIMARY, ALT, page, "hash", {"jury": ["lighton3_4b"]}, client) == (None, [])
    assert client.asked == []


def test_unknown_jurors_are_refused_unless_they_are_stand_ins():
    with pytest.raises(ValueError, match="unknown juror"):
        jury.consult(PRIMARY, ALT, _scan(), "hash", {"jury": ["nobody"]}, FakeClient())


def test_stand_in_jurors_come_from_the_cache_and_never_become_calls():
    def published(name):
        call = jury.published_call(name, "hash")
        return ModelResult(key=call.key(), output={"markdown": JUROR})

    options = {"jury": ["lighton3_4b", "some_published_pipeline"], "jury_standin": True}
    client = FakeClient()
    client.cache = FakeCache([published("lightonocr3_4b_vllm")])
    assert jury.consult(PRIMARY, ALT, _scan(), "hash", options, client) == (True, [])
    client.cache = FakeCache()  # no published reading for this page: an absent juror, not a pending call
    assert jury.consult(PRIMARY, ALT, _scan(), "hash", options, client) == (None, [])
    assert client.asked == []


def test_stand_in_calls_are_keyed_by_juror_and_page():
    a, b = jury.published_call("one", "hash1"), jury.published_call("two", "hash1")
    assert a.key() != b.key()
    assert a.key() == jury.published_call("one", "hash1").key()
    assert a.key() != jury.published_call("one", "hash2").key()


def test_a_config_names_only_known_jurors():
    from pathlib import Path

    from docparse.core.config import Config

    path = Path(__file__).resolve().parents[2] / "configs" / "open90_v6.yaml"
    assert Config.load(path, ["select_options.jury=[lighton3_4b,dots_mocr]"]).select_options["jury"]
    with pytest.raises(ValueError, match="select_options.jury"):
        Config.load(path, ["select_options.jury=[nobody]"])
    Config.load(path, ["select_options.jury=[some_published_pipeline]", "select_options.jury_standin=true"])
