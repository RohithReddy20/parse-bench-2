"""Visual arbiters (fixes/arbiter.py, models/adapters/qwen_arbiter.py): trigger precision, order invariance, cache keys,
and safety against malformed or missing answers. No model is run: a fake client answers from the prompt."""

import re

import pytest
from PIL import Image

from docparse.fixes import arbiter as A
from docparse.fixes.chart_vote import fuse_reads
from docparse.models.adapters import qwen_arbiter as Q
from docparse.models.calls import ModelResult, Pending

# ------------------------------------------------------------------------------------------------ fixtures


def _table(rows, header=("Item", "2023", "2024"), style=False):
    th = "".join(f"<th><strong>{h}</strong></th>" if style else f"<th>{h}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    if style:
        return f'<table border="1">\n<thead>\n<tr>{th}</tr>\n</thead>\n<tbody>\n{body}\n</tbody>\n</table>'
    return f"<table><tr>{th}</tr>{body}</table>"


ROWS = [("Revenue", "1,200", "1,350"), ("Costs", "800", "870"), ("Profit", "400", "480"), ("Tax", "90", "101")]


def _page(color=(255, 255, 255)):
    return Image.new("RGB", (600, 800), color)


class FakeClient:
    """Answers each arbiter call with `decide(candidates in shown order, user text, params)`; records the calls."""

    def __init__(self, decide, finish="stop"):
        self.decide, self.finish, self.calls = decide, finish, []

    def get(self, call, blobs, meta=None):
        user = blobs[call.inputs[-1]].decode("utf-8")
        shown = re.findall(r"<reading_([ABC])>\n(.*?)\n</reading_\1>", user, re.DOTALL)
        self.calls.append((call, [s for _, s in shown]))
        answer = self.decide([s for _, s in shown], user, call.params)
        finish = self.finish if call.params.get("enable_thinking") else "stop"
        if isinstance(answer, tuple):
            answer, finish = answer
        return ModelResult(key=call.key(), output={"answer": answer, "finish_reason": finish})


def picks_reading_with(marker):
    """A position-free model: always names the reading that contains `marker`."""

    def decide(shown, user, params):
        for k, s in enumerate(shown):
            if marker in s:
                return f"The values match the image.\nANSWER: {Q.LETTERS[k]}"
        return "ANSWER: SAME"

    return decide


# ------------------------------------------------------------------------------------------------ triggers


def test_markup_only_differences_do_not_fire():
    a = "Intro\n\n" + _table(ROWS)
    b = "Intro\n\n" + _table(ROWS, style=True)
    d = A.table_disagreement(a, b)
    assert not d.fired and d.reasons == () and d.cell_diffs == 0


def test_dash_space_and_case_variants_are_the_same_cell():
    rows = [*ROWS[:3], ("Tax", "−90", "101")]
    other = [*ROWS[:3], ("TAX", "-90", "1 01")]
    assert not A.table_disagreement(_table(rows), _table(other)).fired


def test_few_differing_cells_do_not_fire_but_many_do():
    one = [ROWS[0], ("Costs", "800", "807"), *ROWS[2:]]
    d = A.table_disagreement(_table(ROWS), _table(one))
    assert not d.fired and d.cell_diffs == 1 and d.reasons == ("cells",)
    four = [("Revenue", "1,200", "1,305"), ("Costs", "800", "807"), ("Profit", "400", "408"), ("Tax", "90", "19")]
    d = A.table_disagreement(_table(ROWS), _table(four))
    assert d.fired and d.cell_diffs == 4 and d.numeric_diffs == 4 and d.share == pytest.approx(4 / 15)
    assert not A.table_disagreement(_table(ROWS), _table(four), min_share=0.3).fired
    assert not A.table_disagreement(_table(ROWS), _table(four), min_cells=5).fired
    three = four[:3] + [ROWS[3]]
    assert not A.table_disagreement(_table(ROWS), _table(three)).fired  # 3 of 15 positions
    assert A.table_disagreement(_table(ROWS), _table(three), min_share=0.2).fired


def test_structure_disagreements_fire():
    d = A.table_disagreement(_table(ROWS), _table([ROWS[0], ROWS[3]]))
    assert d.fired and d.reasons == ("rows", "cells") and d.cell_diffs == 6  # two lost rows, not shifted ones
    wide = [(*r, "x") for r in ROWS]
    d = A.table_disagreement(_table(ROWS), _table(wide, header=("Item", "2023", "2024", "2025")))
    assert d.fired and "cols" in d.reasons
    d = A.table_disagreement(_table(ROWS), _table(ROWS) + "\n\n" + _table(ROWS[:2]))
    assert d.fired and d.reasons == ("tables", "cells") and d.cell_diffs == 9


def test_a_lost_row_in_a_long_table_is_a_small_share():
    rows = [(f"Line {i}", str(100 + i), str(200 + i)) for i in range(30)]
    d = A.table_disagreement(_table(rows), _table(rows[:12] + rows[13:]))
    assert d.reasons == ("rows", "cells") and d.cell_diffs == 3 and not d.fired


def test_merged_header_markup_alone_does_not_fire():
    merged = '<table><tr><th>Item</th><th colspan="2">Sales</th></tr><tr><td>A</td><td>1</td><td>2</td></tr></table>'
    repeated = (
        "<table><tr><th>Item</th><th>Sales</th><th>Sales</th></tr><tr><td>A</td><td>1</td><td>2</td></tr></table>"
    )
    d = A.table_disagreement(merged, repeated)
    assert d.reasons == ("spans",) and d.cell_diffs == 0 and not d.fired
    spanned = _table(ROWS).replace("<th>Item</th>", '<th rowspan="2">Item</th>', 1)
    d = A.table_disagreement(_table(ROWS), spanned)
    assert "spans" in d.reasons and d.fired  # here the merge pushes every value one column over


def test_no_tables_never_fire():
    assert not A.table_disagreement("Just text.", "Other text.").fired
    assert not A.table_disagreement("", "").fired
    one_row = "<table><tr><td>a</td><td>b</td></tr></table>"  # not a data table
    assert not A.table_disagreement(one_row, "a b").fired


def test_differences_name_the_missing_row_in_both_orders():
    first, second = _table(ROWS), _table([ROWS[0], *ROWS[2:]])
    ab = A.table_differences(first, second, "AB")
    ba = A.table_differences(second, first, "AB")
    assert any("A has 5 rows x 3 columns, B has 4 rows x 3 columns" in x for x in ab)
    assert any(x.startswith("row only in A") and "Costs" in x for x in ab)
    assert any(x.startswith("row only in B") and "Costs" in x for x in ba)


def test_differences_are_capped():
    many = [(f"r{i}", str(i), str(i + 1)) for i in range(40)]
    other = [(f"r{i}", str(i + 7), str(i + 1)) for i in range(40)]
    diffs = A.table_differences(_table(many), _table(other))
    assert len(diffs) == A.MAX_DIFFERENCES and diffs[-1].startswith("... and")


def test_compact_keeps_spans_and_drops_styling():
    raw = '<table border="1"><tr><th rowspan="2"><b>Sym</b></th><th colspan="2">mm</th></tr><tr><th>Min</th>'
    raw += "<th>Max</th></tr><tr><td>A</td><td>0.7</td><td>0.8</td></tr></table>"
    text = A.tables_shown(raw)
    assert '<th rowspan="2">Sym</th><th colspan="2">mm</th>' in text
    assert "<b>" not in text and "border" not in text and text.count("<tr>") == 3
    assert A.tables_shown("no tables") == "(this reading has no table)"


def test_table_crop_from_chandra_boxes():
    page = _page()
    raw = '<div data-bbox="100 200 600 500" data-label="Table"><table></table></div>'
    crop = A.table_crop(page, raw)
    assert crop is not None and crop.size == (324, 272)  # 0.08..0.62 x 0.18..0.52 of 600 x 800 (boxes padded by 2%)
    assert A.table_crop(page, '<div data-label="Table" data-bbox="100 200 600 500"></div>').size == crop.size
    assert A.table_crop(page, '<div data-bbox="0 0 1000 900" data-label="Table"></div>') is None  # most of the page
    assert A.table_crop(page, '<div data-bbox="100 200 600 500" data-label="Text"></div>') is None


# ------------------------------------------------------------------------------------------------ order invariance

CH = "Page\n\n" + _table(ROWS)
OC = "Page\n\n" + _table([ROWS[0], ROWS[3]])  # OCRia lost the Costs and Profit rows


def test_tables_switch_only_when_both_orders_agree():
    client = FakeClient(picks_reading_with("Costs"))
    arb = A.arbitrate_tables(_page(), CH, OC, client)
    assert arb.choice == 0 and arb.picks == ["A", "A"] and len(client.calls) == 2
    first, second = (c for _, c in client.calls)
    assert first == second[::-1]  # A/B then B/A
    client = FakeClient(picks_reading_with("Costs"))
    arb = A.arbitrate_tables(_page(), OC, CH, client)
    assert arb.choice == 1  # the same reading, whichever reader it came from


def test_position_bias_is_a_tie():
    for letter in "AB":
        arb = A.arbitrate_tables(_page(), CH, OC, FakeClient(lambda s, u, p, x=letter: f"ANSWER: {x}"))
        assert arb.choice is None and arb.picks in (["A", "B"], ["B", "A"])


def test_same_in_one_order_keeps_the_pipeline_choice():
    def decide(shown, user, params):
        return "ANSWER: SAME" if "Costs" in shown[0] else "ANSWER: B"

    arb = A.arbitrate_tables(_page(), CH, OC, FakeClient(decide))
    assert arb.choice is None and arb.picks == ["SAME", "A"]


def test_near_identical_tables_make_no_call():
    client = FakeClient(picks_reading_with("Costs"))
    arb = A.arbitrate_tables(_page(), _table(ROWS), _table(ROWS, style=True), client)
    assert arb.choice is None and client.calls == []


def test_three_candidates_are_rotated_through_every_position():
    assert A._rotations(3) == [[0, 1, 2], [1, 2, 0], [2, 0, 1]]
    assert A._rotations(2) == [[0, 1], [1, 0]]
    for k in range(3):
        assert sorted(order[k] for order in A._rotations(3)) == [0, 1, 2]


# ------------------------------------------------------------------------------------------------ cache keys


def test_keys_are_content_addressed():
    k = lambda img, c: Q.build_table_call([img], c, ["d"])[0].key()  # noqa: E731
    a, b = A.tables_shown(CH), A.tables_shown(OC)
    assert k(_page(), [a, b]) == k(_page(), [a, b])  # a new image object with the same pixels
    assert k(_page(), [a, b]) != k(_page(), [b, a])  # the order shown is part of the request
    assert k(_page(), [a, b]) != k(_page((250, 250, 250)), [a, b])
    call, blobs = Q.build_table_call([_page()], [a, b], ["d"])
    assert set(blobs) == set(call.inputs) and call.params["n_images"] == 1
    assert call.prompt_id == Q.TABLE_PROMPT_ID and call.params["max_tokens"] == Q.MAX_TOKENS
    plain, _ = Q.build_table_call([_page()], [a, b], ["d"], enable_thinking=False)
    assert plain.key() != call.key() and plain.params["max_tokens"] == Q.PLAIN_MAX_TOKENS


def test_large_images_are_capped_before_hashing():
    big, _ = Q.build_chart_call([Image.new("RGB", (4000, 3000), "white")], ["x", "y"], [])
    small, _ = Q.build_chart_call([Image.new("RGB", (2048, 1536), "white")], ["x", "y"], [])
    assert big.inputs[0] == small.inputs[0]


def test_call_builders_reject_bad_input():
    with pytest.raises(ValueError):
        Q.build_table_call([_page()], ["only one"], [])
    with pytest.raises(ValueError):
        Q.build_chart_call([_page()], ["a", "b", "c", "d"], [])
    with pytest.raises(ValueError):
        Q.build_table_call([], ["a", "b"], [])


# ------------------------------------------------------------------------------------------------ malformed answers


def _res(answer, finish="stop"):
    return ModelResult(key="0" * 64, output={"answer": answer, "finish_reason": finish})


@pytest.mark.parametrize(
    ("answer", "finish", "n", "pick"),
    [
        ("Looks right.\nANSWER: B", "stop", 2, "B"),
        ("ANSWER: A\n...\nANSWER: **B**", "stop", 2, "B"),  # the last answer line counts
        ("answer: same", "stop", 2, "SAME"),
        ('{"better": "A", "confidence": 4}', "stop", 2, "A"),
        ("<think>long</think>\nANSWER: A", "stop", 2, "A"),
        ("ANSWER: C", "stop", 2, None),  # a letter beyond the candidates shown
        ("ANSWER: C", "stop", 3, "C"),
        ("B", "stop", 2, "B"),
        ("I think the first one", "stop", 2, None),
        ("", "stop", 2, None),
        ("A partial thought that never ends", "length", 2, None),
    ],
)
def test_read_answer(answer, finish, n, pick):
    got = Q.read_answer(_res(answer, finish), n)
    assert got.pick == pick and got.complete == (pick is not None)


def test_read_answer_survives_odd_outputs():
    for out in ({}, {"answer": None}, {"answer": 3, "finish_reason": 7}, {"finish_reason": "length"}):
        got = Q.read_answer(ModelResult(key="0" * 64, output=out))
        assert got.pick is None and not got.complete


def test_cut_off_answer_is_asked_again_without_thinking():
    def decide(shown, user, params):
        if params["enable_thinking"]:
            return ("still thinking about row 3", "length")
        return picks_reading_with("Costs")(shown, user, params)

    client = FakeClient(decide)
    arb = A.arbitrate_tables(_page(), CH, OC, client)
    assert arb.choice == 0 and len(client.calls) == 4 and len(arb.used) == 4
    assert [c.params["enable_thinking"] for c, _ in client.calls] == [True, False, True, False]


def test_garbage_everywhere_keeps_the_pipeline_choice():
    client = FakeClient(lambda s, u, p: "¯\\_(ツ)_/¯")
    arb = A.arbitrate_tables(_page(), CH, OC, client)
    assert arb.choice is None and arb.picks == [None, None] and len(client.calls) == 4
    no_retry = FakeClient(lambda s, u, p: "")
    assert A.arbitrate_tables(_page(), CH, OC, no_retry, {"plain_retry": False}).choice is None
    assert len(no_retry.calls) == 2


def test_missing_calls_are_pending_not_decided():
    class Planner:
        def __init__(self):
            self.keys = []

        def get(self, call, blobs, meta=None):
            self.keys.append(call.key())
            return Pending(key=call.key())

    planner = Planner()
    arb = A.arbitrate_tables(_page(), CH, OC, planner)
    assert arb.choice is None and arb.pending == planner.keys and len(set(arb.pending)) == 2


# ------------------------------------------------------------------------------------------------ charts


def _chart(rows, title="Sales by region"):
    body = "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in rows)
    return f"{title}\n<table><tr><th>Region</th><th>Sales</th></tr>{body}</table>"


C3 = [("North", "10"), ("South", "20"), ("East", "30")]
C4 = [*C3, ("West", "40")]


def test_aligned_chart_reads_do_not_fire_and_keep_the_vote():
    reads = [_chart(C3), _chart([("North", "11"), ("South", "20"), ("East", "30")]), _chart(C3)]
    d = A.chart_disagreement(reads)
    assert not d.fired and d.clusters == ((0, 1, 2),)
    client = FakeClient(lambda s, u, p: "ANSWER: B")
    out = A.arbitrate_charts([_page()], reads, client)
    assert out.markdown == fuse_reads(reads) and client.calls == []


def test_chart_structure_disagreement_groups_reads():
    reads = [_chart(C3), _chart(C3), _chart(C4)]
    d = A.chart_disagreement(reads)
    assert d.fired and d.kind == "structure" and d.clusters == ((0, 1), (2,))
    assert not A.chart_disagreement([_chart(C3), None, ""]).fired  # one usable read
    assert A.chart_disagreement([None, _chart(C3), _chart(C4)]).clusters == ((1,), (2,))


def test_chart_value_spread_is_opt_in():
    reads = [_chart(C3), _chart([("North", "15"), ("South", "26"), ("East", "21")]), _chart(C3)]
    assert not A.chart_disagreement(reads).fired
    d = A.chart_disagreement(reads, value_spread=0.25)
    assert d.fired and d.kind == "values"


def test_chart_pick_of_another_structure_needs_every_order():
    reads = [_chart(C3), _chart(C3), _chart(C4)]
    out = A.arbitrate_charts([_page(), _page()], reads, FakeClient(picks_reading_with("West")))
    assert out.choice == 1 and out.chosen_read == 2 and out.markdown == reads[2]
    biased = A.arbitrate_charts([_page()], reads, FakeClient(lambda s, u, p: "ANSWER: A"))
    assert biased.choice is None and biased.markdown == fuse_reads(reads)
    keep = A.arbitrate_charts([_page()], reads, FakeClient(picks_reading_with("<td>30</td></tr>\n</table>")))
    assert keep.choice == 0 and keep.chosen_read is None and keep.markdown == fuse_reads(reads)


def test_three_structures_are_asked_in_three_rotations():
    c2 = [("North", "10"), ("South", "20")]
    reads = [_chart(C3), _chart(C4), _chart(c2)]
    client = FakeClient(picks_reading_with("West"))
    out = A.arbitrate_charts([_page()], reads, client)
    assert len(client.calls) == 3 and out.choice == 1 and out.chosen_read == 1
    assert out.markdown == reads[1]
    positions = [next(k for k, s in enumerate(shown) if "West" in s) for _, shown in client.calls]
    assert sorted(positions) == [0, 1, 2]


def test_identical_chart_candidates_are_shown_once():
    reads = [_chart(C3), _chart(C4), _chart(C4)]
    client = FakeClient(picks_reading_with("West"))
    out = A.arbitrate_charts([_page()], reads, client)
    assert len(client.calls) == 2 and out.chosen_read == 1


def test_chart_differences_list_labels_only_some_reads_have():
    shown = [A.chart_shown(_chart(C3)), A.chart_shown(_chart(C4))]
    diffs = A.chart_differences(shown)
    assert any("tables (rows x columns): A 4x2; B 5x2" in d for d in diffs)
    assert any('row label "West" only in B' in d for d in diffs)


def test_call_images_round_trip_keeps_the_key():
    page, crop = _page(), _page((10, 20, 30)).crop((0, 0, 200, 100))
    call, blobs = Q.build_chart_call([page, crop], ["x", "y"], [])
    again = A.call_images(call, blobs)
    assert [im.size for im in again] == [(600, 800), (200, 100)]
    assert Q.build_chart_call(again, ["x", "y"], [])[0].key() == call.key()
