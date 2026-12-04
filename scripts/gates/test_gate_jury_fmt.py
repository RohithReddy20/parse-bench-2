"""Tests for the scan jury's formatting carry-over (`gate_jury_fmt.carry`)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gate_jury_fmt as jf  # noqa: E402


def test_marks_move_to_the_chosen_words_and_the_words_stay():
    base = "## <u>Geographic names.</u>\n\nThe **following** changes in *names are* recommended.\n\n~~Sharp~~ Point."
    chosen = "Geographic names.\n\nThe following changes in names are\nrecommended.\nSharp Point."
    new, info = jf.carry(base, chosen)
    assert new == (
        "## <u>Geographic names.</u>\n\nThe **following** changes in *names are*\nrecommended.\n~~Sharp~~ Point."
    )
    assert info["paired"] == info["words"] == 11 and info["level_changed"] == 1


def test_the_chosen_reading_loses_marks_the_base_does_not_have():
    new, _ = jf.carry("Total revenue for the year\n\nNotes", "**Total revenue** for the year\n\n## Notes")
    assert new == "Total revenue for the year\n\nNotes"


def test_a_word_read_differently_is_still_paired_and_a_new_word_keeps_its_own_style():
    new, info = jf.carry("**Total revenue** rose", "Total revnue rose *sharply*")
    assert new == "**Total revnue** rose *sharply*"
    assert info["paired"] == 3 and info["words"] == 4


def test_tables_code_and_links_are_left_as_they_are():
    chosen = "| a | **b** |\n|---|---|\n\n```\n**x**\n```\n\nsee [the **page**](http://x/y_z)\n\n<table><tr><td>**c**</td></tr></table>"
    assert jf.carry("a b x see the page c", chosen)[0] == chosen


def test_text_that_only_looks_like_a_mark_is_text():
    for text in ("snake_case_word and 2 * 3 stay", "a lone * star", "price \\*net\\* of tax", "`**code**` and $a*b*c$"):
        assert jf.carry(text, text)[0] == text
        assert all(w.bits == 0 for line in jf.parse(text) for w in line.words)


def test_a_line_takes_a_heading_only_when_most_of_its_words_are_in_one():
    base = "# Results\n\nThe results were good in every region of the country."
    assert jf.carry(base, "Results The results were good in every region of the country.")[0].startswith("Results The")
    assert jf.carry(base, "- Results\n\nThe results were good.")[0].startswith("# Results\n")


def test_same_page_is_unchanged_but_for_the_spelling_of_the_marks():
    md = "# Title\n\n1. **Bold** and *italic* and <u>under</u>  \n   next line\n\n> quoted ~~gone~~ text"
    assert jf.carry(md, md)[0] == md
    assert jf.carry("<b>Bold</b> __too__ _it_", "<b>Bold</b> __too__ _it_")[0] == "**Bold too** *it*"
