"""Tests for the Gate 3 scorer's page assembly and tables, and for the combined Gate 2 + 3 runner and launcher.
No scoring harness, no model and no Colab call is made here."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gate3_score_local as sc  # noqa: E402
import gate23_combined as combined  # noqa: E402
import gate23_launcher as launcher  # noqa: E402

T = ["<table><tr><td>one</td></tr></table>", "<table><tr><td>two</td></tr></table>",
     "<table><tr><td>three</td></tr></table>"]  # fmt: skip
PAGE = f"# Title\n\n{T[0]}\n\nsome text\n\n{T[1]}\n\n{T[2]}\n\nfooter\n"
NEW = "<table><tr><td>NEW</td></tr></table>"
NEW2 = "<table><tr><td>NEW2</td></tr></table>"


def page_a(mode: str = "table", n: int = 3) -> dict:
    units = [{"unit": k, "mode": mode} for k in range(n if mode == "table" else 1)]
    return {"id": "complex_table_headers/x", "slice": "A", "baseline": 0.5, "units": units}


def page_b(role: str = "target") -> dict:
    return {"id": "tables/y", "slice": "B", "role": role, "baseline": 0.7, "tables": [{"index": k} for k in range(3)]}


def test_replace_tables_by_index():
    out = sc.replace_tables(PAGE, {1: [NEW, NEW2]})
    assert out == PAGE.replace(T[1], NEW + "\n\n" + NEW2)
    assert sc.replace_tables(PAGE, {}) == PAGE
    assert sc.replace_tables("no table", {0: [NEW]}) == "no table"


def test_replace_all_tables_keeps_the_text():
    out = sc.replace_all_tables(PAGE, [NEW])
    assert out.count("<table") == 1 and NEW in out
    assert out.index("# Title") < out.index(NEW) < out.index("some text") < out.index("footer")
    assert "\n\n\n" not in out
    assert sc.replace_all_tables("only text\n", [NEW]) == "only text\n\n" + NEW + "\n"


def test_ranker_variant_takes_b_only_where_both_orders_chose_it():
    units = {f"A|complex_table_headers/x|{k}": {"b": [f"<table><tr><td>B{k}</td></tr></table>"]} for k in range(3)}
    rank = {
        "A|complex_table_headers/x|0": {"choice": "b"},
        "A|complex_table_headers/x|1": {"choice": "none"},
        "A|complex_table_headers/x|2": {"choice": "a"},
    }
    md, info = sc.page_markdown("ranker", page_a(), PAGE, units, rank, {})
    assert "B0" in md and "two" in md and "three" in md and "one" not in md
    assert info == {"changed": 1, "jobs": 3}
    md, info = sc.page_markdown("always_b", page_a(), PAGE, units, {}, {})
    assert all(f"B{k}" in md for k in range(3)) and info["changed"] == 3 and "some text" in md
    assert sc.page_markdown("ranker", page_a(), PAGE, units, {}, {})[0] == PAGE  # no answers: nothing changes
    assert sc.page_markdown("baseline", page_a(), PAGE, units, rank, {})[0] == PAGE
    assert sc.page_markdown("header", page_a(), PAGE, units, rank, {})[0] == PAGE  # the other slice's variant


def test_page_mode_unit_replaces_every_table():
    units = {"A|complex_table_headers/x|0": {"b": [NEW, NEW2]}}
    md, info = sc.page_markdown(
        "ranker", page_a("page"), PAGE, units, {"A|complex_table_headers/x|0": {"choice": "b"}}, {}
    )
    assert md.count("<table") == 2 and "one" not in md and "three" not in md and "footer" in md
    assert info["changed"] == 1


def test_header_variants_and_the_rollback():
    header = {
        "B|tables/y|0": {"status": "accepted", "new_tables": [NEW]},
        "B|tables/y|1": {"status": "rolled_back", "new_tables": [NEW2]},
        "B|tables/y|2": {"status": "rejected_check"},
    }
    md, info = sc.page_markdown("header", page_b(), PAGE, {}, {}, header)
    assert NEW in md and NEW2 not in md and "two" in md and "three" in md and info == {"changed": 1, "jobs": 3}
    md, info = sc.page_markdown("header_no_rollback", page_b(), PAGE, {}, {}, header)
    assert NEW in md and NEW2 in md and "three" in md and info["changed"] == 2
    assert sc.page_markdown("ranker", page_b(), PAGE, {}, {}, header)[0] == PAGE


def test_groups_verdict_and_choice_quality():
    pages = [page_a(), {**page_a(), "id": "complex_table_headers/z", "baseline": 0.9}, page_b(), page_b("control")]
    pages[3]["id"] = "tables/c"
    scores = {"complex_table_headers/x": 0.8, "complex_table_headers/z": 0.85, "tables/y": 0.7, "tables/c": 0.69}
    rows = sc.group_rows(pages, scores)
    assert rows["slice_a"] == {"pages": 2, "scored": 2, "mean": 82.5, "baseline_mean": 70.0, "delta": 12.5,
                               "pages_up": 1, "pages_down": 1, "max_abs_page_diff": 0.3}  # fmt: skip
    assert rows["b_targets"]["delta"] == 0.0 and rows["b_controls"]["delta"] == -1.0
    assert rows["b_controls"]["pages_down"] == 0  # a 0.01 loss is inside the tolerance
    assert sc.verdict_a({"mean": 81.0}) == "GO" and sc.verdict_a({"mean": 79.9}) == "BETWEEN"
    assert sc.verdict_a({"mean": 77.99}) == "KILL"
    one = [{**page_a("page"), "id": f"complex_table_headers/p{i}"} for i in range(4)]
    rank = {f"A|complex_table_headers/p{i}|0": {"choice": c} for i, c in enumerate(["b", "none", "b", "a"])}
    ours = {f"complex_table_headers/p{i}": v for i, v in enumerate([0.5, 0.5, 0.9, 0.7])}
    other = {f"complex_table_headers/p{i}": v for i, v in enumerate([0.9, 0.9, 0.5, 0.7])}
    assert sc.choice_quality(one, rank, ours, other) == {
        "a_better:took_b": 1, "b_better:kept_a": 1, "b_better:took_b": 1, "equal:kept_a": 1}  # fmt: skip


def test_load_rows_prefers_the_ok_row(tmp_path):
    p = tmp_path / "rank.jsonl"
    p.write_text('{"key": "k", "ok": false, "choice": "none"}\n\n{"key": "k", "ok": true, "choice": "b"}\n')
    assert sc.load_rows(p)["k"]["choice"] == "b"
    assert sc.load_rows(tmp_path / "missing.jsonl") == {}


# --------------------------------------------------------------------------- the combined run


def test_retarget_installs_for_a_virtual_environment():
    installs = [[["uv", "pip", "install", "--system", "-q", "httpx"]], [["uv", "pip", "install", "--system", "vllm"],
                                                                         ["pip", "install", "vllm"]]]  # fmt: skip
    out = combined.retarget(installs, "/venv/bin/python")
    assert out[0][0] == ["uv", "pip", "install", "--python", "/venv/bin/python", "-q", "httpx"]
    assert out[1][1] == ["pip", "install", "vllm"]
    assert installs[0][0][3] == "--system"  # the input is not changed


def test_same_model_guard():
    a = {"repo": "r", "revision": "1"}
    assert combined.same_model(a, dict(a)) and combined.same_model(a, None) and combined.same_model(None, None)
    assert not combined.same_model(a, {"repo": "r", "revision": "2"})


def test_combined_runner_does_nothing_without_a_gpu(capsys):
    assert combined.main([]) == 2
    assert "does nothing" in capsys.readouterr().out


def test_combined_plan_saves_one_boot():
    total, lines = launcher.plan("colab", 23.0, 15.0)
    assert total == 9 + 14 + 6 and "one boot of 9 min is saved" in lines[-1]
    total, lines = launcher.plan("cloudrift", 23.0, None)
    assert total == 16 + 14 and "USD" in lines[0] and len(lines) == 2


def test_boot_files_for_both_backends(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "OUT", tmp_path)
    files = {"gate2_vm_manifest.json": b"{}", "gate3_vm_payload.json": b"{}"}
    extra = ["--gate2-manifest", "/content/gate23/gate2_vm_manifest.json"]
    for backend, marker in (("colab", "runtime.unassign()"), ("cloudrift", "shutdown")):
        boot = launcher.build_boot(files, backend, 70, 90, extra)
        text = boot.read_text(encoding="utf-8")
        compile(text, "boot", "exec")
        assert marker in text and "gate23_combined.py" in text and "GATE23-RUNNER-EXIT" in text
        for name in (*launcher.VM_FILES, *files):
            assert f'"{name}"' in text
    assert "google.colab" not in text  # the CloudRift boot file does not call Colab
    cmds = launcher.cloudrift_commands(boot, tmp_path / "boot.sh", ["gate2", "gate3"])
    assert cmds[-1].startswith("rift instance terminate") and sum("results.tar.gz" in c for c in cmds) == 2


def test_launch_locks(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(launcher, "OUT", tmp_path)
    monkeypatch.setattr(launcher, "usage", lambda: (_ for _ in ()).throw(AssertionError("Colab was contacted")))
    monkeypatch.setattr(launcher.subprocess, "Popen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran")))
    assert launcher.main(["--gates", "gate2"]) == 0
    assert "Dry run. Nothing was created on Colab." in capsys.readouterr().out
    assert launcher.main(["--gates", "gate2", "--launch"]) == 2
    assert "Refusing to launch" in capsys.readouterr().out
    assert launcher.main(["--gates", "gate2", "--backend", "cloudrift"]) == 0
    out = capsys.readouterr().out
    assert "Nothing was rented" in out and "rift instance terminate" in out
    assert (tmp_path / "gate23_cloudrift_boot.sh").read_text().startswith("#!/usr/bin/env bash")
    # even with both flags the cloudrift backend refuses
    assert launcher.main(["--gates", "gate2", "--backend", "cloudrift", "--launch", "--audit-ok"]) == 2
    assert "Rohith's explicit OK" in capsys.readouterr().out
    manifest = json.loads(launcher.g2l.MANIFEST.read_text(encoding="utf-8"))
    assert manifest["model"]["repo"].endswith("Inkling-2-Mini")
