"""Tests for the Gate 3 scorer's page assembly and tables, and for the combined Gate 2 + 3 runner and launcher.
No scoring harness, no model, no Colab call and no CloudRift call is made here."""

from __future__ import annotations

import json
import sys
import types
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
    assert cmds[-2].startswith("rift instance terminate") and sum("results.tar.gz" in c for c in cmds) == 2
    assert cmds[-1].startswith("tar -xzf")  # unpacking comes after the terminate


def test_launch_locks(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(launcher, "OUT", tmp_path)
    monkeypatch.setattr(launcher, "usage", lambda: (_ for _ in ()).throw(AssertionError("Colab was contacted")))
    monkeypatch.setattr(launcher.subprocess, "Popen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran")))
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran")))
    assert launcher.main(["--gates", "gate2"]) == 0
    assert "Dry run. Nothing was created on Colab." in capsys.readouterr().out
    assert launcher.main(["--gates", "gate2", "--launch"]) == 2
    assert "Refusing to launch" in capsys.readouterr().out
    assert launcher.main(["--gates", "gate2", "--backend", "cloudrift"]) == 0
    out = capsys.readouterr().out
    assert "Nothing was rented" in out and "rift instance terminate" in out
    script = (tmp_path / "gate23_cloudrift_boot.sh").read_text()
    assert script.startswith("#!/usr/bin/env bash") and "nvidia-driver-595-open" in script
    assert "GATE23-BOOT-END" in script and "GATE23-BOOT-FAILED" in script
    assert "pci=realloc" in script and "/sys/bus/pci/rescan" in script and "@reboot" in script
    for lib in ("httpx", "pillow", "numpy", "pypdfium2", "huggingface_hub"):  # imported before the runner installs
        assert lib in script
    # without the director's flag the cloudrift backend refuses too, before any rift call
    assert launcher.main(["--gates", "gate2", "--backend", "cloudrift", "--launch"]) == 2
    assert "Refusing to launch" in capsys.readouterr().out
    called = []
    monkeypatch.setattr(launcher, "cloudrift_launch", lambda *a: called.append(a) or 7)
    assert launcher.main(["--gates", "gate2", "--backend", "cloudrift", "--launch", "--audit-ok"]) == 7
    assert len(called) == 1 and called[0][3] == ["gate2"]
    manifest = json.loads(launcher.g2l.MANIFEST.read_text(encoding="utf-8"))
    assert manifest["model"]["repo"].endswith("Inkling-2-Mini")


# --------------------------------------------------------------------------- the 96 GB card


def test_autoscale_only_on_a_big_card():
    base = ["--max-model-len", "65536", "--max-num-seqs", "48", "--gpu-memory-utilization", "0.92"]

    def fakes():
        g2 = types.SimpleNamespace(MAX_NUM_SEQS=48, EPISODES_IN_FLIGHT=24, BASE_FLAGS=base,
                                   SERVE_FLAGS=[[*base, "--kv-cache-dtype", "fp8"], base])  # fmt: skip
        return g2, types.SimpleNamespace(IN_FLIGHT=32)

    g2, g3 = fakes()
    for small in (["NVIDIA A100-SXM4-40GB", "40960"], ["NVIDIA L4", "23034"], ["?"], [], ["x", "n/a"]):
        assert combined.autoscale(small, g2, g3) is None
    assert (g2.MAX_NUM_SEQS, g2.EPISODES_IN_FLIGHT, g3.IN_FLIGHT) == (48, 24, 32) and g2.SERVE_FLAGS[1] is base
    got = combined.autoscale(["NVIDIA RTX PRO 6000 Blackwell", "97887"], g2, g3)
    assert got == {"gpu_mib": 97887, "max_num_seqs": 80, "gate2_in_flight": 48, "gate3_in_flight": 48}
    assert (g2.MAX_NUM_SEQS, g2.EPISODES_IN_FLIGHT, g3.IN_FLIGHT) == (80, 48, 48)
    for flags in (g2.BASE_FLAGS, *g2.SERVE_FLAGS):
        assert flags[flags.index("--max-num-seqs") + 1] == "80" and "48" not in flags
    assert g2.SERVE_FLAGS[0][-2:] == ["--kv-cache-dtype", "fp8"] and base[3] == "48"  # the input is not changed


def test_autoscale_on_the_real_flag_lists():
    import gate2_colab_a100 as g2
    import gate3_colab_a100 as g3

    fake2 = types.SimpleNamespace(
        MAX_NUM_SEQS=g2.MAX_NUM_SEQS,
        EPISODES_IN_FLIGHT=g2.EPISODES_IN_FLIGHT,
        BASE_FLAGS=list(g2.BASE_FLAGS),
        SERVE_FLAGS=[list(f) for f in g2.SERVE_FLAGS],
    )
    fake3 = types.SimpleNamespace(IN_FLIGHT=g3.IN_FLIGHT)
    assert combined.autoscale(["NVIDIA RTX PRO 6000", "97887"], fake2, fake3)
    assert len(fake2.SERVE_FLAGS) == len(g2.SERVE_FLAGS) == 3
    for new, old in zip(fake2.SERVE_FLAGS, g2.SERVE_FLAGS, strict=True):
        assert len(new) == len(old) and new[new.index("--max-num-seqs") + 1] == "80"
        assert [x for i, x in enumerate(new) if i != new.index("--max-num-seqs") + 1] == [
            x for i, x in enumerate(old) if i != old.index("--max-num-seqs") + 1]  # fmt: skip


# --------------------------------------------------------------------------- CloudRift

TYPES = """A new version of rift is available
 Name                        Brand                  Manufacturer  Variants  Available  Cost/hr (cents)
 rtx4090-8-48-250-x          RTX 4090               NVIDIA        4         3          160
 rtxpro6000-11-50-500-1l     RTX PRO 6000 Max-Q WE  NVIDIA        8         2          1072
 rtxpro6000-12-100-1500-nr   RTX PRO 6000 WE        NVIDIA        8         0          1032
 rtxpro6000-7-72-750-xam     RTX PRO 6000 WE        NVIDIA        2         1          420
 rtxpro6000-9-99-999-big     RTX PRO 6000 SE        NVIDIA        1         5          900
"""
UUID = "0f8fad5b-d9cb-469f-a165-70867728950e"


def test_instance_type_table_and_the_pick():
    rows = launcher.parse_instance_types(TYPES)
    assert [r["name"] for r in rows][:2] == ["rtx4090-8-48-250-x", "rtxpro6000-11-50-500-1l"] and len(rows) == 5
    assert rows[1] == {"name": "rtxpro6000-11-50-500-1l", "brand": "RTX PRO 6000 Max-Q WE NVIDIA", "variants": 8,
                       "available": 2, "cents": 1072}  # fmt: skip
    # the cheapest free RTX PRO 6000 per GPU: 1072 / 8 = 1.34; the 1.29 one has none free; the 4090 is not it
    assert launcher.pick_instance_type(rows, 2.50) == {"type": "rtxpro6000-11-50-500-1l.1", "usd": 1.34,
                                                        "available": 2}  # fmt: skip
    assert launcher.pick_instance_type(rows, 1.00) is None  # the price cap
    none_free = [{**r, "available": 0} for r in rows]
    assert launcher.pick_instance_type(none_free, 2.50) is None
    only_dear = [r for r in rows if r["name"].endswith("big")]
    assert launcher.pick_instance_type(only_dear, 2.50) is None and launcher.pick_instance_type(only_dear, 9.0)
    assert launcher.parse_instance_types("") == []


def test_rent_output_ssh_address_and_active_instances():
    assert launcher.parse_instance_id(f"Renting...\n{UUID}\nnew version of rift\n") == UUID
    assert launcher.parse_instance_id("error: no capacity\nid 0f8fad5b in text") is None
    assert launcher.ssh_address({"host_address": "1.2.3.4", "port_mappings": [[22, 42901], [8000, 42902]]}) == (
        "1.2.3.4", 42901)  # fmt: skip
    assert launcher.ssh_address({"host_address": "1.2.3.4", "port_mappings": []}) is None
    assert launcher.ssh_address({"port_mappings": [[22, 1]]}) is None
    listed = [
        {"id": "a", "status": "Active"},
        {"id": "b", "status": "Terminated"},
        {"id": "c", "status": "Deactivating"},
        {"id": "d", "status": "Active", "resources_released": True},
    ]
    assert [i["id"] for i in launcher.active_instances(listed)] == ["a", "c"]
    opts = launcher.ssh_options(42901)
    assert opts[:2] == ["-p", "42901"] and launcher.ssh_options(42901, scp=True)[0] == "-P"
    assert "BatchMode=yes" in opts and "UserKnownHostsFile=/dev/null" in opts


def test_boot_file_counts_the_runner_deadline_from_the_rent(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "OUT", tmp_path)
    text = launcher.build_boot({}, "cloudrift", 60, 75, []).read_text(encoding="utf-8")
    assert 'RUN_DEADLINE_MIN = float("60")' in text and "GATE23_RUN_UNTIL_UNIX" in text
    assert "VM_DEADLINE_MIN = 75.0" in text


class FakeRift:
    """`rift` as the launcher sees it: one instance appears on rent and goes after `ends_after` terminate calls."""

    def __init__(self, rent_out: str = UUID + "\n", ends_after: int = 2, list_fails: int = 0):
        self.rent_out, self.ends_after, self.list_fails = rent_out, ends_after, list_fails
        self.calls: list[tuple] = []
        self.instances: list[dict] = []
        self.terminates = 0

    def rift(self, *args, timeout=120):
        self.calls.append(args)
        out = ""
        if args[:2] == ("instance-type", "list"):
            out = TYPES
        elif args[:2] == ("instance", "rent"):
            self.instances = [{"id": UUID, "instance_name": args[args.index("--name") + 1], "status": "Active"}]
            out = self.rent_out
        elif args[:2] == ("instance", "inspect"):
            out = json.dumps({"id": UUID, "host_address": "1.2.3.4", "port_mappings": [[22, 42901]]})
        elif args[:2] == ("instance", "terminate"):
            self.terminates += 1
            if self.terminates >= self.ends_after:
                self.instances = []
        return launcher.subprocess.CompletedProcess(args, 0, out, "")

    def listing(self):
        if self.list_fails:
            self.list_fails -= 1
            return None
        return list(self.instances)


def rig(monkeypatch, tmp_path, fake, follow):
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True, exist_ok=True)
    (home / ".ssh" / "id_ed25519").write_text("key")
    monkeypatch.setattr(launcher.Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(launcher, "OUT", tmp_path / "out")
    monkeypatch.setattr(launcher, "GATE_OUT", {"gate2": tmp_path / "g2", "gate3": tmp_path / "g3"})
    monkeypatch.setattr(launcher.shutil, "which", lambda name: None if name == "caffeinate" else f"/bin/{name}")
    monkeypatch.setattr(launcher, "rift", fake.rift)
    monkeypatch.setattr(launcher, "rift_instances", fake.listing)
    monkeypatch.setattr(launcher.time, "sleep", lambda s: None)
    monkeypatch.setattr(launcher.signal, "alarm", lambda s: 0)
    monkeypatch.setattr(launcher.signal, "signal", lambda *a: None)
    monkeypatch.setattr(launcher.subprocess, "Popen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran")))
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran")))
    events: list[str] = []

    def ssh_run(host, port, command, timeout=90, stdin=None):
        events.append("ssh:" + command[:40])
        return launcher.subprocess.CompletedProcess([], 0, "SSH_OK BOOT_STARTED", "")

    def scp(port, src, dst, tries=4, timeout=600):
        events.append(f"scp:{Path(src).name}")
        if dst.endswith("results.tar.gz"):
            import io
            import tarfile

            gate = Path(dst).name.split("_")[0]
            run = {"rows": 3} if gate == "gate2" else {"rank_rows": 2, "header_rows": 1}
            blob = json.dumps({"status": "ok", "run": run}).encode()
            with tarfile.open(dst, "w:gz") as tf:
                info = tarfile.TarInfo(f"{gate}/DONE.json")
                info.size = len(blob)
                tf.addfile(info, io.BytesIO(blob))
        return True

    def follow_log(host, port, log_path):
        events.append("follow")
        return follow()

    monkeypatch.setattr(launcher, "ssh_run", ssh_run)
    monkeypatch.setattr(launcher, "scp", scp)
    monkeypatch.setattr(launcher, "follow_log", follow_log)
    args = types.SimpleNamespace(session="gate23", run_deadline_min=60.0, vm_deadline_min=75.0, max_usd_per_hour=2.5,
                                 max_usd_per_hour_l40s=1.0)  # fmt: skip
    boot, script = tmp_path / "gate23_boot_cloudrift.py", tmp_path / "gate23_cloudrift_boot.sh"
    return args, boot, script, events


def test_cloudrift_run_terminates_before_unpacking(monkeypatch, tmp_path, capsys):
    fake = FakeRift()
    args, boot, script, events = rig(
        monkeypatch, tmp_path, fake, lambda: {"finished": True, "ended": True, "boot_failed": False}
    )
    unpacked_while_rented = []
    real = launcher.unpack_and_check
    monkeypatch.setattr(launcher, "unpack_and_check",
                        lambda *a: unpacked_while_rented.append(bool(fake.instances)) or real(*a))  # fmt: skip
    rc = launcher.cloudrift_launch(args, boot, script, ["gate2", "gate3"], {"gate2": 3, "gate3": 3})
    out = capsys.readouterr().out
    assert rc == 0 and unpacked_while_rented == [False, False] and fake.instances == []
    assert events[:3] == ["ssh:echo SSH_OK", "scp:gate23_boot_cloudrift.py", "scp:gate23_cloudrift_boot.sh"]
    assert events[3].startswith("ssh:(GATE23_RUN_UNTIL_UNIX=")
    assert events[4:] == ["follow", "scp:gate2_results.tar.gz", "scp:gate3_results.tar.gz"]
    rent = next(c for c in fake.calls if c[:2] == ("instance", "rent"))
    assert rent[rent.index("--instance-type") + 1] == "rtxpro6000-11-50-500-1l.1" and "fable90" in rent
    assert rent[rent.index("--image") + 1].endswith("noble-server-cloudimg-amd64.img")
    assert fake.terminates == 2 and "GATE23-TERMINATED True" in out and "0 active instances" in out


def test_cloudrift_terminates_on_any_failure(monkeypatch, tmp_path, capsys):
    for boom in (RuntimeError("ssh died"), KeyboardInterrupt("signal 15"), TimeoutError("wall")):
        fake = FakeRift(list_fails=0)

        def follow(exc=boom):
            raise exc

        args, boot, script, _ = rig(monkeypatch, tmp_path, fake, follow)
        assert launcher.cloudrift_launch(args, boot, script, ["gate2"], {"gate2": 3}) == 1
        assert fake.instances == [] and fake.terminates == 2
        assert "GATE23-TERMINATED True" in capsys.readouterr().out
    # the rent printed no id, yet an instance exists: it is found by its name and terminated
    fake = FakeRift(rent_out="error: something\n")
    args, boot, script, events = rig(monkeypatch, tmp_path, fake, lambda: {})
    assert launcher.cloudrift_launch(args, boot, script, ["gate2"], {"gate2": 3}) == 1
    assert fake.instances == [] and events == [] and "rent failed" in capsys.readouterr().out
    # an instance that will not go away is reported, never passed over
    fake = FakeRift(ends_after=10**9)
    args, boot, script, _ = rig(monkeypatch, tmp_path, fake, lambda: {"finished": True, "ended": True})
    assert launcher.cloudrift_launch(args, boot, script, ["gate2"], {"gate2": 3}) == 3
    assert "MAY STILL BE BILLED" in capsys.readouterr().out and fake.terminates == 45


def test_a_failed_boot_pulls_nothing_and_terminates(monkeypatch, tmp_path, capsys):
    fake = FakeRift()
    args, boot, script, events = rig(
        monkeypatch, tmp_path, fake, lambda: {"finished": False, "ended": True, "boot_failed": True}
    )
    assert launcher.cloudrift_launch(args, boot, script, ["gate2", "gate3"], {"gate2": 3, "gate3": 3}) == 1
    assert not any("results.tar.gz" in e for e in events) and events[-1].startswith("ssh:tail -n 40 apt.log")
    assert fake.instances == [] and "GATE23-TERMINATED True" in capsys.readouterr().out


def test_cloudrift_preflight_rents_nothing(monkeypatch, tmp_path, capsys):
    fake = FakeRift()
    args, boot, script, _ = rig(monkeypatch, tmp_path, fake, lambda: {})
    fake.instances = [{"id": "x", "instance_name": "other", "status": "Active"}]
    assert launcher.cloudrift_launch(args, boot, script, ["gate2"], {"gate2": 3}) == 2
    assert "already active" in capsys.readouterr().out
    fake.instances = []
    args.max_usd_per_hour = 1.0
    assert launcher.cloudrift_launch(args, boot, script, ["gate2"], {"gate2": 3}) == 2
    assert "Nothing was rented" in capsys.readouterr().out
    fake.list_fails = 1
    args.max_usd_per_hour = 2.5
    assert launcher.cloudrift_launch(args, boot, script, ["gate2"], {"gate2": 3}) == 2
    assert not any(c[:2] == ("instance", "rent") for c in fake.calls) and fake.terminates == 0


def test_l40s_is_taken_only_when_no_rtx_pro_6000_is_free(monkeypatch, tmp_path, capsys):
    l40s = " l40s-24c-kn                 L40S                   NVIDIA        8         2          520\n"
    done = {"finished": True, "ended": True, "boot_failed": False}
    for table, cap, want in (
        (TYPES + l40s, 1.0, "rtxpro6000-11-50-500-1l.1"),  # both free: the RTX PRO 6000
        (TYPES.replace("  2          1072", "  0          1072").replace("  1          420", "  0          420")
         .replace("  5          900", "  0          900") + l40s, 1.0, "l40s-24c-kn.1"),
        (l40s, 0.5, None),  # 0.65 USD/h is over this cap
        (l40s.replace("  2  ", "  0  "), 1.0, None),
    ):  # fmt: skip
        fake = FakeRift()
        real = fake.rift
        fake.rift = lambda *a, timeout=120, real=real, table=table: (
            launcher.subprocess.CompletedProcess(a, 0, table, "") if a[:2] == ("instance-type", "list") else real(*a)
        )
        args, boot, script, _ = rig(monkeypatch, tmp_path, fake, lambda: done)
        args.max_usd_per_hour_l40s = cap
        rc = launcher.cloudrift_launch(args, boot, script, ["gate2"], {"gate2": 3})
        out = capsys.readouterr().out
        rent = [c for c in fake.calls if c[:2] == ("instance", "rent")]
        if want is None:
            assert rc == 2 and not rent and "Nothing was rented" in out
        else:
            assert rc == 0 and rent[0][rent[0].index("--instance-type") + 1] == want and fake.instances == []
            gpu = "L40S" if want.startswith("l40s") else "RTX PRO 6000"
            assert f"pre-flight: {gpu}, {want} at" in out


def test_terminate_waits_out_a_failing_list_call(monkeypatch):
    fake = FakeRift(ends_after=1, list_fails=3)
    fake.instances = [{"id": UUID, "instance_name": "gate23", "status": "Active"}]
    monkeypatch.setattr(launcher, "rift", fake.rift)
    monkeypatch.setattr(launcher, "rift_instances", fake.listing)
    monkeypatch.setattr(launcher.time, "sleep", lambda s: None)
    assert launcher.rift_terminate(UUID, "gate23") is True  # a list call that fails is never read as "none left"
    assert fake.terminates >= 1 and fake.instances == []
    fake = FakeRift()
    fake.instances = [{"id": "other-id", "instance_name": "someone-else", "status": "Active"}]
    monkeypatch.setattr(launcher, "rift", fake.rift)
    monkeypatch.setattr(launcher, "rift_instances", fake.listing)
    assert launcher.rift_terminate(None, "gate23", tries=3) is False and fake.terminates == 0  # not ours: untouched


def test_follow_log_reconnects_without_losing_or_repeating_lines(monkeypatch, tmp_path):
    sessions = [["GATE23-BOOT driver ready\n", "noise\n", "status phase=load gpu=0%\n", "cut li"], [],
                ["cut line\n", "GATE23-FINISHED\n", "GATE23-BOOT-END 0\n", "never read\n"]]  # fmt: skip
    starts = []

    class Proc:
        def __init__(self, cmd, **kwargs):
            starts.append(cmd[-1])
            self.stdout = iter(sessions.pop(0))
            assert kwargs["stderr"] == launcher.subprocess.DEVNULL

        def poll(self):
            return 0

        def wait(self):
            return 0

    monkeypatch.setattr(launcher.subprocess, "Popen", Proc)
    monkeypatch.setattr(launcher.time, "sleep", lambda s: None)
    log = tmp_path / "launch.log"
    seen = launcher.follow_log("1.2.3.4", 42901, log)
    assert seen == {"finished": True, "ended": True, "boot_failed": False}
    assert [s.split()[2] for s in starts] == ["+1", "+4", "+4"]
    assert log.read_text().splitlines() == ["GATE23-BOOT driver ready", "noise", "status phase=load gpu=0%",
                                            "cut line", "GATE23-FINISHED", "GATE23-BOOT-END 0"]  # fmt: skip


def test_link_cuda_runtime_adds_lib64_and_plain_names(tmp_path):
    lib = tmp_path / "lib/python3.12/site-packages/nvidia/cu13/lib"
    lib.mkdir(parents=True)
    (lib / "libcudart.so.13").write_bytes(b"x")
    (lib / "libcudart_static.a").write_bytes(b"x")
    (tmp_path / "lib/python3.12/site-packages/nvidia/cudnn/lib").mkdir(parents=True)
    made = combined.link_cuda_runtime(tmp_path)
    assert (lib.parent / "lib64" / "libcudart.so").read_bytes() == b"x"
    assert len(made) == 2 and not (tmp_path / "lib/python3.12/site-packages/nvidia/cudnn/lib64").exists()
    assert combined.link_cuda_runtime(tmp_path) == []  # a second call changes nothing
