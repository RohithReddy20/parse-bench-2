"""serve/run_opb_gpu.py without a GPU or a cloud CLI: the dry run, the launch guard, the teardown on every exit
path, the release loops of both targets, the runner split and the answers that go back to the Mac."""

from __future__ import annotations

import io
import json
import os
import signal
import sys
import tarfile
from collections import Counter
from pathlib import Path

import pytest
from serve.run_manifest import run_manifest

from docparse.models.cache import Cache
from docparse.models.calls import ModelCall, ModelRef
from docparse.models.manifest import ManifestWriter
from evalkit.external import omni_parse_bench as opb
from serve import run_opb_gpu as gpu

COUNTS = {"pages": 200, "pdf": 146, "png": 54, "blocks": 49, "seen": 88}


@pytest.fixture
def mac(monkeypatch, tmp_path):
    """The Mac side with the selection stubbed, runs under tmp_path, a one-file bundle, and every way out to a GPU
    or a cloud CLI made to fail the test."""
    monkeypatch.setattr(gpu, "selection_counts", lambda sample, all_pages: COUNTS)
    monkeypatch.setattr(opb, "run_dir", lambda name: tmp_path / "runs" / name)
    monkeypatch.setattr(gpu, "BUNDLE", ("pyproject.toml",))

    def forbidden(*a, **k):
        raise AssertionError("a dry run must not launch anything")

    for name in ("launch", "ColabTarget", "CloudRiftTarget", "stream"):
        monkeypatch.setattr(gpu, name, forbidden)
    monkeypatch.setattr(gpu.subprocess, "run", forbidden)
    monkeypatch.setattr(gpu.subprocess, "Popen", forbidden)
    return tmp_path


@pytest.mark.parametrize("flags", [[], ["--dry-run"], ["--launch", "--dry-run"], ["--target", "cloudrift", "--all"]])
def test_dry_run_is_the_default_and_never_launches(mac, capsys, flags):
    assert gpu.main(flags) == 0
    out = capsys.readouterr().out
    assert "Dry run: nothing was assigned or rented" in out
    assert "chandra-ocr-2/ocr-layout 200" in out
    boot = mac / "runs" / ("opb-gpu-all" if "--all" in flags else "opb-gpu-p200") / "gpu"
    assert (boot / "bundle.tar.xz").exists() and (boot / "host.sh").exists()


def test_launch_flag_reaches_the_target(mac, monkeypatch):
    seen = []
    monkeypatch.setattr(gpu, "ColabTarget", lambda *a, **k: "colab-target")
    monkeypatch.setattr(gpu, "launch", lambda target, dest: seen.append(target) or 2)
    assert gpu.main(["--launch"]) == 2
    assert seen == ["colab-target"]


def test_cli_rejects_unknown_gpu_and_both_selections(mac):
    with pytest.raises(SystemExit):
        gpu.main(["--gpus", "H100"])
    with pytest.raises(SystemExit):
        gpu.main(["--sample", "20", "--all"])


class FakeTarget:
    def __init__(self, fail_at: str = "", release_ok: bool = True, exc: BaseException | None = None):
        self.fail_at, self.release_ok, self.exc, self.done = fail_at, release_ok, exc, []

    def _step(self, name):
        self.done.append(name)
        if name == self.fail_at:
            raise self.exc or RuntimeError(f"{name} broke")

    def preflight(self):
        self._step("preflight")

    def acquire(self):
        self._step("acquire")

    def execute(self):
        self._step("execute")
        return True

    def fetch(self, dest):
        self.done.append("fetch")
        return self.fail_at == ""

    def release(self):
        self.done.append("release")
        return self.release_ok

    def stuck_hint(self):
        return "stop it by hand"


def test_launch_happy_path_releases(tmp_path):
    t = FakeTarget()
    assert gpu.launch(t, tmp_path / "r.tgz") == 0
    assert t.done == ["preflight", "acquire", "execute", "fetch", "release"]


@pytest.mark.parametrize("fail_at", ["acquire", "execute"])
@pytest.mark.parametrize("exc", [RuntimeError("boom"), KeyboardInterrupt("ctrl-c"), TimeoutError("wall")])
def test_launch_releases_on_any_failure_after_preflight(tmp_path, fail_at, exc):
    t = FakeTarget(fail_at, exc=exc)
    assert gpu.launch(t, tmp_path / "r.tgz") == 1
    assert t.done[-1] == "release"
    assert ("fetch" in t.done) == (fail_at == "execute")  # partial results are pulled before the release


def test_refused_preflight_creates_nothing_to_release(tmp_path):
    t = FakeTarget("preflight", exc=gpu.Refused("balance too low"))
    assert gpu.launch(t, tmp_path / "r.tgz") == 2
    assert "release" not in t.done


def test_unconfirmed_release_is_exit_3_with_the_command(tmp_path, capsys):
    assert gpu.launch(FakeTarget(release_ok=False), tmp_path / "r.tgz") == 3
    assert "THE GPU MAY STILL BE BILLING. Run: stop it by hand" in capsys.readouterr().out


def test_sigterm_during_the_run_still_releases_and_restores_handlers(tmp_path):
    class Killed(FakeTarget):
        def execute(self):
            self.done.append("execute")
            os.kill(os.getpid(), signal.SIGTERM)

    before = signal.getsignal(signal.SIGTERM)
    t = Killed()
    assert gpu.launch(t, tmp_path / "r.tgz") == 1
    assert t.done[-1] == "release"
    assert signal.getsignal(signal.SIGTERM) == before


class FakeCli:
    """A cloud CLI that answers from scripted outputs per command and records the calls."""

    def __init__(self, answers):
        self.answers, self.calls = answers, []

    def __call__(self, *args, timeout=120):
        self.calls.append(args)
        out = self.answers(args, len([c for c in self.calls if c[:2] == args[:2]]))
        code, text = out if isinstance(out, tuple) else (0, out)
        return gpu.subprocess.CompletedProcess(args, code, text, "")


def test_colab_release_stops_until_no_assignment(tmp_path):
    cli = FakeCli(lambda a, n: f"balance: 160.0\nActive assignments: {1 if n < 3 else 0}" if a[0] == "usage" else "")
    t = gpu.ColabTarget("opb", ["A100"], {}, tmp_path / "log", 15, 60, cli=cli, sleep=lambda s: None)
    assert t.release() is True
    assert [c for c in cli.calls if c[0] == "stop"] == [("stop", "-s", "opb")] * 3
    never = FakeCli(lambda a, n: "Active assignments: 1" if a[0] == "usage" else "")
    assert (
        gpu.ColabTarget("opb", ["A100"], {}, tmp_path / "log", 15, 60, cli=never, sleep=lambda s: None).release(tries=4)
        is False
    )


def test_colab_preflight_refuses_low_balance_or_active_runtime(tmp_path):
    for text in ("balance: 3.0\nActive assignments: 0", "balance: 160\nActive assignments: 1", "no answer"):
        t = gpu.ColabTarget("opb", ["A100"], {}, tmp_path / "log", 15, 60, cli=FakeCli(lambda a, n, s=text: s))
        with pytest.raises(gpu.Refused):
            t.preflight()


def test_cloudrift_terminates_until_the_list_is_empty(tmp_path):
    ours = [{"id": "11111111-2222-3333-4444-555555555555", "status": "Active", "instance_name": "opb"}]

    def answers(args, n):
        if args[:2] == ("instance", "list"):
            return (1, "") if n == 1 else json.dumps(ours if n < 4 else [])  # a failed list is never "none"
        return ""

    cli = FakeCli(answers)
    t = gpu.CloudRiftTarget("opb", {}, tmp_path / "log", 2.2, 1.0, 60, cli=cli, sleep=lambda s: None)
    assert t.release() is True
    terminated = [c for c in cli.calls if c[:2] == ("instance", "terminate")]
    assert terminated and all(c[-1] == ours[0]["id"] for c in terminated)
    stuck = FakeCli(lambda a, n: json.dumps(ours) if a[:2] == ("instance", "list") else "")
    t2 = gpu.CloudRiftTarget("opb", {}, tmp_path / "log", 2.2, 1.0, 60, cli=stuck, sleep=lambda s: None)
    assert t2.release(tries=3) is False


def test_cloudrift_picks_the_cheapest_free_card_under_the_cap():
    rows = gpu.parse_instance_types(
        "NAME BRAND VARIANTS AVAILABLE CENTS\n"
        "rtxpro6000-7-72-750-xam NVIDIA RTX PRO 6000 2 3 390\n"
        "rtxpro6000-x NVIDIA RTX PRO 6000 1 0 150\n"
        "l40s-a NVIDIA L40S 1 2 66\n"
    )
    assert gpu.pick_instance_type(rows, 2.2, "RTX PRO 6000") == {"type": "rtxpro6000-7-72-750-xam.1", "usd": 1.95}
    assert gpu.pick_instance_type(rows, 1.5, "RTX PRO 6000") is None
    assert gpu.pick_instance_type(rows, 1.0, "L40S")["type"] == "l40s-a.1"


def test_runners_split_ocria_page_reads_from_its_attention_pass():
    assert gpu.runner_of("OCRia-1", "ocria-1/page") == "vllm:OCRia-1"
    assert gpu.runner_of("OCRia-1", "ocria-1/attention") == "torch:attention"
    assert gpu.runner_of("docling-layout-heron", "heron/detect") == "torch:heron"
    assert gpu.runner_of("PP-DocLayoutV3_safetensors", "pp-doclayout-v3/detect") == "torch:ppdoclayout"
    with pytest.raises(ValueError):
        gpu.runner_of("olmOCR-2-7B-1025", "olmocr-2/page")


def test_vllm_command_by_card_size():
    small = gpu.vllm_command("OCRia-1", "rev", 8000, 22.5)
    assert small[small.index("--max-model-len") + 1] == "12288" and small[small.index("--max-num-seqs") + 1] == "16"
    big = gpu.vllm_command("Qwen3.8-27B-FP8", "rev", 8002, 95.6)
    assert big[big.index("--gpu-memory-utilization") + 1] == "0.48" and big[-2:] == ["--reasoning-parser", "qwen3"]
    assert sum(m.share for m in gpu.MODELS.values()) <= 0.85  # all warm on one big card, torch passes beside them
    pool = gpu.WarmPool("vllm", "L4", 22.5, gpu.Path("/nonexistent"))
    assert not pool.fits("vllm:Qwen3.8-27B-FP8") and pool.fits("torch:attention")


def test_cloudrift_pair_cap_uses_actual_two_gpu_variant(monkeypatch):
    variants = [
        dict(name="one", gpu_count=1, available_nodes=2, cost_per_hour=65),
        dict(name="sold", gpu_count=2, available_nodes=0, cost_per_hour=100),
        dict(name="two", gpu_count=2, available_nodes=1, cost_per_hour=130),
    ]
    data = {"data": {"instance_types": [{"brand_short": "RTX 5090", "variants": variants}]}}
    monkeypatch.setattr(gpu.urllib.request, "urlopen", lambda *a, **kw: io.StringIO(json.dumps(data)))
    assert gpu.pick_5090_pair(1.29) is None
    assert gpu.pick_5090_pair(1.30) == {"type": "two", "usd": 1.30}


def test_pair_replicates_readers_and_splits_qwen(tmp_path, monkeypatch):
    servers = []
    monkeypatch.setattr(gpu, "wait_ready", lambda *args: None)
    monkeypatch.setattr(gpu, "stop_group", lambda proc: None)
    monkeypatch.setattr(gpu, "reap_gpu", lambda: None)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    def start(cmd, **kw):
        servers.append((cmd, kw["env"].get("CUDA_VISIBLE_DEVICES")))

    pool = gpu.WarmPool("vllm", "2x RTX 5090", 31.8, tmp_path, popen=start, pair=True)
    assert pool.fits("vllm:Qwen3.8-27B-FP8")
    pool.executor("vllm:chandra-ocr-2", [_call("chandra-ocr-2/ocr-layout", "datalab-to/chandra-ocr-2", 1)])
    assert len(pool.servers) == 2
    pool.executor("vllm:Qwen3.8-27B-FP8", [_call("qwen/chart-v2b", "Qwen/Qwen3.8-27B-FP8", 2)])
    assert len(pool.servers) == 1
    assert [device for _, device in servers] == ["0", "1", None]
    assert all(cmd[cmd.index("--max-model-len") + 1] == "32768" for cmd, _ in servers)
    cmd, _ = servers[-1]
    assert cmd[cmd.index("--pipeline-parallel-size") + 1] == "2"
    assert cmd[cmd.index("--max-num-seqs") + 1] == "12"
    assert pool.concurrency("vllm:Qwen3.8-27B-FP8") == 12


def test_drop_torch_releases_only_the_ocria_probe(tmp_path, monkeypatch):
    from types import SimpleNamespace

    probes = {"ocria_ground_probe": object(), "sdpa": object()}
    interface = SimpleNamespace(_global_mapping=probes)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AttentionInterface=interface))
    pool = gpu.WarmPool("vllm", "test", 32, tmp_path)
    pool.torch["torch:attention"] = lambda: None
    pool.drop_torch()
    assert list(probes) == ["sdpa"] and not pool.torch


def test_host_workers_from_cpus_and_ram():
    assert gpu.host_workers(cpus=16, avail_gb=72) == 15
    assert gpu.host_workers(cpus=12, avail_gb=40) == 6
    assert gpu.host_workers(cpus=2, avail_gb=4) == 1


def test_estimate_uses_the_pilot_rates():
    e = gpu.estimate(200, 49, "RTX PRO 6000")
    assert e["calls"] == {"chandra-ocr-2/ocr-layout": 200, "ocria-1/page": 200, "pp-doclayout-v3/detect": 195,
                          "heron/detect": 49, "ocria-1/attention": 49, "qwen3.8": 113}  # fmt: skip
    assert e["gpu_min"] * 60 == pytest.approx(264 + 616 + 28 + 12 + 72 + 341 + 388 + 91)
    assert e["deferred_qwen"] == 0 and e["cu"] == 0 and 1.0 < e["usd"] < 2.5
    a100 = gpu.estimate(2937, 686, "A100")
    assert a100["deferred_qwen"] == 1659 and a100["usd"] == 0 and a100["tail_usd"] > 0
    full = gpu.estimate(2937, 686, "RTX PRO 6000", Counter(e["calls"]))
    assert full["calls"]["qwen3.8"] == 1546 and full["calls"]["ocria-1/attention"] == 637
    assert 450 < full["wall_min"] < 460


def _call(prompt_id: str, repo: str, i: int) -> ModelCall:
    return ModelCall(model=ModelRef(repo=repo, revision="r" * 40, dtype="bf16"), runtime="vllm-0.34.0",
                     prompt_id=prompt_id, prompt_sha="s" * 64, inputs=[f"{i:x}" * 64])  # fmt: skip


def test_split_pack_and_seed_round_trip(tmp_path, monkeypatch):
    base = tmp_path / "opb-gpu-p2"
    w = ManifestWriter(base / "manifest_OCRia-1")
    calls = [_call("ocria-1/page", "llamaindex/OCRia-1", 1), _call("ocria-1/attention", "llamaindex/OCRia-1", 2)]
    for c in calls:
        w.add(c, {c.inputs[0]: b"png"}, {"page_id": "p"})
    dirs = gpu.split_by_runner(base, 1)
    assert list(dirs) == ["vllm:OCRia-1", "torch:attention"]
    for d in dirs.values():
        run_manifest(d, d / "results.jsonl", lambda c, blobs: {"answer": blobs[c.inputs[0]].decode()})
    (base / "outputs.json").write_text("{}")
    out = tmp_path / gpu.RESULTS
    gpu.pack(base, out)
    with tarfile.open(out) as tf:
        names = sorted(tf.getnames())
    assert "opb-gpu-p2/outputs.json" in names
    assert not any("blobs" in n or "manifest_" in n for n in names)  # text only goes back
    assert sum(n.endswith("results.jsonl") for n in names) == 2
    with tarfile.open(out) as tf:
        tf.extractall(tmp_path / "mac", filter="data")
    cache = Cache(tmp_path / "cache")
    assert gpu.import_answers(tmp_path / "mac" / "opb-gpu-p2" / "answers", cache) == 2
    assert cache.get(calls[1].key()).output == {"answer": "png"}


def test_repeatable_seeds_keep_same_named_passes_and_deduplicate_estimates(mac, monkeypatch, capsys):
    monkeypatch.setattr(opb, "manifest", lambda: [{"page_id": "p"}])
    seeds = [mac / "first", mac / "second"]
    for i, seed in enumerate(seeds, 1):
        d = seed / "pass1-vllm-OCRia-1"
        writer = ManifestWriter(d)
        call = _call("ocria-1/page", "llamaindex/OCRia-1", i)
        writer.add(call, {call.inputs[0]: b"png"}, {"page_id": "p"})
        run_manifest(d, d / "results.jsonl", lambda c, blobs: {"answer": "page"})
    assert gpu.seed_counts([*seeds, *seeds], {"p"}) == {"ocria-1/page": 2}
    assert not gpu.seed_counts(seeds, {"different-page"})
    assert (
        gpu.main(
            [
                "--target",
                "cloudrift",
                "--all",
                "--seed",
                str(seeds[0]),
                "--seed",
                str(seeds[1]),
                "--max-usd-per-hour-l40s",
                "0",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "2 unique successful" in out and "L40S" not in out and "run deadline 600 min" in out
    boot = mac / "runs" / "opb-gpu-all" / "gpu"
    host = (boot / "host.sh").read_text()
    assert "--max-passes 8" in host and "--seed /home/riftuser/opb/seed" in host
    with tarfile.open(boot / "bundle.tar.xz") as tf:
        assert not any("blobs/" in name for name in tf.getnames())
        tf.extractall(mac / "unpack", filter="data")
    assert gpu.import_answers(mac / "unpack" / "seed", Cache(mac / "cache")) == 2


def test_host_answers_are_recoverable_before_the_next_pass(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCPARSE_DATA", str(tmp_path))
    monkeypatch.setenv("DOCPARSE_OCRIA_DIR", str(tmp_path))
    (tmp_path / "ocria_grounding").mkdir()
    (tmp_path / "ocria_grounding/layout.py").touch()
    monkeypatch.setattr(gpu, "gpu_info", lambda: ("test", 96))
    monkeypatch.setattr(gpu.WarmPool, "executor", lambda *args: (lambda c, blobs: {"answer": "ok"}, 1))
    base, out = opb.run_dir("test"), tmp_path / gpu.RESULTS
    call = _call("ocria-1/page", "llamaindex/OCRia-1", 1)

    def harness(cmd):
        if "plan" in cmd:
            if "--only" in cmd:
                raise KeyboardInterrupt  # abort before final write and pack
            writer = ManifestWriter(base / "manifest")
            writer.add(call, {call.inputs[0]: b"png"}, {"page_id": "p"})
            opb._split_by_model(base / "manifest", base)
            plan = {"pages": 1, "errors": [], "per_page": {"p": {"pending": True}}, "next_pass": {"ocria": 1}}
            (base / "plan.json").write_text(json.dumps(plan))
        return gpu.subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(gpu.subprocess, "run", harness)
    with pytest.raises(KeyboardInterrupt):
        gpu.host_main(["--name", "test", "--workers", "1", "--out", str(out)])
    with tarfile.open(out) as tf:
        tf.extractall(tmp_path / "recovered", filter="data")
    recovered = tmp_path / "recovered/test"
    summary = json.loads((recovered / "host_summary.json").read_text())
    assert not summary["finished"] and len(summary["passes"]) == 1
    assert gpu.import_answers(recovered / "answers", Cache(tmp_path / "other-cache")) == 1


def test_checkpoint_survives_interrupted_repack(tmp_path, monkeypatch):
    base = tmp_path / "run"
    base.mkdir()
    out = tmp_path / gpu.RESULTS
    summary = {"passes": [{"pass": 1}], "finished": False, "deferred": {}}
    gpu.checkpoint(base, out, summary)

    def fail(*args, **kwargs):
        raise OSError("out of disk space")

    monkeypatch.setattr(tarfile.TarFile, "add", fail)
    with pytest.raises(OSError):
        gpu.checkpoint(base, out, {**summary, "finished": True})
    assert not out.with_suffix(".part").exists()
    with tarfile.open(out) as tf:
        assert json.load(tf.extractfile("run/host_summary.json")) == summary


def test_cloudrift_direct_ssh_only_on_ready_public_vm():
    info = {"host_address": "example", "status": "Active", "port_mappings": [], "virtual_machines": [{"ready": False}]}
    assert gpu.ssh_endpoint(info) is None
    info["virtual_machines"][0]["ready"] = True
    assert gpu.ssh_endpoint(info) == ("example", 22)
    info["port_mappings"] = [[22, 60012]]
    assert gpu.ssh_endpoint(info) == ("example", 60012)


def test_cloudrift_start_releases_ssh_pipes_before_job_finishes(tmp_path, monkeypatch):
    t = gpu.CloudRiftTarget("opb", {}, tmp_path / "launch.log", 2, 0, 60)
    t.addr = ("test", 1234)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    work = tmp_path / "opb"
    work.mkdir()
    (work / "rift_boot.sh").write_text("for i in {1..100}; do test -f stop && break; sleep .05; done\n")

    def shell(cmd):
        return gpu.subprocess.run(["bash", "-c", cmd], capture_output=True, cwd=tmp_path, timeout=2)

    monkeypatch.setattr(t, "ssh", shell)
    monkeypatch.setattr(t, "monitor", lambda: (work / "boot.pid").read_text().strip().isdigit())
    try:
        assert t.execute()
    finally:
        (work / "stop").touch()


def test_cloudrift_poll_counts_real_newlines_and_recovers_from_disconnect(tmp_path, monkeypatch):
    t = gpu.CloudRiftTarget("opb", {}, tmp_path / "launch.log", 2, 0, 60, sleep=lambda s: None)
    t.addr = ("test", 1234)
    replies = iter(
        [
            (0, b"x\ry\rz\nOPB-CHECKPOINT pass 1\nprogress\r"),
            (255, b""),
            (0, b"progress\rdone\nOPB-FINISHED\nOPB-BOOT-END 0\n"),
        ]
    )
    offsets = []

    def run(cmd, **kwargs):
        assert cmd[0] == "ssh" and not kwargs.get("text")
        offsets.append(cmd[-1].split()[2])
        code, stdout = next(replies)
        return gpu.subprocess.CompletedProcess(cmd, code, stdout, b"")

    def copy(src, dst, attempts):
        Path(dst).write_bytes(b"good" if attempts == 1 else b"partial")
        return attempts == 1

    monkeypatch.setattr(gpu.subprocess, "run", run)
    monkeypatch.setattr(t, "scp", copy)
    assert t.monitor()
    assert offsets == ["+1", "+3", "+3"]
    assert t.local_checkpoint.read_bytes() == b"good"
    dest = tmp_path / gpu.RESULTS
    assert t.fetch(dest) and dest.read_bytes() == b"good"
    assert not list(tmp_path.glob("*.part"))


def test_cloudrift_reconnects_to_fetch_and_only_releases_recorded_rental(tmp_path, monkeypatch):
    rental = "11111111-2222-3333-4444-555555555555"
    other = {"id": "another", "instance_name": "opb", "status": "Active"}
    ours = {**other, "id": rental}

    def answers(args, n):
        if args[0] == "instance-type":
            return "rtxpro6000-x NVIDIA RTX PRO 6000 1 1 200"
        if args[1] == "rent":
            return rental
        if args[1] == "inspect":
            return json.dumps({"host_address": "test", "port_mappings": [[22, 2222]]})
        if args[1] == "list":
            if n < 3:
                return 1, ""
            return json.dumps([ours, other] if n == 3 else [other])
        assert args[1] == "terminate" and args[-1] == rental
        return ""

    cli = FakeCli(answers)
    t = gpu.CloudRiftTarget("opb", {}, tmp_path / "log", 2, 0, 60, cli=cli, sleep=lambda s: None)
    t.acquire()
    assert json.loads(t.state.read_text())["id"] == rental
    assert json.loads(t.state.read_text())["ssh"] == ["test", 2222]
    t.reconnect_until = gpu.time.time() + 60
    downloads = iter([False, True])
    monkeypatch.setattr(t, "download", lambda dest: next(downloads))
    assert t.fetch(tmp_path / gpu.RESULTS)
    assert t.release(tries=2)
    assert not t.state.exists()
    assert ("instance", "terminate", "-y", rental) in cli.calls


def test_disk_guard_before_install():
    for free, code in [(94, 1), (95, 0)]:
        script = f'df() {{ echo header; echo "disk 0 0 {free * 1024**2}"; }}\nfail() {{ exit 1; }}\n'
        assert gpu.subprocess.run(["bash", "-c", script + gpu.DISK_CHECK]).returncode == code
    assert gpu.RIFT_BOOT_SH.index("__DISK_CHECK__") < gpu.RIFT_BOOT_SH.index("$APT update")


def test_boot_files_compile_and_carry_no_token(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_secret_value")
    monkeypatch.setattr(gpu, "BUNDLE", ("pyproject.toml",))
    args = gpu.argparse.Namespace(target="colab", name="opb-gpu-p200", config=gpu.DEFAULT_CONFIG, all=False,
                                  sample=200, max_passes=6, seed=None)  # fmt: skip
    files = gpu.build_boot_files(args, tmp_path / "colab", 76, 106)
    host_sh = files["host.sh"].read_text()
    assert "--name opb-gpu-p200" in host_sh and "--sample 200" in host_sh and "vllm==0.34.0" in host_sh
    assert "60 * 106.0" in files["boot"].read_text()
    args.target = "cloudrift"
    files = gpu.build_boot_files(args, tmp_path / "rift", 76, 106)
    assert "60 * 106" in files["boot"].read_text() and "nvidia-driver-595-open" in files["boot"].read_text()
    for f in [*(tmp_path / "colab").iterdir(), *(tmp_path / "rift").iterdir()]:
        assert b"hf_secret_value" not in f.read_bytes()


def test_stream_echoes_markers_and_enforces_the_wall_limit(tmp_path, capsys):
    ok = [sys.executable, "-c", "print('noise'); print('OPB-FINISHED write exit 0')"]
    assert gpu.stream(ok, tmp_path / "a.log", 30) is True
    assert "OPB-FINISHED" in capsys.readouterr().out and "noise" in (tmp_path / "a.log").read_text()
    slow = [sys.executable, "-c", "import time; print('OPB-BOOT up', flush=True); time.sleep(30)"]
    with pytest.raises(TimeoutError):
        gpu.stream(slow, tmp_path / "b.log", 1.0)
