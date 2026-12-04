"""serve/run_opb_gpu.py without a GPU or a cloud CLI: the dry run, the launch guard, the teardown on every exit
path, the release loops of both targets, the runner split and the answers that go back to the Mac."""

from __future__ import annotations

import json
import os
import signal
import sys
import tarfile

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
    assert gpu.ColabTarget("opb", ["A100"], {}, tmp_path / "log", 15, 60, cli=never, sleep=lambda s: None).release(
        tries=4
    ) is False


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


def test_host_workers_from_cpus_and_ram():
    assert gpu.host_workers(cpus=16, avail_gb=72) == 15
    assert gpu.host_workers(cpus=12, avail_gb=40) == 6
    assert gpu.host_workers(cpus=2, avail_gb=4) == 1


def test_estimate_uses_the_pilot_rates():
    e = gpu.estimate(200, 49, "RTX PRO 6000")
    assert e["calls"] == {"chandra-ocr-2/ocr-layout": 200, "ocria-1/page": 200, "pp-doclayout-v3/detect": 199,
                          "heron/detect": 49, "ocria-1/attention": 49, "qwen3.8": 61}  # fmt: skip
    assert e["deferred_qwen"] == 0 and e["cu"] == 0 and 1.0 < e["usd"] < 2.5
    a100 = gpu.estimate(2937, 686, "A100")
    assert a100["deferred_qwen"] == 898 and a100["usd"] == 0 and a100["tail_usd"] > 0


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
