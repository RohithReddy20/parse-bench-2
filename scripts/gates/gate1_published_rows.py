"""Rows for the Gate 1 scorer from the published MinerU2.5-Pro-2605 outputs already on disk (no GPU).

    uv run python scripts/gates/gate1_published_rows.py
    uv run python scripts/gates/gate1_score_local.py --model mineru25_pro --rows <printed path>

Reads `~/.cache/docparse-v2/published/main/mineru2605pro_vllm/<subset>.jsonl` one line at a time and keeps only
the Gate 1 pages of the manifest. Every kept id is checked against the dev fold; lines of other pages are
skipped on their id alone and their text is never looked at.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import DATA, assert_dev  # noqa: E402

SOURCE = DATA / "published" / "main" / "mineru2605pro_vllm"
OUT = DATA / "runs" / "gates" / "gate1" / "published" / "mineru25_pro.jsonl"
MANIFEST = Path(__file__).resolve().parent / "gate1_manifest.json"
ID_RE = re.compile(r'"example_id":\s*"([^"]+)"')


def main() -> int:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    model = next(m for m in manifest["models"] if m["key"] == "mineru25_pro")
    want = {assert_dev(p["id"]) for p in manifest["pages"] if set(model["slices"]) & set(p["slices"])}
    found: dict[str, str] = {}
    for subset in sorted({e.split("/", 1)[0] for e in want}):
        with (SOURCE / f"{subset}.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                m = ID_RE.search(line)
                if not m:
                    continue
                eid = m.group(1) if "/" in m.group(1) else f"{subset}/{m.group(1)}"
                if eid not in want:
                    continue
                row = json.loads(line)
                found[eid] = (row.get("output") or {}).get("markdown") or ""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as fh:
        for eid in sorted(found):
            fh.write(json.dumps({"id": eid, "part": 0, "ok": True, "markdown": found[eid]}, ensure_ascii=False) + "\n")
    missing = sorted(want - set(found))
    empty = sum(1 for v in found.values() if not v.strip())
    print(f"{len(found)} of {len(want)} pages found ({empty} with empty Markdown); missing: {missing[:5]}")
    print(OUT)
    return 0 if not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
