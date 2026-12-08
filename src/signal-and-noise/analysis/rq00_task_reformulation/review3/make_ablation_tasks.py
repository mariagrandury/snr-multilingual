"""Check (b) on a ladder run: the passage-ablation twins of LLM-RF Belebele, for the cluster (NOT run from here).

From the production JSONLs (`rf-data/rfgm/belebele_<variant>.jsonl`, capstor), writes two twins per variant,
same rows, same `choices` and `gold` (so lm-eval's doc_id stays the production row):

- `rfgmnp_belebele_<variant>`: no passage, `text` = the stem alone;
- `rfgmsp_belebele_<variant>`: another item's passage, `text` = the passage of the first row at least `--shift`
  rows down (cyclic, same language) whose passage differs from this row's (Belebele asks up to two questions per
  passage, often on adjacent rows) + newline + this item's stem.

plus one YAML per twin under `--yaml-dir`, a copy of the `rfgm_` YAML with the task name and data file swapped.
The JSONLs carry the gold labels: write them next to the production files, never to a published place.

    python make_ablation_tasks.py --src <rf-data/rfgm> --out <rf-data/rfgm_ablation> --yaml-dir <tasks dir>
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

TASKS = Path(__file__).resolve().parents[5] / "src" / "evals" / "tasks" / "rfgm" / "belebele"


def other_context(rows: list[dict], i: int, shift: int) -> str:
    """The passage of the first row `shift` or more rows after row i (cyclic) that is not row i's passage."""
    j = (i + shift) % len(rows)
    while rows[j]["context"] == rows[i]["context"]:
        j = (j + 1) % len(rows)
    return rows[j]["context"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--yaml-dir", type=Path, required=True)
    ap.add_argument("--shift", type=int, default=1)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    a.yaml_dir.mkdir(parents=True, exist_ok=True)
    for f in sorted(a.src.glob("belebele_*.jsonl")):
        rows = [json.loads(l) for l in open(f)]
        variant = f.stem.removeprefix("belebele_")
        twins = {"rfgmnp": [r | {"text": r["stem"]} for r in rows],
                 "rfgmsp": [r | {"text": other_context(rows, i, a.shift) + "\n" + r["stem"]} for i, r in enumerate(rows)]}
        yaml = (TASKS / f"rfgm_belebele_{variant}.yaml").read_text()
        for pre, rs in twins.items():
            data = a.out / f"{pre}_{f.name}"
            data.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs))
            (a.yaml_dir / f"{pre}_belebele_{variant}.yaml").write_text(re.sub(
                r"(\n\s+test: ).*", rf"\g<1>{data}", yaml.replace(f"rfgm_belebele_{variant}", f"{pre}_belebele_{variant}")))


if __name__ == "__main__":
    main()
