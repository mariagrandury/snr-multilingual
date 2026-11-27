"""Does dropping the rewrites the LLM judge flags change decision accuracy?

The flagged items are the production rewrites the judge scored 0 (`prod_results.json`). Their harness `doc_id` is
the row of `rf-data/rfgm/<task>.jsonl` (the file the evaluation read, rows in file order), found here by the source
`id`, and checked against the per-item store's `bytes_gold` (UTF-8 bytes of the gold continuation, with its leading
space). Per `rfgm_` task and final seed-1904 run, the task score (its `accuracy_metric`) is recomputed without the
flagged rows. DA-size is then the share of configuration pairs (families present at the proxy and at 1.7B, all pairs)
the proxy orders like 1.7B (a tie on either side is a miss), pooled over tasks per proxy size, with and without the
flagged rows, on the same decisions. Only 30 rewrites per task were judged, so this drops the flagged items of the
sample (at most a few per task), not every defective item.

    python da_without_flagged.py --src <rf-data/rfgm>     # writes flagged_items.csv and da_without_flagged.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parents[4] / "src")]

from analysis.rq08_subset_selection.build_per_item_store import STORE, readable_parts  # noqa: E402
from analysis.utils import TARGET_SIZE  # noqa: E402
from evals.scripts.utils.configs import accuracy_metric  # noqa: E402
from pretrain.pretrain_progress import NAME_RE  # noqa: E402


def flagged(src: Path) -> pd.DataFrame:
    rows = []
    for x in json.load(open(HERE / "prod_results.json")):
        if x["score"] != 0:
            continue
        ids = [json.loads(l)["id"] for l in open(src / f"{x['task']}.jsonl")]
        rows.append({"task": "rfgm_" + x["task"], "id": x["id"], "doc_id": ids.index(x["id"]), "gold": x["b_options"][x["gold"]],
                     **{k: x[k] for k in ("missing_info", "option_reference", "broken_form", "changed_content", "reason")}})
    return pd.DataFrame(rows)


def da(acc: pd.DataFrame) -> pd.DataFrame:
    """acc: task, family, size, score -> pooled DA per proxy size (all pairs, ties a miss)."""
    out = []
    for (task, size), g in acc[acc["size"] != TARGET_SIZE].groupby(["task", "size"]):
        ref = acc[(acc["task"] == task) & (acc["size"] == TARGET_SIZE)].set_index("family")["score"]
        p = g.set_index("family")["score"]
        fams = sorted(set(p.index) & set(ref.index))
        for a, b in combinations(fams, 2):
            out.append({"task": task, "size": size, "agree": np.sign(p[a] - p[b]) * np.sign(ref[a] - ref[b]) > 0})
    return pd.DataFrame(out)


def main(src: Path) -> None:
    f = flagged(src)
    f.to_csv(HERE / "flagged_items.csv", index=False)
    rows = []
    for fam in ("belebele", "include_base_44"):
        d = pq.read_table(readable_parts(STORE / "predictivity_schemes" / f"rfgm_{fam}.parquet"),
                          columns=["model", "task", "doc_id", "acc", "acc_norm", "bytes_gold"]).to_pandas()
        d = d[d["model"].str.endswith("seed1904")]
        m = d["model"].str.extract(NAME_RE)
        d = d.assign(size=m["size"].to_numpy(), family=d["model"].str.replace(r"^lm-[^-]+-", "", regex=True).str.replace(r"-b\d+-", "-", regex=True))
        d["score"] = [r[accuracy_metric(t)] for t, r in zip(d["task"], d[["acc", "acc_norm"]].to_dict("records"))]
        chk = d.drop_duplicates(["task", "doc_id"]).merge(f, on=["task", "doc_id"])
        bad = (chk["bytes_gold"] != chk["gold"].map(lambda s: len((" " + s).encode()))).sum()
        print(f"{fam}: {len(chk)} flagged rows found in the store, {bad} with a gold byte count that does not match")
        drop = d.set_index(["task", "doc_id"]).index.isin(f.set_index(["task", "doc_id"]).index)
        for label, x in (("all items", d), ("without flagged", d[~drop])):
            acc = x.groupby(["task", "family", "size"], observed=True)["score"].mean().rename("score").reset_index()
            rows.append(da(acc).assign(items=label, benchmark=fam))
    r = pd.concat(rows)
    t = r.pivot_table(index=["benchmark", "size"], columns="items", values="agree", aggfunc="mean")
    t["difference"] = t["without flagged"] - t["all items"]
    t["n_decisions"] = r[r["items"] == "all items"].groupby(["benchmark", "size"]).size()
    t.reset_index().to_csv(HERE / "da_without_flagged.csv", index=False)
    print(t.round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="a copy of rf-data/rfgm (the production JSONLs)")
    main(ap.parse_args().src)
