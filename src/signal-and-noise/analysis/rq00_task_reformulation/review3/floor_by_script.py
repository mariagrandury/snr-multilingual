"""Check (c): the English-only floor of Belebele RF and LLM-RF, by script and language family.

Reads `../pretraining/predictivity/review2/reformulation_no_exposure_floor.csv` (written by
`../review2_reformulation_check.py`: the deep L1 seed-1904 run of each size, one run per size, scored on every
non-English task; rule 2 exception, as there). Per size and format, the run's margin over chance (points), the
paired LLM-RF minus RF score on the same variant, on the 58 non-English variants both formats have, by script
group (common.script_group) and by language family. 95 % CIs: bootstrap over variants (1,000 draws); the CI says
nothing about run-to-run variation (one run per size).

Writes review3/floor_by_script.csv.

    python analysis/rq00_task_reformulation/review3/floor_by_script.py
"""
from __future__ import annotations

import pandas as pd

from common import HERE, boot_mean, script_group

FLOOR = HERE.parent / "pretraining" / "predictivity" / "review2" / "reformulation_no_exposure_floor.csv"
FAMILY = {  # ISO 639-3 -> family (branch for Indo-European)
    **dict.fromkeys(["cat", "fra", "ita", "por", "ron", "spa"], "IE Romance"),
    **dict.fromkeys(["dan", "deu", "nld", "nob", "swe"], "IE Germanic"),
    **dict.fromkeys(["bul", "ces", "hrv", "pol", "rus", "slk", "slv", "srp", "ukr"], "IE Slavic"),
    **dict.fromkeys(["lit", "lvs"], "IE Baltic"),
    **dict.fromkeys(["ben", "hin", "mar", "npi", "urd"], "IE Indo-Aryan"),
    **dict.fromkeys(["als", "ell", "pes"], "IE other"),
    **dict.fromkeys(["apc", "arb", "ars", "ary", "arz", "heb"], "Semitic"),
    **dict.fromkeys(["azj", "kaz", "tur"], "Turkic"),
    **dict.fromkeys(["est", "fin", "hun"], "Uralic"),
    **dict.fromkeys(["mal", "tam"], "Dravidian"),
    **dict.fromkeys(["zho", "jpn", "kor", "tha", "vie", "ind", "zsm", "kat", "eus"], "East/SE Asian and isolates"),
}


def main():
    f = pd.read_csv(FLOOR)
    f = f[f["task"].str.match(r"^(rf|rfgm)_belebele_")].copy()
    f["format"] = f["task"].str.extract(r"^(rfgm|rf)_")[0].map({"rf": "RF", "rfgm": "LLM-RF"})
    f["variant"] = f["task"].str.replace(r"^(rfgm|rf)_belebele_", "", regex=True)
    f = f[f["variant"] != "eng_Latn"]
    w = f.pivot_table(index=["variant", "size"], columns="format", values="mean_score").dropna() * 100
    chance = 25.0
    w = w.assign(margin_rf=w["RF"] - chance, margin_llm=w["LLM-RF"] - chance, gain=w["LLM-RF"] - w["RF"]).reset_index()
    w["script"] = w["variant"].map(script_group)
    w["family"] = w["variant"].str[:3].map(FAMILY)
    rows = []
    for size, g in w.groupby("size"):
        for key, name in [(None, "all non-English")] + [("script", None), ("family", None)]:
            for grp, gg in ([(name, g)] if key is None else g.groupby(key)):
                for c in ("margin_llm", "margin_rf", "gain"):
                    rows.append({"size": size, "split": key or "all", "group": grp, "quantity": c} | boot_mean(gg, c))
    out = pd.DataFrame(rows)
    out.to_csv(HERE / "floor_by_script.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 500)
    print(out[out["size"] == "1.7B"].round(2).to_string(index=False))
    print(out[(out["split"] != "family")].pivot_table(index=["split", "group", "quantity"], columns="size", values="est").round(2))


if __name__ == "__main__":
    main()
