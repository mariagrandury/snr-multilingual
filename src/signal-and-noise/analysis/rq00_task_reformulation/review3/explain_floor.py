"""Check (d): how much of the English-only floor and of the LLM-RF minus RF gain can passage overlap explain?

No item-level score of an English-only ladder run exists on a non-English Belebele task: the per-item store
(`rq08_subset_selection/build_per_item_store.py`) keeps the tasks a cell trains (rule 2), so an L1 cell has
`eng_Latn` only. Two proxies instead:

1. Per variant (58 non-English), the L1 run's margin and gain at each size (`floor_by_script.py`'s input) against
   the max-overlap heuristic's accuracy minus chance on the 30 judged items (`overlap.py`): Pearson r and the OLS
   slope, 95 % CI by bootstrap over variants. The heuristic is estimated on 30 items per variant (SE ~ 8 points),
   so r is attenuated.
2. Item level, on the stand-in model of `score_proxy.py` (when its scores exist): its margin and gain on all
   items, on the items whose gold option has the highest `lcs` overlap ("overlap-favoured") and on the rest,
   95 % CI by bootstrap over variants.

3. Contrast, not a floor: a run TRAINED on every variant (1.7B L50 deep, final checkpoint, per-item store) on
   the same split, to see whether trained runs gain on the overlap-favoured items too.

Writes review3/explain_floor_variants.csv, explain_floor_trained.csv and, with proxy scores, explain_floor_proxy_<model>.csv.

    python analysis/rq00_task_reformulation/review3/explain_floor.py [--model SmolLM2-135M]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from common import HERE, by_script
from floor_by_script import FLOOR


def variant_level() -> pd.DataFrame:
    h = pd.read_csv(HERE / "overlap_by_variant.csv")
    h = h.pivot_table(index="variant", columns="format", values="pick_lcs") * 100
    h = pd.DataFrame({"heur_llm": h["LLM-RF"] - 25, "heur_rf": h["RF"] - 25, "heur_gain": h["LLM-RF"] - h["RF"]})
    f = pd.read_csv(FLOOR)
    f = f[f["task"].str.match(r"^(rf|rfgm)_belebele_")]
    f = f.assign(format=f["task"].str.extract(r"^(rfgm|rf)_")[0],
                 variant=f["task"].str.replace(r"^(rfgm|rf)_belebele_", "", regex=True))
    w = f.pivot_table(index=["variant", "size"], columns="format", values="mean_score") * 100
    w = pd.DataFrame({"floor_llm": w["rfgm"] - 25, "floor_rf": w["rf"] - 25, "floor_gain": w["rfgm"] - w["rf"]})
    d = w.reset_index().merge(h.reset_index(), on="variant").query("variant != 'eng_Latn'").dropna()
    rng = np.random.default_rng(0)
    rows = []
    for size, g in d.groupby("size"):
        for y, x in [("floor_llm", "heur_llm"), ("floor_rf", "heur_rf"), ("floor_gain", "heur_gain")]:
            def stats(gg):
                return np.corrcoef(gg[x], gg[y])[0, 1], np.polyfit(gg[x], gg[y], 1)[0]
            r, b = stats(g)
            draws = np.array([stats(g.iloc[rng.integers(0, len(g), len(g))]) for _ in range(1000)])
            (rlo, blo), (rhi, bhi) = np.nanpercentile(draws, [2.5, 97.5], axis=0)
            rows.append({"size": size, "y": y, "x": x, "n_variants": len(g), "y_mean": g[y].mean(), "x_mean": g[x].mean(),
                         "r": r, "r_lo": rlo, "r_hi": rhi, "slope": b, "slope_lo": blo, "slope_hi": bhi})
    return pd.DataFrame(rows)


def favoured() -> pd.DataFrame:
    """Per judged item: is the LLM-RF gold option the unique max-`lcs` option ("overlap-favoured")?"""
    o = pd.read_csv(HERE / "overlap_items.csv")
    o = o[o["format"] == "LLM-RF"]
    return o.groupby(["variant", "id"]).apply(lambda g: g.loc[g["gold"], "lcs"].iloc[0] == g["lcs"].max() and
                                              (g["lcs"] == g["lcs"].max()).sum() == 1).rename("favoured").reset_index()


def trained_level(model: str = "lm-1.7B-L50-deep-seed1904") -> pd.DataFrame:
    """A run trained on every Belebele language (L50 covers all 59 variants): its final-checkpoint acc_norm on the
    judged items, from the per-item store. RF's `doc_id` is the Belebele row (= the judged `id`); LLM-RF's is the
    row of the production JSONL, which dropped a few items, so it is the largest doc_id <= id whose gold byte
    count matches (`bytes_gold`, as `../llm_judge/da_without_flagged.py` checks)."""
    from analysis.rq08_subset_selection.build_per_item_store import STORE
    from common import items
    d = items().merge(favoured(), on=["variant", "id"])
    rows = []
    for fmt, fam, opt in [("RF", "rf_belebele", "a_options"), ("LLM-RF", "rfgm_belebele", "b_options")]:
        s = pd.read_parquet(STORE / "predictivity_schemes" / f"{fam}.parquet", filters=[("model", "==", model)])
        s = s[s["step"] == s["step"].max()].assign(variant=lambda x: x["task"].str.removeprefix(fam + "_"))
        for _, x in d.iterrows():
            g = s[(s["variant"] == x["variant"]) & (s["doc_id"] <= x["id"]) & (s["doc_id"] >= x["id"] - 20)]
            g = g[g["bytes_gold"] == len((" " + x[opt][x["gold"]]).encode())]
            if len(g):
                rows.append({"variant": x["variant"], "script": x["script"], "id": x["id"], "favoured": x["favoured"],
                             "format": fmt, "acc_norm": g.sort_values("doc_id")["acc_norm"].iloc[-1]})
    t = pd.DataFrame(rows)
    w = t.pivot_table(index=["variant", "script", "id", "favoured"], columns="format", values="acc_norm").dropna().reset_index()
    w = w.assign(margin_llm=(w["LLM-RF"] - .25) * 100, margin_rf=(w["RF"] - .25) * 100, gain=(w["LLM-RF"] - w["RF"]) * 100)
    out = pd.concat([by_script(sel, ["margin_llm", "margin_rf", "gain"]).assign(items=name) for name, sel in
                     [("all items", w), ("overlap-favoured", w[w["favoured"]]), ("other items", w[~w["favoured"]])]])
    out = out[out["group"] == "non-English"].assign(model=model)
    out.to_csv(HERE / "explain_floor_trained.csv", index=False)
    return out


def proxy_level(tag: str) -> pd.DataFrame | None:
    p = HERE / f"proxy_scores_{tag}.csv"
    if not p.exists():
        return None
    s = pd.read_csv(p)
    s = s.merge(favoured(), on=["variant", "id"]).assign(margin=lambda x: (x["acc_norm"] - 0.25) * 100)
    w = s.pivot_table(index=["variant", "script", "id", "context", "favoured"], columns="format", values="acc_norm").reset_index()
    w["gain"] = (w["LLM-RF"] - w["RF"]) * 100
    parts = []
    for name, sel in [("all items", s), ("overlap-favoured", s[s["favoured"]]), ("other items", s[~s["favoured"]])]:
        parts.append(by_script(sel, ["margin"], ["format", "context"]).assign(items=name))
    for name, sel in [("all items", w), ("overlap-favoured", w[w["favoured"]]), ("other items", w[~w["favoured"]])]:
        parts.append(by_script(sel, ["gain"], ["context"]).assign(items=name, format="LLM-RF minus RF"))
    out = pd.concat(parts)
    out = out[out["group"] == "non-English"]
    out = out.assign(share_items_favoured=s.drop_duplicates(["variant", "id"])["favoured"].mean())
    out.to_csv(HERE / f"explain_floor_proxy_{tag}.csv", index=False)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="SmolLM2-135M")
    a = ap.parse_args()
    v = variant_level()
    v.to_csv(HERE / "explain_floor_variants.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 300)
    print(v.round(3).to_string(index=False))
    print(trained_level().round(2).to_string(index=False))
    p = proxy_level(a.model)
    if p is not None:
        print(p[p["context"].isin(["passage", "none", "other"])].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
