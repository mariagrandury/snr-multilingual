"""ARR review (plan section F): does the LLM rewrite (LLM-RF, `rfgm_`) degrade items in some languages more than others?

RF (`rf_`) keeps the question and the options verbatim and only drops the letters, so it is the meaning-preserving
reference: an LLM-RF item that kept its meaning should be about as hard, relative to the other items, as its RF twin.

Result (2026-11-25 run). No language-specific degradation in Belebele on checks 1 and 3 (57 gated, aligned languages,
median ceiling-corrected agreement 0.73, excess flips 2.7 %; the jpn/kor/tur alignments are validated by ll/byte and
agree normally, 0.72-0.80). Check 2 on the 33 parallel languages is within 2.5 SE except tha_Thai (-4.1 SE, checks 1
and 3 normal); azj_Latn is next (-2.4 SE). INCLUDE: 19 of 21 gated, aligned languages pass (median 0.83, excess flips
2.0 %); azerbaijani is an outlier on agreement (0.55, z 5.16) and answer-key flips (6.0 %, z 4.50) with its alignment
verified by ll/byte (0.67 against at most 0.09 shifted), likely a heavier rewrite, consistent with azj_Latn; arabic
is borderline (z 2.98). After Holm (one-sided, normal approximation of the robust z): tha_Thai (check 2, p_holm
0.0007 on its SE), azerbaijani (agreement 3e-6, flips 7e-5) and arabic agreement (0.028) remain; azj_Latn only on
its robust z (0.047), not on its SE (0.26). INCLUDE japanese and malayalam cannot be aligned locally (korean and nepali only partly).

Population. The per-item store `rq08_subset_selection/per_item_store/predictivity_schemes` (final checkpoints,
seed 1904, 90M-1.7B, each task read only on the runs that train its language, rule 2), families `rf_belebele` /
`rfgm_belebele` (59 tasks) and `rf_include_base_44` / `rfgm_include_base_44` (36 tasks). Item difficulty is the mean
per-item `acc_norm` (the twins' tasks.json metric, `accuracy_metric`) over the STRONG runs (1B and 1.7B) that score
both twins: the strongest runs, though still near chance (mean acc_norm 0.25-0.49 per language against 0.25), so
difficulty partly reflects surface preferences (length, frequency) that any rewrite changes, and the checks can show
no language-specific degradation, not that meaning is preserved. The reliability ceiling below absorbs the fact that
this is only 8 runs in the least-trained languages. Medians are reported on every task and on the tasks above chance
in both twins at 1B AND 1.7B (rule 1, the `predictivity` gate mask), the two sizes difficulty pools: some tasks
(Bengali, Persian, Serbian INCLUDE) pass at 1.7B only.

Alignment (checked, not assumed). The harness `doc_id` is positional. RF keeps every row (Belebele 900) or the rows
with all options (INCLUDE). The LLM-RF JSONL was written by `rewrite_items_gemini.py online`: rows in input order
minus the rejected rewrites, with the rows recovered by `--retry-rejects` APPENDED at the end (only the batch
`fetch --retry` re-sorts). So LLM-RF `doc_id` k drifts from RF's after the first reject, and the last rows are out
of order; equal counts do not mean aligned. The store does not keep the source id, so the alignment is inferred
from the gold answer's byte length (`bytes_gold`), a model-independent signature (the rewrite mostly keeps the gold
option, lower-cased, a period added): a monotone dynamic-programming alignment of the first n_rfgm - E LLM-RF rows
into RF, E = 0..MAX_TAIL tail rows treated as retries; the retries are in input order too, so a second monotone
alignment places the E tail rows on the drop positions the first one left, and E is chosen by the mean |log byte
ratio| over every row after that placement + TAIL_PENALTY * E. The alignment is `located` when its byte cost is at
most ALIGN_UNCERTAIN times the cost of the same alignment shifted by one row. Where the bytes cannot tell neighbours
apart, a byte-independent check decides: the Spearman of each item's gold log-likelihood per byte (mean over every
run) between RF and LLM-RF at the alignment must beat every shift of 1-3 rows by LL_MIN_GAP over all rows, and lose
to a shift in at most LL_MAX_BEATEN of the WINDOW-row windows (`validated`); otherwise the alignment is `uncertain`,
reported, kept, and left out of the "alignment not uncertain" populations. The ll/byte check is partly model-based
(an item's log-likelihood correlates with its acc_norm), so it validates positions, not the agreement it feeds. The alignment is checked on the local
pilot items (`pilot_*.jsonl`, source id, gold and rewrite known): RF `doc_id` = source id where RF bytes_gold equals
the original gold option's bytes, and an LLM-RF row in the feasible window [id - skips, id] whose bytes match the
pilot rewrite's gold uniquely is compared with the inferred position (`_pilot_validation.csv`). That check is
partly circular, since it reads the same byte signal the alignment uses (and the pilot rewrite is not always the
deployed one); only the source id is independent. The exact mapping needs the JSONL `id` field of
rf-data/rfgm/<task>.jsonl on capstor, which is not local.

Checks.
  1 agreement  per language: Spearman rho of RF vs LLM-RF item difficulty on the same item, and the same against its
               ceiling: the strong runs are split in random halves A/B (SPLITS times); ceiling-corrected rho =
               mean(rho(RF_A, LLM_B), rho(RF_B, LLM_A)) / sqrt(rho(RF_A, RF_B) rho(LLM_A, LLM_B)). The cross terms use
               disjoint runs, so 1 means "the rewrite moves item difficulty no more than re-drawing the runs does".
  2 cross-lingual (Belebele, parallel) per language and twin: Spearman rho of item difficulty against the item's mean
               over the other languages, disattenuated by the language's own split-half (Spearman-Brown) reliability.
               A rewrite that changed meaning in a language lowers its LLM-RF value against its RF value. A language
               is used only when its item order matches English, decided without any model: Spearman of RF gold
               byte length with English's by doc_id >= PARALLEL_BYTES (Persian, for one, is in another order, as
               the pilot shows), 33 of 59 languages. Beside its robust z, each language's LLM-RF minus RF difference
               is given in units of its item-bootstrap SE (BOOT resamples of the items).
  3 answer key per language: items the strong runs answer right in RF (share >= HI) and wrong in LLM-RF (share <=
               LO), the reverse, and a strict version that also needs the mean raw log-likelihood margin positive in
               RF and negative in LLM-RF. The raw rate is an upper bound on rewrites that changed the answer; its
               noise floor is the same rule between two halves of the runs within RF (RF_A vs RF_B) against across
               twins (RF_A vs LLM_B), and the excess is the estimate set against the manual review's 5-7 %. A flip
               is visible only on an item RF's runs get right, so each rate is also given per RF-confident item
               (`_given_rf_confident`, the excess over the half-run confident share so numerator and denominator
               are on the same halves): the bound on the defect rate if defects do not depend on RF difficulty. The
               floor is near 0 in both families (median 0.05 % of items, at most 2.4 %), so the excess is close to
               the raw half-run rate.
  4 INCLUDE    checks 1 and 3 (INCLUDE is not parallel across languages, so no check 2).
Medians over languages carry a 95 % bootstrap interval (languages resampled, `median_band`). Per language, the
ceiling-corrected rho and the excess flip rate carry a 95 % item-bootstrap interval (`item_band`: ITEM_BOOT item
resamples with the first ITEM_SPLITS run halves held fixed, on the items both twins score), the cross-lingual
difference its item-bootstrap SE; the figure draws them as bars.
Multiple comparisons: one test per language and check, so each flag also carries a one-sided p in the bad direction
(normal approximation of the robust z; of `xl_diff_over_se` for check 2) and its Holm adjustment over the languages
of its family and check in the headline population (`p_holm_<check>`, `holm_<check>` in the summary): a language is
"flagged" only where p_holm < 0.05.
Outlier languages: robust z (median, 1.4826 MAD) computed within each summary population, flagged at |z| >= 3 in
the bad direction (low agreement, high excess flips), borderline from 2.5. The by-language table carries the z of
the headline population (gated at 1B and 1.7B, alignment not uncertain); `_flipped_items.csv` lists every flipped
item (RF doc_id, LLM-RF row, share right and mean margin and gold log-likelihood in both twins) for manual reading.

Outputs, in pretraining/predictivity/review/:
  reformulation_consistency_alignment.csv    per task: items per twin, tail rows left out, located drops, costs
  reformulation_consistency_pilot_validation.csv  per pilot item: RF id check, LLM-RF byte match, inferred position
  reformulation_consistency_summary.csv      per family and population (all / alignment ok / gated): medians, flags
  reformulation_consistency_flipped_items.csv  per flipped item (right in RF, wrong in LLM-RF), every language
  reformulation_consistency.png / .csv       the figure and its table: per family and language, runs, items, gates,
                                             checks 1-3, headline z

    cd src/signal-and-noise && OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 \\
        python analysis/rq00_task_reformulation/review_reformulation_consistency.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

_REPO = Path(__file__).resolve().parents[2]
_SRC = Path(__file__).resolve().parents[3]
for p in (_REPO, _SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import matplotlib.pyplot as plt  # noqa: E402

from analysis import style as S  # noqa: E402
from analysis.rq00_gate_and_curves.above_random import load_mask  # noqa: E402
from analysis.rq08_subset_selection.build_per_item_store import STORE, readable_parts  # noqa: E402
from analysis.utils import TARGET_SIZE  # noqa: E402
from evals.scripts.utils.configs import accuracy_metric  # noqa: E402
from pretrain.pretrain_progress import NAME_RE  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "pretraining" / "predictivity" / "review"
STORE_DIR = STORE / "predictivity_schemes"
FAMILIES = {"belebele": True, "include_base_44": False}      # family -> parallel across languages
STRONG = ("1B", "1.7B")
SPLITS = 50
HI, LO = 0.75, 0.25
ALIGN_UNCERTAIN = 0.5                                      # aligned byte cost / cost shifted by one row
MAX_TAIL, TAIL_PENALTY = 15, 0.01
WINDOW, SHIFTS = 40, (-3, -2, -1, 1, 2, 3)                 # the ll/byte check of an alignment
LL_MIN_GAP, LL_MAX_BEATEN = 0.2, 0.1                       # validated: aligned rho - best shift, share of windows beaten                          # LLM-RF tail rows that may be appended retries
PARALLEL_BYTES = 0.8                                       # Belebele item order = English's (gold byte-length Spearman)
BOOT = 200
GATE_SIZES = ("1B", TARGET_SIZE)
MANUAL = (0.05, 0.07)                                      # the manual review's defect estimate
RNG = np.random.default_rng(1904)
ITEM_BOOT, ITEM_SPLITS = 200, 10                           # item_band: item resamples x fixed run halves


def load(fam: str) -> tuple[dict[str, pd.DataFrame], pd.Series]:
    """task -> its strong runs' rows (doc_id, model, metric, margin, ll_gold, bytes_gold), and per (task, doc_id) the
    gold log-likelihood per byte averaged over every run (the alignment's model-based check)."""
    d = pq.read_table(readable_parts(STORE_DIR / f"{fam}.parquet"),
                      columns=["model", "task", "doc_id", "acc", "acc_norm", "margin", "ll_gold", "bytes_gold"]).to_pandas()
    llb = (d["ll_gold"] / d["bytes_gold"]).groupby([d["task"], d["doc_id"]], observed=True).mean()
    d = d[d["model"].str.extract(NAME_RE)["size"].isin(STRONG).to_numpy()]
    return {t: g.rename(columns={accuracy_metric(t): "correct"}) for t, g in d.groupby("task", observed=True)}, llb


def monotone(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]:
    """Positions in `a` (RF bytes) of the items of `b` (LLM-RF bytes), monotone, len(a) - len(b) skips."""
    n, K = len(b), len(a) - len(b)
    cost = lambda i, j: min(abs(np.log(b[i] / a[j])), 1.0)          # noqa: E731
    dp, back = np.full((n + 1, K + 1), np.inf), np.zeros((n + 1, K + 1), bool)
    dp[0, 0] = 0
    for i in range(n + 1):
        for k in range(K + 1):
            if k and dp[i, k - 1] < dp[i, k]:
                dp[i, k], back[i, k] = dp[i, k - 1], True
            if i < n and dp[i, k] + cost(i, i + k) < dp[i + 1, k]:
                dp[i + 1, k] = dp[i, k] + cost(i, i + k)
    pos, i, k = np.empty(n, int), n, K
    while i or k:
        if back[i, k]:
            k -= 1
        else:
            i -= 1
            pos[i] = i + k
    return pos, dp[n, K] / n


def byte_cost(b: np.ndarray, a: np.ndarray) -> float:
    return float(np.mean(np.minimum(np.abs(np.log(b / a)), 1.0)))


def place_tail(a: np.ndarray, b: np.ndarray, E: int) -> np.ndarray:
    """`monotone` on all but the last E rows of `b`; the E appended retries are source rows in input order, so a
    second monotone alignment puts them on the drops the first one left."""
    pos = monotone(a, b[:len(b) - E])[0]
    if not E:
        return pos
    drops = np.setdiff1d(np.arange(len(a)), pos)
    return np.r_[pos, drops[monotone(a[drops], b[-E:])[0]]]


def align(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float, int]:
    """E by the byte cost over every row after the tail is placed, + TAIL_PENALTY * E."""
    return min(((pos, byte_cost(b, a[pos]), E) for E in range(MAX_TAIL + 1) for pos in [place_tail(a, b, E)]),
               key=lambda x: x[1] + TAIL_PENALTY * x[2])


def ll_check(lr: np.ndarray, lg: np.ndarray, pos: np.ndarray) -> dict:
    """Byte-independent check of an alignment: Spearman of the item's gold log-likelihood per byte (all runs) in RF
    and LLM-RF at the alignment and shifted by 1-3 rows, over all rows and in WINDOW-row windows."""
    at = lambda s, sl=slice(None): rho(lr[np.clip(pos[sl] + s, 0, len(lr) - 1)], lg[sl])   # noqa: E731
    wins = [slice(i, i + WINDOW) for i in range(0, len(lg) - WINDOW + 1, WINDOW // 2)]
    beaten = sum(max(at(s, w) for s in SHIFTS) > at(0, w) for w in wins)
    return {"ll_rho_aligned": at(0), "ll_rho_best_shift": max(at(s) for s in SHIFTS),
            "ll_windows": len(wins), "ll_windows_beaten": beaten}


def matrices(rf: pd.DataFrame, gm: pd.DataFrame, task: str, llb: pd.Series) -> tuple[dict, dict, tuple]:
    """Item x run matrices of both twins on RF's item positions, over the runs that score both."""
    a = rf.groupby("doc_id")["bytes_gold"].first().sort_index()
    b = gm.groupby("doc_id")["bytes_gold"].first().sort_index()
    A, B = a.to_numpy(), b.to_numpy()
    pos, c, E = align(A, B)
    ll = ll_check(llb["rf_" + task.removeprefix("rfgm_")].reindex(a.index).to_numpy(),
                  llb[task].reindex(b.index).to_numpy(), pos)
    ll_ok = (ll["ll_rho_aligned"] - ll["ll_rho_best_shift"] >= LL_MIN_GAP
             and ll["ll_windows_beaten"] <= LL_MAX_BEATEN * ll["ll_windows"])
    drops = sorted(set(range(len(a))) - set(pos))
    shifted = min(byte_cost(B, A[np.clip(pos + s, 0, len(A) - 1)]) for s in (-1, 1))
    identity = not drops and np.array_equal(pos, np.arange(len(B)))
    al = {"task": task, "n_rf": len(a), "n_rfgm": len(b), "tail_retries": E, "drops": " ".join(map(str, drops)),
          "align_cost": c, "tail_cost": byte_cost(B[len(B) - E:], A[pos[len(B) - E:]]) if E else np.nan,
          "shifted_cost": shifted, "identity_cost": byte_cost(B[:len(A)], A[:len(B)]),
          **ll, "alignment": "identity" if identity else "located" if c <= ALIGN_UNCERTAIN * shifted
          else "validated" if ll_ok else "uncertain"}
    runs = sorted(set(rf["model"]) & set(gm["model"]))
    gm = gm.assign(doc_id=gm["doc_id"].map(dict(zip(b.index, a.index[pos]))))
    m = {k: {tw: x.pivot(index="doc_id", columns="model", values=k).reindex(index=a.index, columns=runs)
             for tw, x in (("rf", rf), ("gm", gm))} for k in ("correct", "margin", "ll_gold")}
    return al, m, (A, B, pos, E)


def rho(x, y) -> float:
    return pd.Series(x).corr(pd.Series(y), method="spearman")


def halves(cols: list[str]) -> list[tuple[list, list]]:
    out = []
    for _ in range(SPLITS):
        p = RNG.permutation(cols)
        out.append((list(p[: len(p) // 2]), list(p[len(p) // 2:])))
    return out


def item_band(rf: pd.DataFrame, gm: pd.DataFrame, splits: list) -> dict:
    """95 % item-bootstrap intervals of the ceiling-corrected rho and the excess flip rate: the items both twins
    score resampled ITEM_BOOT times (its own generator, so RNG's draws are unchanged), the first ITEM_SPLITS run
    halves of `per_language` held fixed, the ratio of the split means as in the point estimate."""
    from scipy.stats import rankdata
    idx = np.random.default_rng(0).integers(0, len(rf), (ITEM_BOOT, len(rf)))

    def r(x, y):                                    # row-wise Spearman of x[idx] and y[idx]
        a, b = rankdata(x[idx], axis=1), rankdata(y[idx], axis=1)
        a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))
    rel_rf = rel_gm = cross = floor = across = 0
    for A, B in splits[:ITEM_SPLITS]:
        ra, rb, ga, gb = (x[c].mean(1).to_numpy() for x, c in ((rf, A), (rf, B), (gm, A), (gm, B)))
        rel_rf, rel_gm = rel_rf + r(ra, rb), rel_gm + r(ga, gb)
        cross = cross + (r(ra, gb) + r(rb, ga)) / 2
        flip = lambda h, l: ((h >= HI) & (l <= LO))[idx].mean(1)          # noqa: E731
        floor, across = floor + (flip(ra, rb) + flip(rb, ra)) / 2, across + (flip(ra, gb) + flip(rb, ga)) / 2
    with np.errstate(invalid="ignore"):
        corr = cross / np.sqrt(rel_rf * rel_gm)
    return {f"{c}_{k}": v for c, x in (("rho_ceiling_corrected", corr), ("flip_excess", (across - floor) / ITEM_SPLITS))
            for k, v in zip(("lo", "hi"), np.nanpercentile(x, [2.5, 97.5]))}


def per_language(task: str, m: dict) -> tuple[dict, pd.Series, pd.Series]:
    C, M = m["correct"], m["margin"]
    rf, gm = C["rf"], C["gm"]
    dr, dg = rf.mean(1), gm.mean(1)
    splits = halves(list(rf.columns))
    rel_rf = np.mean([rho(rf[A].mean(1), rf[B].mean(1)) for A, B in splits])
    rel_gm = np.mean([rho(gm[A].mean(1), gm[B].mean(1)) for A, B in splits])
    cross = np.mean([(rho(rf[A].mean(1), gm[B].mean(1)) + rho(rf[B].mean(1), gm[A].mean(1))) / 2 for A, B in splits])
    ok = dg.notna()
    down = (dr >= HI) & (dg <= LO)
    strict = down & (M["rf"].mean(1) > 0) & (M["gm"].mean(1) < 0)
    floor = np.mean([(((rf[A].mean(1) >= HI) & (rf[B].mean(1) <= LO))[ok].mean()
                      + ((rf[B].mean(1) >= HI) & (rf[A].mean(1) <= LO))[ok].mean()) / 2 for A, B in splits])
    across = np.mean([(((rf[A].mean(1) >= HI) & (gm[B].mean(1) <= LO))[ok].mean()
                       + ((rf[B].mean(1) >= HI) & (gm[A].mean(1) <= LO))[ok].mean()) / 2 for A, B in splits])
    conf_half = np.mean([((rf[A].mean(1) >= HI)[ok].mean() + (rf[B].mean(1) >= HI)[ok].mean()) / 2 for A, B in splits])
    row = {"task": task, "runs": rf.shape[1], "items": int(ok.sum()),
           "acc_rf": dr[ok].mean(), "acc_rfgm": dg[ok].mean(),
           "rho": rho(dr[ok], dg[ok]), "rel_half_rf": rel_rf, "rel_half_rfgm": rel_gm, "rho_cross_half": cross,
           "rho_ceiling_corrected": cross / np.sqrt(rel_rf * rel_gm) if min(rel_rf, rel_gm) > 0 else np.nan,
           "rf_confident_share": (dr[ok] >= HI).mean(),
           "flip_right_to_wrong": down[ok].mean(), "flip_wrong_to_right": ((dr <= LO) & (dg >= HI))[ok].mean(),
           "flip_strict": strict[ok].mean(), "flip_half_rf_vs_rf": floor, "flip_half_rf_vs_rfgm": across,
           "flip_excess": across - floor,
           "flip_given_rf_confident": down[ok].sum() / (dr[ok] >= HI).sum(),
           "flip_excess_given_rf_confident": (across - floor) / conf_half}
    row |= item_band(rf[ok], gm[ok], splits)
    sb = lambda r: 2 * r / (1 + r)                                    # noqa: E731  Spearman-Brown, half -> full
    row |= {"rel_full_rf": sb(rel_rf), "rel_full_rfgm": sb(rel_gm)}
    flips = pd.DataFrame({"rf_share_right": dr, "rfgm_share_right": dg,
                          **{f"{tw}_{k}": m[k][x].mean(1) for k in ("margin", "ll_gold") for tw, x in
                             (("rf", "rf"), ("rfgm", "gm"))}})[down & ok]
    return row, dr, dg, flips.rename_axis("rf_doc_id").reset_index()


def cross_lingual(rows: pd.DataFrame, D: dict[str, pd.DataFrame], nbytes: pd.DataFrame) -> pd.DataFrame:
    """Leave-one-language-out item difficulty agreement per twin, disattenuated, over the languages whose item
    order is English's (RF gold byte lengths, no model involved)."""
    order = nbytes.corrwith(nbytes["eng_Latn"], method="spearman")
    parallel = order[order >= PARALLEL_BYTES].index.tolist()
    print(f"Belebele: {len(parallel)} of {len(order)} languages in English's item order: {' '.join(parallel)}")
    others = {tw: {l: D[tw][[k for k in parallel if k != l]].mean(1) for l in parallel} for tw in ("rf", "gm")}
    out = pd.DataFrame({f"xl_rho_{tw}": {l: rho(D[tw][l], others[tw][l]) for l in parallel}
                        for tw in ("rf", "gm")}).reindex(order.index)
    r = rows.set_index("lang")
    boot = RNG.integers(0, len(D["rf"]), (BOOT, len(D["rf"])))
    out["xl_diff_se"] = pd.Series({l: np.std([
        rho(D["gm"][l].iloc[i].to_numpy(), others["gm"][l].iloc[i].to_numpy()) / np.sqrt(r.at[l, "rel_full_rfgm"])
        - rho(D["rf"][l].iloc[i].to_numpy(), others["rf"][l].iloc[i].to_numpy()) / np.sqrt(r.at[l, "rel_full_rf"])
        for i in boot]) for l in parallel})
    out["order_rho_with_eng"] = order
    out["parallel_order"] = out.index.isin(parallel)
    out["xl_disatt_rf"] = out["xl_rho_rf"] / np.sqrt(r["rel_full_rf"])
    out["xl_disatt_rfgm"] = out["xl_rho_gm"] / np.sqrt(r["rel_full_rfgm"])
    out["xl_disatt_diff"] = out["xl_disatt_rfgm"] - out["xl_disatt_rf"]
    out["xl_diff_over_se"] = out["xl_disatt_diff"] / out["xl_diff_se"]
    return out.rename(columns={"xl_rho_gm": "xl_rho_rfgm"})


def robust_z(x: pd.Series) -> pd.Series:
    return (x - x.median()) / (1.4826 * (x - x.median()).abs().median())


Z = {"agreement": ("rho_ceiling_corrected", -1), "cross_lingual": ("xl_disatt_diff", -1),
     "answer_key": ("flip_excess", 1)}                              # check -> (column, bad direction)


def zscores(g: pd.DataFrame) -> pd.DataFrame:
    """Robust z of each check within the population `g`, signed so that positive is worse."""
    return pd.DataFrame({k: sign * robust_z(g[c]) for k, (c, sign) in Z.items() if c in g}, index=g.index)


def holm_p(g: pd.DataFrame) -> pd.DataFrame:
    """One-sided p in the bad direction per check (normal approximation of the robust z; for check 2 also of the
    difference over its item-bootstrap SE) and its Holm adjustment over the languages of `g`."""
    from scipy.stats import norm
    from statsmodels.stats.multitest import multipletests
    z = zscores(g)
    if "xl_diff_over_se" in g:
        z["cross_lingual_se"] = -g["xl_diff_over_se"]
    out = {}
    for k, v in z.items():
        p = pd.Series(norm.sf(v), v.index).where(v.notna())
        ok = p.notna()
        out[f"p_{k}"] = p
        out[f"p_holm_{k}"] = pd.Series(np.nan, v.index)
        if ok.any():
            out[f"p_holm_{k}"][ok] = multipletests(p[ok], method="holm")[1]
    return pd.DataFrame(out, index=g.index)


def populations(d: pd.DataFrame) -> dict[str, pd.Series]:
    ok = d["alignment"] != "uncertain"
    gated = (d[[f"gate_{tw}_{s}" for tw in ("rf", "rfgm") for s in GATE_SIZES]] == 1).all(axis=1)
    return {"all": ok | True, "alignment not uncertain": ok, "gated at 1B and 1.7B, both twins": gated,
            "gated and alignment not uncertain": gated & ok}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gate = load_mask("predictivity")
    aligns, tables, aligned, flipped = [], [], {}, []
    for fam, parallel in FAMILIES.items():
        (rf, llr), (gm, llg) = load(f"rf_{fam}"), load(f"rfgm_{fam}")
        llb = pd.concat([llr, llg])
        rows, D = [], {"rf": {}, "gm": {}}
        for t_gm, g in sorted(gm.items()):
            lang, t_rf = t_gm.removeprefix(f"rfgm_{fam}_"), "rf_" + t_gm.removeprefix("rfgm_")
            al, m, aligned[t_gm] = matrices(rf[t_rf], g, t_gm, llb)
            aligns.append(al)
            row, D["rf"][lang], D["gm"][lang], fl = per_language(t_gm, m)
            pos = aligned[t_gm][2]
            flipped.append(fl.assign(family=fam, lang=lang, rfgm_row=fl["rf_doc_id"].map(
                {j: k for k, j in enumerate(pos)})))
            rows.append(row | {"family": fam, "lang": lang, "alignment": al["alignment"]}
                        | {f"gate_{tw}_{s}": gate[s].get(t) for tw, t in (("rf", t_rf), ("rfgm", t_gm))
                           for s in GATE_SIZES})
            print(f"{t_gm}: runs {row['runs']} items {row['items']} rho {row['rho']:.2f} "
                  f"corrected {row['rho_ceiling_corrected']:.2f} excess flips {row['flip_excess']:.3f}", flush=True)
        d = pd.DataFrame(rows)
        if parallel:
            nbytes = pd.DataFrame({t.removeprefix(f"rfgm_{fam}_"): v[0] for t, v in aligned.items()
                                   if t.startswith(f"rfgm_{fam}_")})
            d = d.merge(cross_lingual(d, {k: pd.DataFrame(v) for k, v in D.items()}, nbytes),
                        left_on="lang", right_index=True)
        head = populations(d)["gated and alignment not uncertain"]
        d = d.join(zscores(d[head]).add_prefix("z_")).join(holm_p(d[head]))
        tables.append(d)
    al = pd.DataFrame(aligns)
    al.to_csv(OUT / "reformulation_consistency_alignment.csv", index=False)
    pilot_validation(aligned)
    pd.concat(flipped, ignore_index=True).to_csv(OUT / "reformulation_consistency_flipped_items.csv", index=False)
    d = pd.concat(tables, ignore_index=True)
    d.to_csv(OUT / "reformulation_consistency.csv", index=False)
    summary(d)
    figure(d)


def pilot_validation(aligned: dict) -> None:
    """The inferred alignment against the pilot items, whose source id, gold and rewrite are known locally."""
    nb = lambda s: len((" " + s).encode())                            # noqa: E731  the harness's continuation bytes
    rows = []
    for f in sorted(HERE.glob("pilot_*.jsonl")):
        t = "rfgm_" + f.stem.removeprefix("pilot_")
        if t not in aligned:
            continue
        a, b, pos, E = aligned[t]
        row_of = {j: k for k, j in enumerate(pos)}                     # RF position -> LLM-RF row
        skips = len(a) - len(b) + E                                     # the main alignment's skips
        for it in map(json.loads, f.read_text().splitlines()):
            if it.get("reject"):
                continue
            i, g = it["id"], it["gold"]
            hits = [k for k in range(max(0, i - skips), min(len(b) - E, i + 1)) if b[k] == nb(it["choices"][g])]
            rows.append({"task": t, "id": i, "rf_id_ok": i < len(a) and a[i] == nb(it["orig_choices"][g]),
                         "rfgm_unique_row": hits[0] if len(hits) == 1 else np.nan,
                         "inferred_row": row_of.get(i, np.nan)})
    d = pd.DataFrame(rows)
    d["agree"] = (d["rfgm_unique_row"] == d["inferred_row"]).where(d["rfgm_unique_row"].notna())
    d.to_csv(OUT / "reformulation_consistency_pilot_validation.csv", index=False)
    u = d[d["agree"].notna()]
    print(f"pilot validation: {len(d)} accepted pilot items in {d['task'].nunique()} tasks, RF doc_id = source id "
          f"for {d['rf_id_ok'].sum()}; {len(u)} with a unique LLM-RF byte match, inferred position right for "
          f"{int(u['agree'].sum())}")
    print(u.groupby("task")["agree"].agg(["size", "sum"]).to_string())


def median_band(v: pd.Series, n: int = 2000) -> tuple[float, float]:
    """95 % percentile bootstrap interval of the median over languages (languages resampled)."""
    v = v.dropna().to_numpy()
    if len(v) < 2:
        return np.nan, np.nan
    m = np.median(v[np.random.default_rng(0).integers(0, len(v), (n, len(v)))], axis=1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def summary(d: pd.DataFrame) -> None:
    rows = []
    for (fam, sub), g in [((f, name), g[sel.loc[g.index]]) for f, g in d.groupby("family")
                          for name, sel in populations(d).items()]:
        z = zscores(g)
        flagged = {f"{w}_{k}": " ".join(f"{g.at[i, 'lang']} ({v:+.2f})" for i, v in z[k].sort_values().items()
                                        if lo <= v < hi)
                   for k in z for w, lo, hi in (("flag", 3, np.inf), ("borderline", 2.5, 3))}
        hp = holm_p(g)
        flagged |= {f"holm_{k.removeprefix('p_holm_')}": " ".join(f"{g.at[i, 'lang']} ({v:.3g})"
                                                                   for i, v in hp[k].sort_values().items() if v < .05)
                    for k in hp if k.startswith("p_holm_")}
        rows.append({"family": fam, "languages": sub, "n": len(g), "items": g["items"].sum(),
                     **{f"median_{c}": g[c].median() for c in
                        ("rho", "rho_ceiling_corrected", "rel_half_rf", "rel_half_rfgm", "flip_right_to_wrong",
                         "flip_strict", "flip_excess", "flip_given_rf_confident", "flip_excess_given_rf_confident", "xl_disatt_rf", "xl_disatt_rfgm", "xl_disatt_diff") if c in g},
                     **({"n_cross_lingual": int(g["parallel_order"].sum()),
                         "min_xl_diff_over_se": g["xl_diff_over_se"].min(),
                         "max_xl_diff_over_se": g["xl_diff_over_se"].max()} if "xl_diff_over_se" in g else {}),
                     **{f"median_{c}_{k}": v for c in ("rho_ceiling_corrected", "flip_excess", "flip_given_rf_confident",
                                                       "xl_disatt_diff") if c in g
                        for k, v in zip(("lo", "hi"), median_band(g[c]))},
                     "max_flip_right_to_wrong": g["flip_right_to_wrong"].max(), "max_flip_excess": g["flip_excess"].max(),
                     "max_flip_given_rf_confident": g["flip_given_rf_confident"].max(),
                     "share_noise_floor_zero": (g["flip_half_rf_vs_rf"] == 0).mean(),
                     **flagged})
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "reformulation_consistency_summary.csv", index=False)
    print(s.T.to_string())


def figure(d: pd.DataFrame) -> None:
    """Grey = below chance in a twin at 1B or 1.7B (rule 12), hollow = alignment uncertain, named = |z| >= 3 in the
    headline population."""
    gated = populations(d)["gated at 1B and 1.7B, both twins"]
    unc = d["alignment"] == "uncertain"

    def dots(ax, sel, x, y, color, label):
        for g_, u_, kw in ((True, False, {"color": color}), (True, True, {"facecolor": "none", "edgecolor": color}),
                           (False, False, {"color": S.NODATA}), (False, True, {"facecolor": "none",
                                                                               "edgecolor": S.MUTED})):
            k = sel & (gated == g_) & (unc == u_)
            ax.scatter(x[k], y[k], s=14, lw=.8, label=label if g_ and not u_ else None, **kw)

    def names(ax, sel, x, y, col):
        if col in d:
            for i in d.index[sel & (d[col] >= 3)]:
                ax.annotate(d.at[i, "lang"], (x[i], y[i]), fontsize=6)

    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
    rank = d.groupby("family")["rho_ceiling_corrected"].rank(pct=True)
    for k, fam in enumerate(FAMILIES):
        f = d["family"] == fam
        axs[0].errorbar(rank[f], d.loc[f, "rho_ceiling_corrected"], yerr=[d.loc[f, "rho_ceiling_corrected"] - d.loc[f, "rho_ceiling_corrected_lo"],
                        d.loc[f, "rho_ceiling_corrected_hi"] - d.loc[f, "rho_ceiling_corrected"]], fmt="none", lw=.5,
                        color=S.SERIES[k], alpha=.5)
        axs[2].errorbar(d.loc[f, "flip_right_to_wrong"], d.loc[f, "flip_excess"], yerr=[d.loc[f, "flip_excess"] - d.loc[f, "flip_excess_lo"],
                        d.loc[f, "flip_excess_hi"] - d.loc[f, "flip_excess"]], fmt="none", lw=.5, color=S.SERIES[k], alpha=.5)
        dots(axs[0], f, rank, d["rho_ceiling_corrected"], S.SERIES[k], fam)
        names(axs[0], f, rank, d["rho_ceiling_corrected"], "z_agreement")
        dots(axs[2], f, d["flip_right_to_wrong"], d["flip_excess"], S.SERIES[k], fam)
        names(axs[2], f, d["flip_right_to_wrong"], d["flip_excess"], "z_answer_key")
    axs[0].axhline(1, color=S.MUTED, lw=.8, ls="--")
    axs[0].set(xlabel="languages, ranked", ylabel="ceiling-corrected Spearman rho",
               title="1  RF vs LLM-RF item difficulty")
    b = (d["family"] == "belebele") & (d["parallel_order"] == True)
    axs[1].errorbar(d.loc[b, "xl_disatt_rf"], d.loc[b, "xl_disatt_rfgm"], yerr=1.96 * d.loc[b, "xl_diff_se"], fmt="none", lw=.5,
                    color=S.SERIES[0], alpha=.5)
    dots(axs[1], b, d["xl_disatt_rf"], d["xl_disatt_rfgm"], S.SERIES[0], "belebele")
    names(axs[1], b, d["xl_disatt_rf"], d["xl_disatt_rfgm"], "z_cross_lingual")
    xy = d.loc[b, ["xl_disatt_rf", "xl_disatt_rfgm"]]
    lim = [xy.min().min() - .05, xy.max().max() + .05]
    axs[1].plot(lim, lim, color=S.MUTED, lw=.8, ls="--")
    axs[1].set(xlabel="RF", ylabel="LLM-RF", title=f"2  Belebele cross-lingual ({int(b.sum())} of {int((d['family'] == 'belebele').sum())} languages)")
    axs[2].axhspan(*MANUAL, color=S.GRID, zorder=0, label="manual review 5-7 %")
    axs[2].set(xlabel="raw flip rate (RF right, LLM-RF wrong)", ylabel="excess over split-half noise",
               title="3  answer-key changes, share of items")
    for ax in axs:
        S.clean(ax)
        ax.grid(color=S.GRID, lw=.5)
    axs[0].legend(fontsize=6, frameon=False)
    axs[2].legend(fontsize=6, frameon=False)
    fig.text(0.5, -0.06, "Per-item store, final checkpoints, seed 1904, trained languages, item difficulty = mean "
             "acc_norm of the 1B and 1.7B runs, ceiling from random halves of those runs, one point per language. "
             "Grey: a twin below chance at 1B or 1.7B. Hollow: alignment uncertain. Named: |robust z| >= 3 among the "
             "gated, aligned languages. Bars: 95 % item bootstrap (panel 2: of LLM-RF minus RF, drawn on LLM-RF).", ha="center", fontsize=7, color=S.MUTED, wrap=True)
    fig.tight_layout()
    S.save_figure(fig, OUT, "reformulation_consistency", dpi=150)


if __name__ == "__main__":
    main()
