"""Score the LLM meaning check: controls and synthetic defects (known labels), agreement with the human review of the
pilot (`../pilot_auto_review.md`, sections A/B severe and D minor: a development set, the prompt was revised once
after the v1 pilot in `v1_pilot/`), and on production the defect rates with a task bootstrap. Writes
`prod_results.json` (key + judgement per rewrite).

    python score.py pilot | prod
"""
import json, glob, sys, collections, random
from pathlib import Path
HERE = Path(__file__).resolve().parent
mode = sys.argv[1]
key = {x["uid"]: x for x in json.load(open(HERE / f"{mode}_key.json"))}
out = {}
for f in sorted(glob.glob(str(HERE / "annotations" / mode / "*.jsonl"))):
    for l in open(f):
        l = l.strip()
        if l:
            try: r = json.loads(l); out[r["uid"]] = r
            except Exception as e: print("bad line", f, e)
print(f"{len(out)}/{len(key)} judged")
# human review of the pilot (pilot_auto_review.md)
SEVERE = {("include_base_44_hindi",437),("include_base_44_basque",366),("global_mmlu_full_el",5813),("global_mmlu_full_tr",5813),("global_mmlu_full_fa",5813),
 ("global_mmlu_full_el",5845),("global_mmlu_full_tr",5845),("global_mmlu_full_fa",5845),("global_mmlu_full_zh",6078),("include_base_44_arabic",172),
 ("belebele_pes_Arab",316),("include_base_44_basque",56),("include_base_44_chinese",17),("belebele_pes_Arab",600),("belebele_zho_Hans",874)}
MINOR = {("include_base_44_turkish",73),("include_base_44_persian",404),("belebele_pes_Arab",339),("belebele_spa_Latn",874),("belebele_tur_Latn",874),
 ("belebele_arb_Arab",874),("belebele_ell_Grek",874),("belebele_eus_Latn",874),("include_base_44_persian",318),("belebele_spa_Latn",339),
 ("belebele_pes_Arab",711),("belebele_spa_Latn",638),("belebele_zho_Hans",339),("belebele_tur_Latn",527),("include_base_44_greek",404),
 ("global_mmlu_full_es",2034),("global_mmlu_full_ar",1742),("belebele_ell_Grek",880)}
def lab(x):
    if x["kind"] != "rewrite": return x["kind"]
    if mode != "pilot": return "rewrite"
    k = (x["task"], x["id"]); return "human_severe" if k in SEVERE else "human_minor" if k in MINOR else "human_ok"
tab = collections.defaultdict(collections.Counter); solve = collections.defaultdict(lambda: [0, 0])
for u, x in key.items():
    if u not in out: continue
    r = out[u]; L = lab(x); tab[L][r["score"]] += 1
    if x["kind"] in ("rewrite", "control_identity", "synthetic_truncated_stem"):
        solve[L][0] += int(r["answer_b"] == x["gold"] + 1); solve[L][1] += 1
order = ["control_identity", "control_mismatch", "synthetic_no_passage", "synthetic_gold_swap", "synthetic_truncated_stem",
         "human_ok", "human_minor", "human_severe", "rewrite"]
for L in order:
    if L not in tab: continue
    c = tab[L]; n = sum(c.values()); s = solve.get(L)
    print(f"{L:25s} n={n:5d}  2:{c[2]:5d}  1:{c[1]:4d}  0:{c[0]:4d}" + (f"  blind solve {s[0]}/{s[1]} = {s[0]/s[1]:.0%}" if s else ""))
if mode == "prod":
    rw = [(key[u], out[u]) for u in out if key[u]["kind"] == "rewrite"]
    def rate(rs, f): return sum(f(r) for _, r in rs) / len(rs)
    zero = lambda r: r["score"] == 0; low = lambda r: r["score"] <= 1
    rng = random.Random(0); tasks = sorted({x["task"] for x, _ in rw}); byt = collections.defaultdict(list)
    for x, r in rw: byt[x["task"]].append((x, r))
    def boot(f):
        b = []
        for _ in range(2000):
            s = [p for t in rng.choices(tasks, k=len(tasks)) for p in byt[t]]; b.append(rate(s, f))
        b.sort(); return b[50], b[1949]
    for name, f in (("score 0", zero), ("score <= 1", low)):
        lo, hi = boot(f); print(f"overall {name}: {rate(rw, f):.1%} [{lo:.1%}, {hi:.1%}] of {len(rw)} rewrites")
    for fam in ("belebele", "include"):
        s = [p for p in rw if p[0]["task"].startswith(fam)]; print(f"  {fam}: score 0 {rate(s, zero):.1%}, <=1 {rate(s, low):.1%} (n={len(s)})")
    for c in ("missing_info", "option_reference", "broken_form", "changed_content", "cue"):
        print(f"  {c}: {sum(bool(r.get(c)) for _, r in rw) / len(rw):.1%}")
    per = sorted(((sum(zero(r) for _, r in v) / len(v), t, len(v)) for t, v in byt.items()), reverse=True)
    print("tasks with the most score-0 rewrites:", [(t, f"{z:.0%}", n) for z, t, n in per[:10]])
    json.dump([{**x, **{k: r[k] for k in r if k != "uid"}} for x, r in rw], open(HERE / "prod_results.json", "w"), ensure_ascii=False)
