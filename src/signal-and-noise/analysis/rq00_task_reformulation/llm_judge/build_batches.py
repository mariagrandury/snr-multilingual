"""ARR review (Uas1 comment, LHi5 limitations): blinded batches for the LLM meaning check of the `rfgm_` rewrites.

A stratified sample of rewrites (N per task) plus known-label controls: identity (B = A verbatim, expect 2),
mismatch (B = another item's rewrite, expect 0) and three synthetic defects (passage removed, gold option
replaced by another item's option, stem cut to its first 35 %; expect 0). Each item carries the original
(A: `orig_question`, `orig_choices`) and the rewrite (B: `stem`, `choices`); the gold answer is kept in the key
only. Judged by Claude Code agents (Sonnet) with `prompt.md`, 40 items per agent, outputs in `annotations/`.

    python build_batches.py pilot 1000                    # the 230 local pilot rewrites (`../pilot_*.jsonl`)
    python build_batches.py prod 30 --src <rf-data/rfgm>  # the production JSONLs (capstor, read-only copy)
"""
import json, glob, random, os
import argparse
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["pilot", "prod"]); ap.add_argument("n", type=int); ap.add_argument("--src", type=Path)
A = ap.parse_args(); mode, N = A.mode, A.n
HERE = Path(__file__).resolve().parent
SRC = str(HERE.parent / "pilot_*.jsonl") if mode == "pilot" else str(A.src / "*.jsonl")
ISO = {"als":"Albanian","apc":"Levantine Arabic","arb":"Arabic","ars":"Najdi Arabic","ary":"Moroccan Arabic","arz":"Egyptian Arabic","azj":"Azerbaijani",
"ben":"Bengali","bul":"Bulgarian","cat":"Catalan","ces":"Czech","dan":"Danish","deu":"German","ell":"Greek","eng":"English","est":"Estonian","fin":"Finnish",
"fra":"French","heb":"Hebrew","hin":"Hindi","hrv":"Croatian","hun":"Hungarian","ind":"Indonesian","ita":"Italian","jpn":"Japanese","kat":"Georgian",
"kaz":"Kazakh","kor":"Korean","lit":"Lithuanian","lvs":"Latvian","mal":"Malayalam","mar":"Marathi","nld":"Dutch","nob":"Norwegian Bokmål","npi":"Nepali",
"pes":"Persian","pol":"Polish","por":"Portuguese","ron":"Romanian","rus":"Russian","slk":"Slovak","slv":"Slovenian","spa":"Spanish","srp":"Serbian",
"swe":"Swedish","tam":"Tamil","tha":"Thai","tur":"Turkish","ukr":"Ukrainian","urd":"Urdu","vie":"Vietnamese","zho":"Chinese","zsm":"Malay","eus":"Basque"}
NATIVE_LATN = {"als","cat","ces","dan","deu","eng","est","fin","fra","hrv","hun","ind","ita","lit","lvs","nld","nob","pol","por","ron","slk","slv","spa","swe","tur","vie","zsm","eus","azj"}
SHORT = {"ar":"Arabic","el":"Greek","es":"Spanish","fa":"Persian","hi":"Hindi","tr":"Turkish","zh":"Chinese"}
def language(task):
    if task.startswith("belebele_"):
        iso, script = task.split("_")[1:3]
        name = ISO[iso]
        return name + (" (romanized)" if script == "Latn" and iso not in NATIVE_LATN else "") + (" (Traditional script)" if script == "Hant" else "")
    last = task.split("include_base_44_")[-1] if task.startswith("include") else task.split("_")[-1]
    return SHORT.get(last, last.replace("_", " ").title())
items = []
for f in sorted(glob.glob(SRC)):
    task = os.path.basename(f)[:-6].removeprefix("pilot_")
    for l in open(f):
        r = json.loads(l); r["task"] = task; r["language"] = language(task); items.append(r)
rng = random.Random(1904)
bytask = {}
for r in items: bytask.setdefault(r["task"], []).append(r)
def rec(r, kind, b_passage=None, stem=None, choices=None):
    p = r.get("context") or ""
    return {"kind": kind, "task": r["task"], "id": r["id"], "gold": r["gold"], "language": r["language"],
            "a_passage": p, "a_question": r["orig_question"], "a_options": r["orig_choices"],
            "b_passage": p if b_passage is None else b_passage, "b_stem": r["stem"] if stem is None else stem,
            "b_options": r["choices"] if choices is None else choices}
rows, used = [], set()
for t, rs in bytask.items():
    for r in rng.sample(rs, min(N, len(rs))): rows.append(rec(r, "rewrite")); used.add((t, r["id"]))
rest = [r for r in items if (r["task"], r["id"]) not in used] or items
k = max(25, len(rows) // 30)
for r in rng.sample(rest, k): rows.append(rec(r, "control_identity", stem=r["orig_question"], choices=r["orig_choices"]))
for r in rng.sample(rest, k):
    o = rng.choice([x for x in bytask[r["task"]] if x["id"] != r["id"]]); rows.append(rec(r, "control_mismatch", stem=o["stem"], choices=o["choices"]))
for r in rng.sample([x for x in rest if x.get("context")], k): rows.append(rec(r, "synthetic_no_passage", b_passage=""))
for r in rng.sample(rest, k):
    o = rng.choice([x for x in bytask[r["task"]] if x["id"] != r["id"]])
    ch = list(r["choices"]); ch[r["gold"]] = o["choices"][(o["gold"] + 1) % len(o["choices"])]
    rows.append(rec(r, "synthetic_gold_swap", choices=ch))
for r in rng.sample(rest, k):
    s = r["stem"]; cut = s[: max(3, int(len(s) * 0.35))]
    if " " in cut: cut = cut.rsplit(" ", 1)[0]
    rows.append(rec(r, "synthetic_truncated_stem", stem=cut))
rng.shuffle(rows)
for i, x in enumerate(rows): x["uid"] = f"{mode[0]}{i:05d}"
json.dump(rows, open(HERE / f"{mode}_key.json", "w"), ensure_ascii=False)
os.makedirs(HERE / "batches" / mode, exist_ok=True)
B = 40
for j in range(0, len(rows), B):
    with open(HERE / "batches" / mode / f"{j // B:03d}.jsonl", "w") as fh:
        for x in rows[j:j + B]:
            fh.write(json.dumps({c: x[c] for c in ["uid", "language", "a_passage", "a_question", "a_options", "b_passage", "b_stem", "b_options"]}, ensure_ascii=False) + "\n")
from collections import Counter
print(len(rows), "items,", -(-len(rows) // B), "batches", Counter(x["kind"] for x in rows))
