"""Check (b): does an English-dominant model need the passage to beat chance on LLM-RF Belebele?

No English-only (L1) ladder checkpoint is on the Hub (the `msnr` org lists no model repo, 2026-12-08) and
running one is a cluster job, so this scores a public English-dominant stand-in, `HuggingFaceTB/SmolLM2-135M`
(trained on FineWeb-Edu, DCLM, The Stack and synthetic English: not strictly English-only, and not one of our
runs), on the judged items (common.items) of 8 variants (`SUBSET`, 240 items; `--variants all` for the 1,770),
locally on CPU. A second, multilingual stand-in can be named with
`--model`.

Scoring mirrors the task YAMLs (`src/evals/tasks/rf/belebele/`, `src/evals/tasks/rfgm/belebele/`): the
log-likelihood of `" " + option` after the context, context and continuation tokenised apart and concatenated,
no BOS (lm-eval's HF default), `acc` = argmax of the log-likelihood and `acc_norm` = argmax of the log-likelihood
over the continuation's length in characters (the metric `tasks.json` names for both twins). Contexts:

- passage: the evaluated prompt. RF: `<passage>\\nQuestion: <question>\\nAnswer:`. LLM-RF: `<passage>\\n<stem>`.
- none: the same prompt without the passage (RF: `Question: <question>\\nAnswer:`, LLM-RF: `<stem>`).
- other: the passage of another judged item of the same language-script variant (the next one by id whose passage
  differs: Belebele asks up to two questions per passage).
- options only: no context at all (lm-eval's empty-context convention, the EOS token): the options' prior.

Writes review3/proxy_scores_<model>.csv (one row per item x formulation x context) and
proxy_summary_<model>.csv (accuracy minus chance, points, 95 % CI over the non-English variants scored, by script;
plus LLM-RF minus RF and each context minus `passage`, paired on items).

    python analysis/rq00_task_reformulation/review3/score_proxy.py [--model HuggingFaceTB/SmolLM2-135M] [--limit N]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import HERE, by_script, items

CONTEXTS = ["passage", "none", "other", "options only"]
# 8 variants (CPU budget: ~1 h on a shared laptop; SmolLM2's tokenizer splits Arabic and Chinese into many tokens,
# so they are left out): 5 native-Latin, 1 romanised, Cyrillic and Greek
SUBSET = ["spa_Latn", "fra_Latn", "deu_Latn", "pol_Latn", "tur_Latn", "hin_Latn", "rus_Cyrl", "ell_Grek"]


def next_other(s: pd.Series) -> list[str]:
    """Per item (sorted by id), the passage of the next item, cyclic, whose passage differs from its own."""
    p, n = s.to_numpy(), len(s)
    return [next(p[(i + k) % n] for k in range(1, n) if p[(i + k) % n] != p[i]) for i in range(n)]


def prompts(x, other_passage: str) -> dict:
    rf_q = f"Question: {x['a_question'].strip()}\nAnswer:"
    out = {}
    for ctx, p in (("passage", x["a_passage"]), ("other", other_passage)):
        out[("RF", ctx)] = f"{p}\n{rf_q}"
        out[("LLM-RF", ctx)] = f"{p}\n{x['b_stem']}"
    out[("RF", "none")], out[("LLM-RF", "none")] = rf_q, x["b_stem"]
    out[("RF", "options only")] = out[("LLM-RF", "options only")] = ""
    return out


@torch.no_grad()
def loglik(model, tok, context: str, conts: list[str], dev) -> np.ndarray:
    """Summed log-likelihood of each continuation after `context`: one pass over the context (its cache shared by
    the options), one batched pass over the continuations."""
    ctx = tok(context, add_special_tokens=False).input_ids if context else [tok.eos_token_id]
    enc = [tok(c, add_special_tokens=False).input_ids for c in conts]
    out = model(torch.tensor([ctx], device=dev), use_cache=True, logits_to_keep=1)
    first = torch.log_softmax(out.logits[0, -1].float(), -1).cpu()
    cache = out.past_key_values
    cache.batch_repeat_interleave(len(conts))
    L = max(map(len, enc))
    ids = torch.full((len(enc), L), tok.eos_token_id)
    att = torch.zeros((len(enc), len(ctx) + L), dtype=torch.long)
    att[:, :len(ctx)] = 1
    for i, e in enumerate(enc):
        ids[i, :len(e)], att[i, len(ctx):len(ctx) + len(e)] = torch.tensor(e), 1
    logp = torch.log_softmax(model(ids.to(dev), attention_mask=att.to(dev), past_key_values=cache).logits.float(), -1).cpu()
    return np.array([first[e[0]].item() + sum(logp[i, j - 1, e[j]].item() for j in range(1, len(e)))
                     for i, e in enumerate(enc)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--limit", type=int, default=None, help="items per variant (smoke test)")
    ap.add_argument("--variants", default=",".join(SUBSET), help="comma-separated variants, or 'all'")
    ap.add_argument("--summary-only", action="store_true", help="summarise the scores already on disk")
    a = ap.parse_args()
    tag = a.model.split("/")[-1]
    if a.summary_only:
        return summarise(pd.read_csv(HERE / f"proxy_scores_{tag}.csv"), tag)
    dev = "cpu"  # faster than MPS here: the shapes change every item
    torch.set_num_threads(3)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).to(dev).eval()
    d = items().sort_values(["variant", "id"])
    if a.variants != "all":
        d = d[d["variant"].isin(a.variants.split(","))]
    if a.limit:
        d = d.groupby("variant").head(a.limit)
    d["other_passage"] = d.groupby("variant")["a_passage"].transform(next_other)
    # round-robin over variants, so a run stopped early still covers every variant; resume from the checkpoint
    d = d.assign(rank=d.groupby("variant").cumcount()).sort_values(["rank", "variant"])
    path = HERE / f"proxy_scores_{tag}.csv"
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {(r["variant"], r["id"]) for r in rows}
    d = d[[(v, i) not in done for v, i in zip(d["variant"], d["id"])]]
    for k, (_, x) in enumerate(d.iterrows()):
        for (fmt, ctx), text in prompts(x, x["other_passage"]).items():
            opts = x["a_options"] if fmt == "RF" else x["b_options"]
            conts = [" " + o for o in opts]
            ll = loglik(model, tok, text, conts, dev)
            norm = ll / np.array([len(c) for c in conts])
            rows.append({"variant": x["variant"], "script": x["script"], "id": x["id"], "format": fmt, "context": ctx,
                         "acc": float(ll.argmax() == x["gold"]), "acc_norm": float(norm.argmax() == x["gold"]),
                         "pred_norm": int(norm.argmax()), "gold": x["gold"]})
        if k % 20 == 19 or k == len(d) - 1:  # checkpoint: a stopped run keeps what it scored (--summary-only)
            print(f"{k + 1}/{len(d)} items", flush=True)
            s = pd.DataFrame(rows)
            s.to_csv(path, index=False)
    summarise(pd.DataFrame(rows), tag)


def summarise(s: pd.DataFrame, tag: str) -> pd.DataFrame:
    s = s.assign(margin=(s["acc_norm"] - 0.25) * 100, margin_acc=(s["acc"] - 0.25) * 100)
    parts = [by_script(s, ["margin", "margin_acc"], ["format", "context"])]
    w = s.pivot_table(index=["variant", "script", "id", "context"], columns="format", values="acc_norm").reset_index()
    parts.append(by_script(w.assign(diff=(w["LLM-RF"] - w["RF"]) * 100), ["diff"], ["context"])
                 .assign(format="LLM-RF minus RF"))
    v = s.pivot_table(index=["variant", "script", "id", "format"], columns="context", values="acc_norm").reset_index()
    for c in CONTEXTS[1:]:
        parts.append(by_script(v.assign(diff=(v[c] - v["passage"]) * 100), ["diff"], ["format"])
                     .assign(context=f"{c} minus passage"))
    out = pd.concat(parts)
    out.to_csv(HERE / f"proxy_summary_{tag}.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 400)
    print(out[out["quantity"].isin(["margin", "diff"])].round(2).to_string(index=False))
    return out


if __name__ == "__main__":
    main()
