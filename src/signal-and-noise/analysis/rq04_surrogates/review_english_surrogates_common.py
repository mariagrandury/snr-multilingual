"""ARR review LHi5 W2, the commonly used benchmarks: `review_english_surrogates`' English minus non-English
difference (reading 1, `differences` and `definitions`: pooled, every proxy, ranks within proxy, family bootstrap)
on one more stratum, the seven families English evaluations usually report: ARC (easy, challenge), HellaSwag,
OpenBookQA, MMLU, Global-MMLU, Belebele and CommonsenseQA, every format and scoring of their task clusters
(English: 8 clusters; non-English: the multilingual ARC, HellaSwag, Global-MMLU and Belebele tasks). The rows are
`long_frame`'s (Figure 4's population, above chance at the proxy and at 1.7B); nothing is recomputed here, only the
stratum is new.

    review/review_english_surrogates_da_size_common_benchmarks_multi_axes.csv                 Figure 4's 8 statistics
    review/review_english_surrogates_da_size_common_benchmarks_22_definitions_multi_axes.csv  rq03's 22 SNR definitions

    cd src/signal-and-noise && python analysis/rq04_surrogates/review_english_surrogates_common.py --finals <finals.pkl>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[3])]

from analysis.rq04_surrogates import review_english_surrogates as E  # noqa: E402

STRATUM = "commonly used benchmarks"
FAMILIES = ("arc", "hellaswag", "openbookqa", "mmlu", "global_mmlu_full", "belebele", "commonsense_qa")


def main(finals: Path) -> None:
    d = E.long_frame(finals)
    E.strata = lambda x: iter([(STRATUM, x[x["family"].isin(FAMILIES)])])    # the one stratum of this script
    stem = f"{E.STEM}_common_benchmarks"
    t = E.differences(d)
    t.to_csv(E.OUT / f"{stem}{E.AX}.csv", index=False)
    print(t.round(3).to_string(index=False))
    defs = E.definitions(d)
    defs.to_csv(E.OUT / f"{stem}_22_definitions{E.AX}.csv", index=False)
    defs["verdict"] = defs.apply(lambda r: "worse in English" if r["hi"] < 0 else "better in English" if r["lo"] > 0
                                 else "no detectable difference", axis=1)
    print(defs.round(3).to_string(index=False))
    print(defs["verdict"].value_counts().to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--finals", type=Path, required=True, help="pickle of finals(ladder_frame('predictivity_seeds'))")
    main(p.parse_args().finals)
