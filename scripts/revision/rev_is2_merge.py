"""Merge rev_is2 section outputs and the TF-IDF third-corpus reference; add two checks on the gold verdicts.
Usage (repo root): python3 scripts/revision/rev_is2_merge.py <out_json> <section jsons...>"""
import json, sys, itertools
import numpy as np, pandas as pd
out = {}
for p in sys.argv[2:]: out.update(json.load(open(p)))
R = "out/is2res"; chk = out["verdict_checks"] = {}
def pred(conf, m, d, s):
    if m == "tfidf": return pd.read_parquet(f"release_data/predictions/tfidf/predgold_{'tfidf100k' if d == 'winvoker' else 'tfidf'}_{d}_s{s}.parquet").pred.values
    if conf == "paper" or d in ("TMPR", "TMRD"): return pd.read_parquet(f"release_data/predictions/faz4_transformers/predgold_{m}_{d}_s{s}.parquet").pred.values
    return pd.read_parquet(f"{R}/e3_{m}_{d}_s{s}/ep3_gold_{d}.parquet").pred.values
dis = chk["random_stratum_disagreements_per_seed"] = {}
for conf in ("paper", "e3"):
    for d in ("TMPR", "TMRD", "TRSAv1", "winvoker"):
        g = pd.read_parquet(f"out/splits/gold_{d}.parquet"); r = (g.stratum == "R").values
        dis.setdefault(conf, {})[d] = {f"{a}-{b}": [int((pred(conf, a, d, s)[r] != pred(conf, b, d, s)[r]).sum()) for s in range(3)] for a, b in itertools.combinations(("tfidf", "berturk", "xlmr"), 2)}
chk["bootstrap_seed_stability"] = "TRSAv1 and winvoker verdicts for paper, 1-epoch retrain and 3-epoch predictions unchanged with bootstrap seeds 1-3 and 10,000 resamples (checked 5 Dec)."
chk["notebook_summary_gold_weights"] = "ozet.csv / ep*.json gold_f1 in the results zip use the older stratum weights stored in the Faz 4 data files; every gold score in this json uses the package weights N/n (differences about 0.001)."
c = out["contamination"]["models"]
out["contamination"]["subsample_seed_means_neutral_as_error"] = {m: {nm: {k: round(float(np.mean([c[m][nm][f"s{s}"][k]["neutral_as_error"]["diff"] for s in range(3)])), 4) for k in ("insub_vs_nonoverlap", "absent_vs_nonoverlap")} for nm in ("sub100k", "sub100k_e3") if nm in c[m]} for m in c}
v = {}
for conf, key in (("paper", "paper"), ("e3", "e3_epoch3")):
    cnt = {"confirmed": 0, "contradicted": 0, "inconclusive": 0}
    for d in ("TRSAv1", "winvoker"):
        for z in out["more_epochs"][d][key]["gold_pairs"].values(): cnt[z["verdict"]] += 1
    R1 = json.load(open("out/rev_results.json"))
    for d in ("TMPR", "TMRD"):
        for z in R1[d]["boot_gold"]["pairs"].values(): cnt[z["verdict"]] += 1
    v[conf] = cnt
chk["verdict_counts_all_four_benchmarks"] = v
json.dump(out, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
print(v, out["contamination"]["subsample_seed_means_neutral_as_error"])
