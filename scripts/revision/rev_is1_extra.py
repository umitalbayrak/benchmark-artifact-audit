"""Revision job 1, add-ons computed from cached predictions (out/r1pred):
(1) contamination by length quartile for the refitted full winvoker model (same recipe as scripts/run_cross_len.py);
(2) threshold-free neutral comparison for the third-corpus reference models on the winvoker and TRSAv1 gold sets.
Usage: PYTHONPATH=. python3 scripts/revision/rev_is1_extra.py <out_json>"""
import json, sys, numpy as np, pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score
from auditkit import core
out = json.load(open(sys.argv[1])); PR = "out/r1pred"; r4 = lambda v: round(float(v), 4)
ci = lambda a: [r4(np.percentile(a, 2.5)), r4(np.percentile(a, 97.5))]
# ---- (1) length quartiles, full model
wv = pd.read_parquet("out/splits/winvoker_s0.parquet"); wtr = wv[wv.part == "train"]
tm = core.add_keys(pd.read_parquet("out/splits/TMRD_s0.parquet").query("part == 'test'").reset_index(drop=True))
k = wtr.text.map(core.fold); n = wtr.k_norm.str.split().str.len()
tm["in_wv"] = (tm.k_fold.isin(set(k[n >= 4])) & (tm.n_words >= 4)).values
tm["pred"] = pd.read_parquet(f"{PR}/wvfull__tmrd.parquet").pred.values
assert tm.in_wv.sum() == out["negative_control"]["n_overlap"]
z = tm[tm.pred != "neutral"].copy(); z["correct"] = (z.pred == z.label).astype(int); z["q"] = pd.qcut(z.n_words, 4, labels=False, duplicates="drop")
rows = []
for q, g in z.groupby("q"):
    a, b = g[g.in_wv].correct, g[~g.in_wv].correct
    rows.append(dict(quartile=int(q) + 1, words_min=int(g.n_words.min()), words_max=int(g.n_words.max()), n_overlap=len(a), n_nonoverlap=len(b), acc_overlap=r4(a.mean()), acc_nonoverlap=r4(b.mean()), gap_points=round(100 * float(a.mean() - b.mean()), 1)))
fm = out["negative_control"]["full_model"]; fm["by_length_quartile"] = rows
fm["mixed_minus_nonoverlap_points"] = round(100 * (fm["mixed_acc_excl_neutral"] - fm["nonoverlap"]["acc_excl_neutral"]), 1)
fm["median_words"] = {"overlap": float(z[z.in_wv].n_words.median()), "nonoverlap": float(z[~z.in_wv].n_words.median())}
# ---- (2) third-corpus models, threshold-free
if "neutral_reference_third_corpus" in out:
    T = out["neutral_reference_third_corpus"]; res = T["threshold_free"] = {"note": "unweighted ROC AUC of p(neutral), gold-neutral vs gold-polar items of each gold set; seed mean; paired bootstrap stratified by sampling stratum (2,000 resamples). Independent of class prior and decision threshold."}
    for gname, suffix in (("winvoker", "wvgold"), ("TRSAv1", "tgoldset")):
        g = pd.read_parquet(f"out/splits/gold_{gname}.parquet").reset_index(drop=True); nn = (g.label == "neutral").values; st = g.stratum.values
        P = {m: [pd.read_parquet(f"{PR}/third_{m}_s{s}__{suffix}.parquet").p_neutral.values for s in range(3)] for m in ("vitamin", "musteri") if m in T}
        if gname == "winvoker":
            for m, p in (("trsav1_model", "trsav1"), ("winvoker100k_model", "wv100k")): P[m] = [pd.read_parquet(f"{PR}/{p}_s{s}__wvgold.parquet").p_neutral.values for s in range(3)]
        auc = lambda ii, m: float(np.mean([roc_auc_score(nn[ii], p[ii]) for p in P[m]]))
        al = np.arange(len(g)); rng = np.random.default_rng(0); by = [al[st == s] for s in sorted(set(st))]; bs = {m: [] for m in P}
        for _ in range(2000):
            ii = np.concatenate([rng.choice(v, len(v)) for v in by])
            if nn[ii].sum() in (0, len(ii)): continue
            for m in P: bs[m].append(auc(ii, m))
        o = res[f"{gname}_gold"] = {"n_items": len(g), "n_gold_neutral": int(nn.sum()), "auc": {m: [r4(auc(al, m)), ci(bs[m])] for m in P}}
        if gname == "winvoker":
            o["auc_difference_vs_winvoker100k"] = {m: [r4(auc(al, m) - auc(al, "winvoker100k_model")), ci(np.array(bs[m]) - np.array(bs["winvoker100k_model"]))] for m in P if m != "winvoker100k_model"}
            o["top20_by_pneutral_gold_neutral_count"] = {m: [int(nn[np.argsort(-p, kind="stable")[:20]].sum()) for p in P[m]] for m in P}
            o["top20_chance_expectation"] = round(20 * float(nn.mean()), 2)
            # the released winvoker models flag none of the 20 gold-neutral reviews: exact paired (McNemar) test = two-sided binomial on the items the reference finds
            o["mcnemar_vs_winvoker100k_on_gold_neutral"] = {m: [float(f"{binomtest(int(r['wv_goldset_neutral_found']), int(r['wv_goldset_neutral_found']), 0.5).pvalue:.3g}") for r in T[m]["per_seed"]] for m in ("vitamin", "musteri") if m in T}
json.dump(out, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
print(json.dumps(fm["by_length_quartile"], indent=0)); print(fm["mixed_acc_excl_neutral"], fm["mixed_minus_nonoverlap_points"], fm["median_words"])
if "neutral_reference_third_corpus" in out: print(json.dumps(out["neutral_reference_third_corpus"]["threshold_free"], indent=1))
