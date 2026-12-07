"""Prior-independent comparison on the winvoker gold set (uses probabilities cached by rev_is1.py neutral_reverse).
Usage: PYTHONPATH=. python3 scripts/revision/rev_neutral_auc.py <out_json>"""
import json, sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
g = pd.read_parquet("out/splits/gold_winvoker.parquet").reset_index(drop=True)
nn = (g.label == "neutral").values; st = g.stratum.values
P = {m: [pd.read_parquet(f"out/r1pred/{p}_s{s}__wvgold.parquet").p_neutral.values for s in range(3)] for m, p in (("trsav1_model", "trsav1"), ("winvoker100k_model", "wv100k"))}
auc = lambda ii, m: float(np.mean([roc_auc_score(nn[ii], p[ii]) for p in P[m]]))
al = np.arange(len(g)); rng = np.random.default_rng(0); by = [al[st == s] for s in "AR"]; bs = {m: [] for m in P}
for _ in range(2000):
    ii = np.concatenate([rng.choice(v, len(v)) for v in by])
    if nn[ii].sum() in (0, len(ii)): continue
    for m in P: bs[m].append(auc(ii, m))
ci = lambda a: [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]
res = {"note": "unweighted ROC AUC of p(neutral), gold-neutral vs gold-polar items; seed mean; stratified paired bootstrap. Independent of the class prior / decision threshold.",
       "auc": {m: [round(auc(al, m), 4), ci(bs[m])] for m in P},
       "auc_difference_trsav1_minus_winvoker": [round(auc(al, "trsav1_model") - auc(al, "winvoker100k_model"), 4), ci(np.array(bs["trsav1_model"]) - np.array(bs["winvoker100k_model"]))],
       "top_k_by_pneutral": {}}
for k in (20, 44):
    res["top_k_by_pneutral"][str(k)] = {m: [int(nn[np.argsort(-p, kind="stable")[:k]].sum()) for p in P[m]] for m in P}
    res["top_k_by_pneutral"][str(k)]["chance_expectation"] = round(k * float(nn.mean()), 2)
out = json.load(open(sys.argv[1])); out["neutral_reference_reverse"]["threshold_free"] = res
json.dump(out, open(sys.argv[1], "w"), indent=1, ensure_ascii=False); print(json.dumps(res, indent=1))
