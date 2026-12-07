"""Does an iteration cap explain the gap between refits and the released TF-IDF predictions?
Usage: PYTHONPATH=. python3 scripts/revision/rev_repro_check3.py <dataset: TRSAv1|winvoker> <out_json> <cap> [cap ...]"""
import json, os, sys, time, warnings, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from auditkit.models import tfidf_lr
from auditkit import core
warnings.filterwarnings("ignore")
d, outp, caps = sys.argv[1], sys.argv[2], [int(c) for c in sys.argv[3:]]
REL = "release_data/predictions/tfidf"
x = pd.read_parquet(f"out/splits/{d}_s0.parquet"); tr, te = x[x.part == "train"], x[x.part == "test"]
gold = pd.read_parquet(f"out/splits/gold_{d}.parquet")
rel = pd.read_parquet(f"{REL}/pred_tfidf_{d}_s0.parquet").pred.values
relg = pd.read_parquet(f"{REL}/predgold_tfidf_{d}_s0.parquet").pred.values
feats = tfidf_lr()[:-1]; X = feats.fit_transform(tr.text); T = feats.transform(te.text); G = feats.transform(gold.text)
if d == "winvoker":
    tm = core.add_keys(pd.read_parquet("out/splits/TMRD_s0.parquet").query("part == 'test'").reset_index(drop=True))
    k = tr.text.map(core.fold); n = core.add_keys(tr[["text"]].assign(label="x")).k_norm.str.split().str.len()
    inw = (tm.k_fold.isin(set(k[n.values >= 4])) & (tm.n_words >= 4)).values; M = feats.transform(tm.text); y = tm.label.values
    print("overlap", inw.sum(), (~inw).sum(), flush=True)
out = json.load(open(outp)) if os.path.exists(outp) else {}
o = out.setdefault(f"iteration_cap_{d}_s0", {})
for cap in caps:
    t0 = time.time(); clf = LogisticRegression(C=4.0, max_iter=cap, random_state=0).fit(X, tr.label); p = clf.predict(T)
    r = dict(n_iter=int(clf.n_iter_[0]), test_agreement_with_released=round(float((p == rel).mean()), 5), n_test_differs=int((p != rel).sum()),
             gold_agreement_with_released=round(float((clf.predict(G) == relg).mean()), 5),
             test_macro_f1=round(float(f1_score(te.label, p, average="macro")), 5), released_macro_f1=round(float(f1_score(te.label, rel, average="macro")), 5), seconds=round(time.time() - t0))
    stem = os.path.splitext(os.path.basename(outp))[0]          # one prediction file per variant run
    for p_, tag in ((p, "test"), (clf.predict(G), "gold")):
        pd.DataFrame({"pred": p_}).to_parquet(f"out/r1pred/check_{stem}_{d.lower()}_cap{cap}__{tag}.parquet", index=False)
    if d == "winvoker":
        pm = clf.predict(M); b = pm != "neutral"
        for g, nm in ((inw, "overlap"), (~inw, "nonoverlap")):
            r[f"tmrd_{nm}"] = dict(n=int(g.sum()), neutral_excluded=int((g & ~b).sum()), n_correct=int(((pm == y) & g & b).sum()), acc_excl_neutral=round(float((pm[g & b] == y[g & b]).mean()), 5))
        pd.DataFrame({"pred": pm}).to_parquet(f"out/r1pred/wvfull_cap{cap}__tmrd.parquet", index=False)
    o[str(cap)] = r; print(cap, r, flush=True); json.dump(out, open(outp, "w"), indent=1)
