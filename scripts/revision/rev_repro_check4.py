"""Full winvoker TF-IDF model refitted in double precision with a tight tolerance: does the contamination estimate depend on numerical details?
Usage: PYTHONPATH=. python3 scripts/revision/rev_repro_check4.py <out_json> [max_iter=500]"""
import gc, json, os, sys, time, warnings, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from auditkit.models import tfidf_lr
from auditkit import core
warnings.filterwarnings("ignore")
outp = sys.argv[1]; cap = int(sys.argv[2]) if len(sys.argv) > 2 else 500
x = pd.read_parquet("out/splits/winvoker_s0.parquet"); tr, te = x[x.part == "train"], x[x.part == "test"]
rel = pd.read_parquet("release_data/predictions/tfidf/pred_tfidf_winvoker_s0.parquet").pred.values
tm = core.add_keys(pd.read_parquet("out/splits/TMRD_s0.parquet").query("part == 'test'").reset_index(drop=True))
k = tr.text.map(core.fold); n = core.add_keys(tr[["text"]].assign(label="x")).k_norm.str.split().str.len()
inw = (tm.k_fold.isin(set(k[n.values >= 4])) & (tm.n_words >= 4)).values; y = tm.label.values
feats = tfidf_lr()[:-1]; X = feats.fit_transform(tr.text).astype(np.float64); T = feats.transform(te.text).astype(np.float64); M = feats.transform(tm.text).astype(np.float64)
ytr = tr.label.values; yte = te.label.values; del x, tr, k, n; gc.collect()
t0 = time.time(); clf = LogisticRegression(C=4.0, max_iter=cap, tol=1e-6, random_state=0).fit(X, ytr); p = clf.predict(T); pm = clf.predict(M); b = pm != "neutral"
r = dict(dtype="float64", tol=1e-6, max_iter=cap, n_iter=int(clf.n_iter_[0]), seconds=round(time.time() - t0),
         test_agreement_with_released=round(float((p == rel).mean()), 5), test_macro_f1=round(float(f1_score(yte, p, average="macro")), 5))
for g, nm in ((inw, "overlap"), (~inw, "nonoverlap")):
    r[f"tmrd_{nm}"] = dict(n=int(g.sum()), neutral_excluded=int((g & ~b).sum()), n_correct=int(((pm == y) & g & b).sum()), acc_excl_neutral=round(float((pm[g & b] == y[g & b]).mean()), 5))
r["tmrd_agreement_with_float32_refit"] = round(float((pm == pd.read_parquet("out/r1pred/wvfull__tmrd.parquet").pred.values).mean()), 5)
pd.DataFrame({"pred": pm}).to_parquet("out/r1pred/wvfull_float64__tmrd.parquet", index=False)
pd.DataFrame({"pred": p}).to_parquet("out/r1pred/wvfull_float64__test.parquet", index=False)
out = json.load(open(outp)) if os.path.exists(outp) else {}; out["winvoker_full_float64_tight"] = r; json.dump(out, open(outp, "w"), indent=1); print(r)
