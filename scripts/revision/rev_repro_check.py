"""Why do large TF-IDF+LR refits not match the released predictions bit for bit? (TRSAv1 seed 0)
Usage: PYTHONPATH=. python3 scripts/revision/rev_repro_check.py <out_json>"""
import json, sys, time, os, platform, numpy as np, pandas as pd, sklearn, scipy
from sklearn.metrics import f1_score
from auditkit.models import tfidf_lr
x = pd.read_parquet("out/splits/TRSAv1_s0.parquet"); tr, te = x[x.part == "train"], x[x.part == "test"]
rel = pd.read_parquet("release_data/predictions/tfidf/pred_tfidf_TRSAv1_s0.parquet").pred.values
out = json.load(open(sys.argv[1])) if os.path.exists(sys.argv[1]) else {}
o = out["refit_reproducibility"] = {"env": dict(python=platform.python_version(), sklearn=sklearn.__version__, numpy=np.__version__, scipy=scipy.__version__, cpus=os.cpu_count()),
                                   "released_macro_f1": round(float(f1_score(te.label, rel, average="macro")), 5)}
m = tfidf_lr(); feats = m[:-1]; X = feats.fit_transform(tr.text); T = feats.transform(te.text)
preds = {}
for name, dtype, kw in (("as_released_float32", np.float32, {}), ("float64_tight", np.float64, {"max_iter": 2000, "tol": 1e-6})):
    from sklearn.linear_model import LogisticRegression
    t0 = time.time(); clf = LogisticRegression(C=4.0, random_state=0, **({"max_iter": 300} | kw)).fit(X.astype(dtype), tr.label)
    p = clf.predict(T.astype(dtype)); preds[name] = p
    os.makedirs("out/r1pred", exist_ok=True); pd.DataFrame({"pred": p}).to_parquet(f"out/r1pred/check_trsav1_s0_{name}__test.parquet", index=False)
    o[name] = dict(n_iter=int(clf.n_iter_[0]), max_iter=clf.max_iter, agreement_with_released=round(float((p == rel).mean()), 5),
                   macro_f1=round(float(f1_score(te.label, p, average="macro")), 5), seconds=round(time.time() - t0))
    print(name, o[name], flush=True); json.dump(out, open(sys.argv[1], "w"), indent=1)
o["agreement_float32_vs_float64"] = round(float((preds["as_released_float32"] == preds["float64_tight"]).mean()), 5)
json.dump(out, open(sys.argv[1], "w"), indent=1); print(json.dumps(o, indent=1))
