"""Refit-vs-released check: small benchmarks (all seeds) and the full winvoker TF-IDF model (solver iterations, agreement on TMRD overlap groups).
Usage: PYTHONPATH=. python3 scripts/revision/rev_repro_check2.py <out_json>"""
import json, sys, time, numpy as np, pandas as pd
from sklearn.metrics import f1_score
from auditkit.models import tfidf_lr
out = json.load(open(sys.argv[1])); o = out["refit_reproducibility"]; REL = "release_data/predictions/tfidf"
sm = o["small_benchmarks_agreement"] = {}
for d in ("TMPR", "TMRD"):
    for s in (0, 1, 2):
        x = pd.read_parquet(f"out/splits/{d}_s{s}.parquet"); tr, te = x[x.part == "train"], x[x.part == "test"]
        m = tfidf_lr().fit(tr.text, tr.label)
        rel = pd.read_parquet(f"{REL}/pred_tfidf_{d}_s{s}.parquet").pred.values
        pd.DataFrame({"pred": m.predict(te.text)}).to_parquet(f"out/r1pred/check_{d.lower()}_s{s}__test.parquet", index=False)
        sm[f"{d}_s{s}"] = dict(n_test=len(te), agreement_with_released=round(float((m.predict(te.text) == rel).mean()), 5), n_iter=int(m[-1].n_iter_[0]))
        print(d, s, sm[f"{d}_s{s}"], flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
x = pd.read_parquet("out/splits/winvoker_s0.parquet"); tr, te = x[x.part == "train"], x[x.part == "test"]
t0 = time.time(); m = tfidf_lr().fit(tr.text, tr.label); p = m.predict(te.text)
rel = pd.read_parquet(f"{REL}/pred_tfidf_winvoker_s0.parquet").pred.values
g = pd.read_parquet("out/splits/gold_winvoker.parquet")
relg = pd.read_parquet(f"{REL}/predgold_tfidf_winvoker_s0.parquet").pred.values
for p_, tag in ((p, "test"), (m.predict(g.text), "wvgold")):
    pd.DataFrame({"pred": p_}).to_parquet(f"out/r1pred/check_wvfull_s0__{tag}.parquet", index=False)
o["winvoker_full_s0"] = dict(n_iter=int(m[-1].n_iter_[0]), max_iter=300, seconds=round(time.time() - t0),
    test_agreement_with_released=round(float((p == rel).mean()), 5), test_macro_f1_refit=round(float(f1_score(te.label, p, average="macro")), 5),
    test_macro_f1_released=round(float(f1_score(te.label, rel, average="macro")), 5),
    gold_agreement_with_released=round(float((m.predict(g.text) == relg).mean()), 5))
json.dump(out, open(sys.argv[1], "w"), indent=1); print(o["winvoker_full_s0"])
