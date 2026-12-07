"""Revision job 1, decision 7b: TF-IDF neutral reference trained on a third Turkish review corpus.
Needs faz4_r1_derlemler.zip (produced by the first cells of Faz4_R1.ipynb).
Usage (repo root, after tools/prepare_from_release.py): PYTHONPATH=. python3 scripts/revision/rev_third_corpus.py <faz4_r1_derlemler.zip> <out_json>
Mapping, cleaning, split and sampling rules copy clean_corpus()/prepare('third') of make_faz4_r1_notebook.py."""
import json, os, sys, zipfile
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix
from auditkit import core
from auditkit.models import tfidf_lr

ZIP, OUTJ = sys.argv[1], sys.argv[2]
CAP = 100_000
STAR2LABEL = {1: "negative", 2: "negative", 3: "neutral", 4: "positive", 5: "positive"}
DDIR = "out/third"; os.makedirs(DDIR, exist_ok=True)
with zipfile.ZipFile(ZIP) as z:
    names = [n for n in z.namelist() if os.path.basename(n).startswith("third_")]
    for n in names:
        open(os.path.join(DDIR, os.path.basename(n)), "wb").write(z.read(n))
load = lambda n: pd.read_parquet(f"out/splits/{n}.parquet")
ann = pd.read_csv("out/annotation_final.csv")
trs, wvk = load("TRSAv1_s0"), load("winvoker_s0")
gt, gw = load("gold_TRSAv1").reset_index(drop=True), load("gold_winvoker").reset_index(drop=True)
t = ann[ann.dataset == "TRSAv1"].drop_duplicates("item_id"); gn69 = t[t.gold_final == "neutral"].reset_index(drop=True)
gpol = t[t.gold_final.isin(["positive", "negative"])].reset_index(drop=True)
keys_long = {n: set(d.text.map(core.fold)) for n, d in (("TRSAv1", trs), ("winvoker", wvk))}
keys_eval = set()
for d in (ann, gt, gw): keys_eval |= set(d.text.map(core.fold))
LAB = ["negative", "neutral", "positive"]
def wstats(g, pred, pneu):
    """Design-weighted scores on a gold set (columns label, weight)."""
    cm = confusion_matrix(g.label, pred, labels=LAB, sample_weight=g.weight).astype(float); f = []
    for i in range(3):
        tp = cm[i, i]; fp = cm[:, i].sum() - tp; fn = cm[i, :].sum() - tp; f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    isn = (g.label.values == "neutral")
    return dict(macro_f1_w=float(np.mean(f)), acc_w=float(np.average(pred == g.label.values, weights=g.weight)),
                neutral_recall_w=float(cm[1, 1] / cm[1].sum()), neutral_precision_w=float(cm[1, 1] / cm[:, 1].sum()) if cm[:, 1].sum() else None,
                pred_neutral_share_w=float(cm[:, 1].sum() / cm.sum()), neutral_found=int((pred[isn] == "neutral").sum()), neutral_total=int(isn.sum()),
                false_neutral_on_polar=int((pred[~isn] == "neutral").sum()), polar_total=int((~isn).sum()),
                auc_pneutral=float(roc_auc_score(isn, pneu)), auc_pneutral_w=float(roc_auc_score(isn, pneu, sample_weight=g.weight)))
out = json.load(open(OUTJ)) if os.path.exists(OUTJ) else {}
res = out["neutral_reference_third_corpus"] = {}
for name in ("vitamin", "musteri"):
    raw = f"{DDIR}/third_{name}_raw.parquet"
    if not os.path.exists(raw): print("missing", name); continue
    x = pd.read_parquet(raw).dropna(subset=["text"]).reset_index(drop=True)
    x["label"] = x.star.astype(int).map(STAR2LABEL); rep = {"n_raw": len(x)}
    x["k"] = x.text.map(core.fold); x = x[x.k != ""]; rep["n_nonempty"] = len(x)
    x = x[x.groupby("k").label.transform("nunique") == 1]; rep["n_after_conflict"] = len(x)
    x = x.drop_duplicates("k").reset_index(drop=True); rep["n_after_dedup"] = len(x)
    long_ = x.text.map(lambda u: len(core.normalize(u).split()) >= 4); rep["n_ge4_words"] = int(long_.sum())
    drop = pd.Series(False, index=x.index)
    for other, ks in keys_long.items():
        hit = long_ & x.k.isin(ks)
        rep[f"overlap_ge4_{other}"] = int(hit.sum()); rep[f"overlap_ge4_{other}_pct"] = round(100 * hit.sum() / max(long_.sum(), 1), 3); drop |= hit
    hit = x.k.isin(keys_eval) & ~drop; rep["removed_eval_match_other"] = int(hit.sum()); drop |= hit
    x = x[~drop].drop(columns=["k", "split"], errors="ignore").reset_index(drop=True)
    rep["n_final"] = len(x); rep["label_counts"] = {k: int(v) for k, v in x.label.value_counts().items()}
    sj = f"{DDIR}/third_{name}_source.json"
    runs = []
    for s in (0, 1, 2):
        te = x.groupby("label").sample(frac=0.2, random_state=s).sort_index(); rest = x.drop(te.index)
        k = min(rest.label.value_counts().min(), CAP // 3); tr = rest.groupby("label").sample(n=int(k), random_state=s)
        m = tfidf_lr().fit(tr.text, tr.label)
        cls = list(m.classes_); ni = cls.index("neutral")
        def pp(df):
            P = m.predict_proba(df.text); return np.array(cls)[P.argmax(1)], P[:, ni]
        pte, _ = pp(te); p69, _ = pp(gn69); ppol, _ = pp(gpol); pall, _ = pp(trs); pg, ng = pp(gt); pw, nw = pp(gw)
        yl = trs.label.values; tst = (trs.part == "test").values
        runs.append(dict(seed=s, n_train=len(tr), n_own_test=len(te), own_test_macro_f1=float(f1_score(te.label, pte, average="macro")),
            own_test_neutral_recall=float((pte[te.label.values == "neutral"] == "neutral").mean()),
            trsav1_neutral_labelled_pred_neutral=float((pall[yl == "neutral"] == "neutral").mean()),
            trsav1_polar_labelled_pred_neutral=float((pall[yl != "neutral"] == "neutral").mean()),
            trsav1_all_pred_neutral_share=float((pall == "neutral").mean()),
            trsav1_test_neutral_labelled_pred_neutral=float((pall[tst & (yl == "neutral")] == "neutral").mean()),
            trsav1_test_macro_f1=float(f1_score(yl[tst], pall[tst], average="macro")), trsav1_test_acc=float((pall[tst] == yl[tst]).mean()),
            trsav1_gold_neutral_found=int((p69 == "neutral").sum()), trsav1_gold_neutral_total=len(gn69),
            trsav1_gold_polar_pred_neutral_share=float((ppol == "neutral").mean()), trsav1_gold_polar_total=len(gpol),
            **{f"trsav1_goldset_{k}": v for k, v in wstats(gt, pg, ng).items()}, **{f"wv_goldset_{k}": v for k, v in wstats(gw, pw, nw).items()}))
        r_ = runs[-1]   # key names used by rev_is2_tables.py (first version of this script)
        r_.update(wv_gold_neutral_found=r_["wv_goldset_neutral_found"], wv_gold_neutral_total=r_["wv_goldset_neutral_total"],
                  wv_gold_false_neutral_on_polar=r_["wv_goldset_false_neutral_on_polar"], wv_gold_polar_total=r_["wv_goldset_polar_total"])
        pd.DataFrame({"pred": pw}).to_parquet(f"{DDIR}/pred_{name}_s{s}_wvgold.parquet", index=False)
        pd.DataFrame({"pred": pw, "p_neutral": nw}).to_parquet(f"out/r1pred/third_{name}_s{s}__wvgold.parquet", index=False)
        pd.DataFrame({"pred": pg, "p_neutral": ng}).to_parquet(f"out/r1pred/third_{name}_s{s}__tgoldset.parquet", index=False)
        for p_, tag in ((pte, "owntest"), (pall, "trsav1all")):   # own test rows and every TRSAv1_s0 row
            pd.DataFrame({"pred": p_}).to_parquet(f"out/r1pred/third_{name}_s{s}__{tag}.parquet", index=False)
        print(name, s, runs[-1], flush=True)
    res[name] = {"source": json.load(open(sj)) if os.path.exists(sj) else None, "cleaning": rep, "per_seed": runs,
                 "seed_mean": {k: round(float(np.mean([r[k] for r in runs])), 4) for k in runs[0] if k != "seed" and runs[0][k] is not None}}
    json.dump(out, open(OUTJ, "w"), indent=1)
