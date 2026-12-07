"""Revision analyses R1. Run from repo root after tools/prepare_from_release.py.
Usage: python rev_analysis.py <llm_dir> <out_json>"""
import json, sys, itertools
import numpy as np, pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, cohen_kappa_score
LLM, OUTJ = sys.argv[1], sys.argv[2]
DS = ["TMPR", "TMRD", "TRSAv1", "winvoker"]; MAIN = ["tfidf", "berturk", "xlmr"]; B = 2000
REL = "release_data/predictions"
fin = pd.read_csv("out/annotation_final.csv"); pop = json.load(open("out/annotation_population.json"))

def cmw(y, p, w, labels): return confusion_matrix(y, p, labels=labels, sample_weight=w).astype(float)
def prf(cm):
    r = {}
    for i in range(len(cm)):
        tp = cm[i, i]; pp = cm[:, i].sum(); ap = cm[i].sum()
        P = tp / pp if pp else np.nan; R = tp / ap if ap else np.nan
        F = 0.0 if tp == 0 else 2 * tp / (pp + ap)
        r[i] = (P, R, F)
    return r
def wf1(y, p, w, labels):
    return float(np.mean([v[2] for v in prf(cmw(y, p, w, labels)).values()]))
def wacc(y, p, w): return float(np.sum(w * (np.asarray(y) == np.asarray(p))) / np.sum(w))
def preds(m, d, s, gold=False):
    pre = "predgold" if gold else "pred"
    if m in ("berturk", "xlmr"): return pd.read_parquet(f"{REL}/faz4_transformers/{pre}_{m}_{d}_s{s}.parquet").pred.values
    tag = "tfidf100k" if d == "winvoker" else "tfidf"
    return pd.read_parquet(f"{REL}/tfidf/{pre}_{tag}_{d}_s{s}.parquet").pred.values
def kish(w): return float(w.sum() ** 2 / (w ** 2).sum())
def rank(sc): return [m for m, _ in sorted(sc.items(), key=lambda kv: -kv[1])]

out = {}
for d in DS:
    o = out[d] = {}
    gold = pd.read_parquet(f"out/splits/gold_{d}.parquet").reset_index(drop=True)
    gid = pd.read_csv(f"release_data/splits/gold_{d}.csv"); gold["item_id"] = gid.item_id.values
    f1 = fin[(fin.dataset == d) & fin.stratum.isin(["A", "R"])].drop_duplicates("item_id").set_index("item_id")
    gold["agree"] = f1.agree.loc[gold.item_id].values
    seeds = [0] if d == "winvoker" else [0, 1, 2]
    x0 = pd.read_parquet(f"out/splits/{d}_s0.parquet"); labels = sorted(x0.label.unique())
    PG = {m: [preds(m, d, s, True) for s in range(3)] for m in MAIN}
    lg = pd.read_parquet(f"{LLM}/{d}_gold.parquet").set_index("idx").loc[gold.index].pred.values
    PGL = dict(PG, llm=[lg])
    y, yo, w, st = gold.label.values, gold.orig_label.values, gold.weight.values, gold.stratum.values

    # ---- Table 5 reproduction + dirty/clean per seed
    rows = []
    for s in range(3):
        x = pd.read_parquet(f"out/splits/{d}_s{0 if d == 'winvoker' else s}.parquet"); te = x[x.part == "test"]
        cl = (te.clean_drop_reason == "").values
        for m in MAIN:
            p = preds(m, d, s)
            r = dict(seed=s, model=m, dirty=f1_score(te.label, p, average="macro"), clean=f1_score(te.label[cl], p[cl], average="macro"),
                     dirty_acc=float((te.label.values == p).mean()), clean_acc=float((te.label.values[cl] == p[cl]).mean()),
                     removed_share=float(1 - cl.mean()))
            for reason in ["exact_in_train", "neardup_in_train", "label_conflict", "empty"]:
                k = (te.clean_drop_reason == reason).values
                r[f"n_{reason}"] = int(k.sum()); r[f"acc_{reason}"] = float((te.label.values[k] == p[k]).mean()) if k.sum() else None
            k = ~cl; r["acc_removed_all"] = float((te.label.values[k] == p[k]).mean()) if k.sum() else None
            if d == "winvoker":
                rv = ~te.source.isin(["wiki", "random"]).values
                cm = cmw(te.label.values, p, None, labels)
                r["dirty_perclass_f1"] = {labels[i]: v[2] for i, v in prf(cm).items()}
                # review-only rows of benchmark test: polarity F1 when neutral rows are removed from truth
                cmr = cmw(te.label.values[rv], p[rv], None, labels)
                r["dirty_reviewonly_perclass"] = {labels[i]: dict(P=v[0], R=v[1], F=v[2]) for i, v in prf(cmr).items()}
                r["dirty_reviewonly_acc"] = float((te.label.values[rv] == p[rv]).mean())
                r["dirty_reviewonly_pred_neutral_share"] = float((p[rv] == "neutral").mean())
                r["test_review_share"] = float(rv.mean())
            rows.append(r)
    R = pd.DataFrame(rows)
    o["dirty_clean"] = R.groupby("model")[["dirty", "clean", "dirty_acc", "clean_acc", "removed_share", "acc_removed_all",
                        "acc_exact_in_train", "acc_neardup_in_train", "acc_label_conflict"]].mean(numeric_only=True).round(4).to_dict("index")
    o["removed_counts_seed_mean"] = R[R.model == "tfidf"][[c for c in R if c.startswith("n_")]].mean().round(1).to_dict()
    f = R.removed_share.mean(); o["removed_share"] = float(f)
    # largest possible |change in accuracy| from removing share f: f/(1-f) * max(acc, 1-acc) upper bound
    o["max_possible_acc_change"] = {m: float(f / (1 - f) * max(v["dirty_acc"], 1 - v["dirty_acc"])) for m, v in o["dirty_clean"].items()}
    o["min_gap_dirty"] = float(np.min(np.abs(np.diff(sorted([v["dirty"] for v in o["dirty_clean"].values()])))))
    if d == "winvoker":
        o["winvoker_dirty_detail"] = {m: {k: (pd.DataFrame(list(R[R.model == m][k])).mean().round(4).to_dict() if k == "dirty_perclass_f1" else
                                          (float(R[R.model == m][k].mean()) if k != "dirty_reviewonly_perclass" else
                                           {c: pd.DataFrame([z[c] for z in R[R.model == m][k]]).mean().round(4).to_dict() for c in labels}))
                                          for k in ["dirty_perclass_f1", "dirty_reviewonly_perclass", "dirty_reviewonly_acc", "dirty_reviewonly_pred_neutral_share", "test_review_share"]} for m in MAIN}

    # ---- gold composition
    o["gold_n"] = {"n": len(gold), "kish_neff": kish(w), "by_stratum": gold.stratum.value_counts().to_dict(),
                   "gold_label_by_stratum": gold.groupby(["stratum", "label"]).size().unstack(fill_value=0).to_dict("index"),
                   "weighted_class_share": {l: float(w[y == l].sum() / w.sum()) for l in labels},
                   "n_agreed": int(gold.agree.sum()), "kish_neff_agreed": kish(w[gold.agree.values])}

    def score(mask, truth, metric="f1", P=PGL, labs=labels):
        return {m: float(np.mean([wf1(truth[mask], a[mask], w[mask], labs) if metric == "f1" else wacc(truth[mask], a[mask], w[mask]) for a in arrs])) for m, arrs in P.items()}
    allm = np.ones(len(gold), bool)
    o["gold_f1"] = score(allm, y); o["gold_acc"] = score(allm, y, "acc")
    # per-class P/R/F on gold
    o["gold_perclass"] = {m: {labels[i]: [round(float(np.mean([prf(cmw(y, a, w, labels))[i][k] for a in arrs])), 4) for k in range(3)] for i in range(len(labels))} for m, arrs in PGL.items()}
    o["gold_pred_neutral_on_gold_neutral"] = {m: [int(((a == "neutral") & (y == "neutral")).sum()) for a in arrs] for m, arrs in PGL.items()} if "neutral" in labels else None
    if d == "winvoker":
        pol = ["negative", "positive"]; pm = np.isin(y, pol)
        o["gold_polar_only_f1"] = {m: float(np.mean([wf1(y[pm], a[pm], w[pm], pol) for a in arrs])) for m, arrs in PGL.items()}
        o["gold_pred_neutral_share_w"] = {m: float(np.mean([w[a == "neutral"].sum() / w.sum() for a in arrs])) for m, arrs in PGL.items()}
    # ---- decomposition: same rateable items, original labels vs gold labels
    labs_o = sorted(set(yo))
    o["rateable_origlabel_f1"] = score(allm, yo, labs=labs_o if d == "winvoker" else labels)
    o["rateable_origlabel_acc"] = score(allm, yo, "acc"); o["rateable_goldlabel_acc"] = o["gold_acc"]
    o["dirty_f1"] = {m: o["dirty_clean"][m]["dirty"] for m in MAIN}; o["dirty_acc"] = {m: o["dirty_clean"][m]["dirty_acc"] for m in MAIN}
    # ---- subsets
    o["gold_f1_R_only"] = score(st == "R", y); o["gold_acc_R_only"] = score(st == "R", y, "acc")
    o["gold_f1_agreed"] = score(gold.agree.values, y); o["gold_acc_agreed"] = score(gold.agree.values, y, "acc")
    o["origlabel_f1_agreed"] = score(gold.agree.values, yo, labs=labs_o if d == "winvoker" else labels)
    o["rank"] = {k: rank({m: o[k][m] for m in MAIN}) for k in ["dirty_f1", "rateable_origlabel_f1", "gold_f1", "gold_f1_R_only", "gold_f1_agreed", "origlabel_f1_agreed"]}

    # ---- stratified paired bootstrap (seed-averaged, design-weighted): gold labels, orig labels, agreed-only
    rng = np.random.default_rng(0)
    def boot(mask, truth, labs):
        idx = np.where(mask)[0]; by = [idx[st[idx] == s] for s in ("A", "R")]
        res = {m: np.empty(B) for m in PGL}
        for b in range(B):
            ii = np.concatenate([rng.choice(v, len(v)) for v in by])
            for m, arrs in PGL.items(): res[m][b] = np.mean([wf1(truth[ii], a[ii], w[ii], labs) for a in arrs])
        return res
    def pairs(bt, pt, bench):
        r = {}
        for a, b_ in itertools.combinations(MAIN, 2):
            df = bt[a] - bt[b_]; lo, hi = np.percentile(df, [2.5, 97.5]); se = float(df.std(ddof=1))
            p = float(min(1, 2 * min((df <= 0).mean() + 1 / B, (df >= 0).mean() + 1 / B)))
            bd = bench[a] - bench[b_]
            verdict = ("confirmed" if (lo > 0 or hi < 0) and np.sign(pt[a] - pt[b_]) == np.sign(bd) else
                       "contradicted" if (bd < lo or bd > hi) else "inconclusive")
            r[f"{a}-{b_}"] = dict(bench_diff=round(bd, 4), gold_diff=round(pt[a] - pt[b_], 4), ci=[round(float(lo), 4), round(float(hi), 4)], se=round(se, 4),
                                  p_boot=round(p, 4), mdd80=round(2.8 * se, 4), power_for_bench_diff=round(float(_power(bd, se)), 3), verdict=verdict)
        return r
    def summ(bt, pt, bench):
        order_b = rank(bench)
        same = float(np.mean([rank({m: bt[m][k] for m in MAIN}) == order_b for k in range(B)]))
        ci = {m: [round(float(np.percentile(bt[m], 2.5)), 4), round(float(np.percentile(bt[m], 97.5)), 4)] for m in bt}
        return dict(ci=ci, share_boot_rank_equals_benchmark=same, pairs=pairs(bt, pt, bench))
    from scipy.stats import norm
    def _power(delta, se): z = abs(delta) / se if se > 0 else np.inf; return norm.cdf(z - 1.96) + norm.cdf(-z - 1.96)
    o["boot_gold"] = summ(boot(allm, y, labels), o["gold_f1"], o["dirty_f1"])
    o["boot_origlabel"] = summ(boot(allm, yo, labs_o if d == "winvoker" else labels), o["rateable_origlabel_f1"], o["dirty_f1"])
    o["boot_agreed"] = summ(boot(gold.agree.values, y, labels), o["gold_f1_agreed"], o["dirty_f1"])
    # dirty-test pair differences across seeds (seed-avg) for reference
    o["label_change_on_rateable_w"] = float(w[y != yo].sum() / w.sum())
    print(d, "done", flush=True)

# ---- annotation-level items
A = fin.drop_duplicates(["dataset", "item_id"]).copy()
ag = {}
for d in DS:
    a = A[A.dataset == d]; both = a.dropna(subset=["A", "B"])
    ag[d] = {"kappa5": cohen_kappa_score(both.A, both.B), "n": len(both),
             "per_class_kappa": {c: float(cohen_kappa_score(both.A == c, both.B == c)) for c in ["positive", "negative", "neutral", "ambiguous", "offtopic"]},
             "per_stratum_kappa": {s: (float(cohen_kappa_score(g.dropna(subset=["A", "B"]).A, g.dropna(subset=["A", "B"]).B)), len(g)) for s, g in fin[fin.dataset == d].groupby("stratum")}}
out["agreement"] = ag
t = fin[(fin.dataset == "TMPR") & fin.stratum.isin(["A", "R"])].drop_duplicates("item_id")
e = t[(t.verdict == "error")]
out["tmpr_errors"] = {"n": len(e), "orig_gold": e.groupby(["orig_label", "gold_final"]).size().to_dict().__str__(),
    "both_independently_positive": int(((e.A == "positive") & (e.B == "positive")).sum()),
    "one_positive": int(((e.A == "positive") ^ (e.B == "positive")).sum()), "neither_positive": int(((e.A != "positive") & (e.B != "positive")).sum()),
    "by_stratum_both_pos": e.assign(bp=(e.A == "positive") & (e.B == "positive")).groupby("stratum").bp.agg(["sum", "count"]).to_dict("index"),
    "initial_pairs": e.groupby(["A", "B"]).size().to_dict().__str__(),
    "agreed_items_errors_by_direction": t[t.agree & t.gold_final.isin(["positive", "negative"])].assign(err=lambda z: z.orig_label != z.gold_final).groupby(["stratum", "orig_label"]).err.agg(["sum", "count"]).to_dict("index").__str__(),
    "orig_negative_gold_dist": t[t.orig_label == "negative"].groupby(["stratum", "gold_final"]).size().to_dict().__str__(),
    "orig_positive_gold_dist": t[t.orig_label == "positive"].groupby(["stratum", "gold_final"]).size().to_dict().__str__()}
h = fin[(fin.dataset == "TRSAv1") & (fin.stratum == "H")]
out["trsav1_H_gold"] = h.gold_final.value_counts().to_dict()
adj = A[A.source_of_gold == "adjudicated"]
out["adjudication"] = {"n": len(adj), "third_label": int(((adj.gold_final != adj.A) & (adj.gold_final != adj.B)).sum()),
                       "third_label_by_dataset": adj.assign(t=(adj.gold_final != adj.A) & (adj.gold_final != adj.B)).groupby("dataset").t.agg(["sum", "count"]).to_dict("index"),
                       "third_label_types": adj[(adj.gold_final != adj.A) & (adj.gold_final != adj.B)].groupby(["A", "B", "gold_final"]).size().sort_values(ascending=False).head(12).to_dict().__str__()}
json.dump(out, open(OUTJ, "w"), indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v))
