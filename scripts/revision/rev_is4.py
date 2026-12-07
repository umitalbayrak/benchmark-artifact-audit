"""Is 4 (revision R1): gold-set subset analyses for the 3-epoch transformer rows (decision 18).
rev_analysis.py computed R-only, agreed-only, per-class and origlabel bootstrap results with the released
1-epoch predictions. Decision 18 moves the TRSAv1 / winvoker BERTurk and XLM-R rows of Table 5 to the
3-epoch runs, so the same quantities are recomputed here for those runs with identical code and resampling.
TMPR and TMRD (already 3 epochs) are run in the paper configuration only, to add R-only pair intervals.
The 'paper' configuration is run first and must reproduce rev_results.json exactly (check written to json).
Usage (repo root, after tools/prepare_from_release.py and rev_is2.py has extracted out/is2res):
  PYTHONPATH=. python3 scripts/revision/rev_is4.py <llm_dir> <rev_results.json> <rev_is2.json> <out_json>
"""
import json, sys, itertools
import numpy as np, pandas as pd
from scipy.stats import norm, kendalltau
LLM, R1J, R2J, OUTJ = sys.argv[1:5]
RES = "out/is2res"; REL = "release_data/predictions"; B = 2000
MAIN = ["tfidf", "berturk", "xlmr"]
fin = pd.read_csv("out/annotation_final.csv")
R1 = json.load(open(R1J)); R2 = json.load(open(R2J))
r4 = lambda v: None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 4)

def cmw(y, p, w, labels):
    k = len(labels); lm = {l: i for i, l in enumerate(labels)}
    yi = np.array([lm.get(v, -1) for v in y]); pi = np.array([lm.get(v, -1) for v in p]); ok = (yi >= 0) & (pi >= 0)
    return np.bincount(yi[ok] * k + pi[ok], weights=None if w is None else np.asarray(w)[ok], minlength=k * k).reshape(k, k).astype(float)
def prf(cm):
    r = {}
    for i in range(len(cm)):
        tp = cm[i, i]; pp = cm[:, i].sum(); ap = cm[i].sum()
        r[i] = (tp / pp if pp else np.nan, tp / ap if ap else np.nan, 0.0 if tp == 0 else 2 * tp / (pp + ap))
    return r
def wf1(y, p, w, labels): return float(np.mean([v[2] for v in prf(cmw(y, p, w, labels)).values()]))
def wacc(y, p, w): return float(np.sum(w * (np.asarray(y) == np.asarray(p))) / np.sum(w))
def rank(sc): return [m for m, _ in sorted(sc.items(), key=lambda kv: -kv[1])]
def _power(delta, se): z = abs(delta) / se if se > 0 else np.inf; return norm.cdf(z - 1.96) + norm.cdf(-z - 1.96)
def tau(r_a, r_b): return float(kendalltau([r_a.index(m) for m in MAIN], [r_b.index(m) for m in MAIN]).statistic)

def paper_pred(m, d, s):
    if m in ("berturk", "xlmr"): return pd.read_parquet(f"{REL}/faz4_transformers/predgold_{m}_{d}_s{s}.parquet").pred.values
    tag = "tfidf100k" if d == "winvoker" else "tfidf"
    return pd.read_parquet(f"{REL}/tfidf/predgold_{tag}_{d}_s{s}.parquet").pred.values
def e3_pred(m, d, s):
    if m == "tfidf": return paper_pred(m, d, s)
    return pd.read_parquet(f"{RES}/e3_{m}_{d}_s{s}/ep3_gold_{d}.parquet").pred.values

out = {"note": "Same estimators and resampling order as rev_analysis.py; 'paper' must reproduce rev_results.json.", "checks": {}}
for d in ("TMPR", "TMRD", "TRSAv1", "winvoker"):
    out[d] = {}
    gold = pd.read_parquet(f"out/splits/gold_{d}.parquet").reset_index(drop=True)
    gid = pd.read_csv(f"release_data/splits/gold_{d}.csv"); gold["item_id"] = gid.item_id.values
    f1 = fin[(fin.dataset == d) & fin.stratum.isin(["A", "R"])].drop_duplicates("item_id").set_index("item_id")
    gold["agree"] = f1.agree.loc[gold.item_id].values
    labels = sorted(pd.read_parquet(f"out/splits/{d}_s0.parquet").label.unique())
    y, yo, w, st, ag = gold.label.values, gold.orig_label.values, gold.weight.values, gold.stratum.values, gold.agree.values
    labs_o = sorted(set(yo)) if d == "winvoker" else labels
    lg = pd.read_parquet(f"{LLM}/{d}_gold.parquet").set_index("idx").loc[gold.index].pred.values
    CONFS = (("paper", paper_pred), ("e3_epoch3", e3_pred)) if d in ("TRSAv1", "winvoker") else (("paper", paper_pred),)
    for conf, fn in CONFS:
        o = out[d][conf] = {}
        PG = {m: [fn(m, d, s) for s in range(3)] for m in MAIN}; PGL = dict(PG, llm=[lg])
        dirty = R1[d]["dirty_f1"] if conf == "paper" else {m: R2["more_epochs"][d]["e3_epoch3"]["models"][m]["dirty"] for m in MAIN}
        def score(mask, truth, metric="f1", labs=labels):
            return {m: float(np.mean([wf1(truth[mask], a[mask], w[mask], labs) if metric == "f1" else wacc(truth[mask], a[mask], w[mask]) for a in arrs])) for m, arrs in PGL.items()}
        allm = np.ones(len(gold), bool)
        o["gold_f1"] = score(allm, y); o["gold_acc"] = score(allm, y, "acc")
        o["gold_perclass"] = {m: {labels[i]: [r4(np.nanmean([prf(cmw(y, a, w, labels))[i][k] for a in arrs])) for k in range(3)] for i in range(len(labels))} for m, arrs in PGL.items()}
        o["gold_pred_neutral_on_gold_neutral"] = {m: [int(((a == "neutral") & (y == "neutral")).sum()) for a in arrs] for m, arrs in PGL.items()}
        if d == "winvoker":
            pol = ["negative", "positive"]; pm = np.isin(y, pol)
            o["gold_polar_only_f1"] = {m: float(np.mean([wf1(y[pm], a[pm], w[pm], pol) for a in arrs])) for m, arrs in PGL.items()}
        o["rateable_origlabel_f1"] = score(allm, yo, labs=labs_o)
        o["gold_f1_R_only"] = score(st == "R", y); o["gold_acc_R_only"] = score(st == "R", y, "acc")
        o["gold_f1_agreed"] = score(ag, y); o["gold_acc_agreed"] = score(ag, y, "acc")
        o["origlabel_f1_agreed"] = score(ag, yo, labs=labs_o)
        o["dirty_f1"] = dirty
        o["rank"] = {k: rank({m: (o[k] if k != "dirty_f1" else dirty)[m] for m in MAIN}) for k in ["dirty_f1", "rateable_origlabel_f1", "gold_f1", "gold_f1_R_only", "gold_f1_agreed", "origlabel_f1_agreed"]}
        o["kendall_tau_vs_benchmark"] = {k: r4(tau(o["rank"]["dirty_f1"], o["rank"][k])) for k in o["rank"] if k != "dirty_f1"}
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
                p = float(min(1, 2 * min((df <= 0).mean() + 1 / B, (df >= 0).mean() + 1 / B))); bd = bench[a] - bench[b_]
                verdict = ("confirmed" if (lo > 0 or hi < 0) and np.sign(pt[a] - pt[b_]) == np.sign(bd) else "contradicted" if (bd < lo or bd > hi) else "inconclusive")
                r[f"{a}-{b_}"] = dict(bench_diff=r4(bd), gold_diff=r4(pt[a] - pt[b_]), ci=[r4(lo), r4(hi)], se=r4(se), p_boot=r4(p), mdd80=r4(2.8 * se),
                                      power_for_bench_diff=round(float(_power(bd, se)), 3), verdict=verdict)
            return r
        def summ(bt, pt, bench):
            order_b = rank(bench)
            return dict(ci={m: [r4(np.percentile(bt[m], 2.5)), r4(np.percentile(bt[m], 97.5))] for m in bt},
                        share_boot_rank_equals_benchmark=float(np.mean([rank({m: bt[m][k] for m in MAIN}) == order_b for k in range(B)])), pairs=pairs(bt, pt, bench))
        o["boot_gold"] = summ(boot(allm, y, labels), o["gold_f1"], dirty)
        o["boot_origlabel"] = summ(boot(allm, yo, labs_o), o["rateable_origlabel_f1"], dirty)
        o["boot_agreed"] = summ(boot(ag, y, labels), o["gold_f1_agreed"], dirty)
        # R-only pairs, separate generator (not in rev_analysis.py)
        rng = np.random.default_rng(1)
        o["boot_R_only"] = summ(boot(st == "R", y, labels), o["gold_f1_R_only"], dirty)
        print(d, conf, o["rank"], flush=True)
    # reproduction check of the 'paper' configuration against rev_results.json
    P, R = out[d]["paper"], R1[d]
    chk = {}
    for k in ("gold_f1", "gold_f1_R_only", "gold_f1_agreed", "origlabel_f1_agreed", "rateable_origlabel_f1"):
        chk[k] = bool(all(abs(P[k][m] - R[k][m]) < 1e-9 for m in R[k]))
    for bk in ("boot_gold", "boot_origlabel", "boot_agreed"):
        chk[bk] = bool(all(P[bk]["pairs"][p]["verdict"] == R[bk]["pairs"][p]["verdict"] and np.allclose(P[bk]["pairs"][p]["ci"], R[bk]["pairs"][p]["ci"], atol=1e-4) for p in R[bk]["pairs"])
                       and abs(P[bk]["share_boot_rank_equals_benchmark"] - R[bk]["share_boot_rank_equals_benchmark"]) < 1e-9)
    out["checks"][d] = chk
    if d not in ("TRSAv1", "winvoker"): print(d, chk, flush=True); continue
    # 3-epoch configuration against rev_is2.json
    E, E2 = out[d]["e3_epoch3"], R2["more_epochs"][d]["e3_epoch3"]
    chk["e3_gold_f1_vs_rev_is2"] = bool(all(abs(E["gold_f1"][m] - E2["models"][m]["gold"]) < 6e-5 for m in MAIN))
    chk["e3_boot_gold_vs_rev_is2"] = bool(all(E["boot_gold"]["pairs"][p]["verdict"] == E2["gold_pairs"][p]["verdict"] and np.allclose(E["boot_gold"]["pairs"][p]["ci"], E2["gold_pairs"][p]["ci"], atol=1e-4) for p in E2["gold_pairs"])
                                          and abs(E["boot_gold"]["share_boot_rank_equals_benchmark"] - E2["share_boot_rank_equals_benchmark"]) < 6e-4)
    out["checks"][d] = chk
    print(d, chk, flush=True)
json.dump(out, open(OUTJ, "w"), indent=1, ensure_ascii=False, default=lambda v: v.item() if hasattr(v, "item") else str(v))

# ------------------------------------------------------------------ benchmark-side quantities for the 3-epoch rows
from sklearn.metrics import f1_score
def test_pred(conf, m, d, s):
    if m == "tfidf" or conf == "paper":
        pre = "pred"
        if m in ("berturk", "xlmr"): return pd.read_parquet(f"{REL}/faz4_transformers/{pre}_{m}_{d}_s{s}.parquet").pred.values
        return pd.read_parquet(f"{REL}/tfidf/{pre}_{'tfidf100k' if d == 'winvoker' else 'tfidf'}_{d}_s{s}.parquet").pred.values
    return pd.read_parquet(f"{RES}/e3_{m}_{d}_s{s}/ep3_test.parquet").pred.values
bs = out["benchmark_side"] = {}
for d in ("TMPR", "TMRD", "TRSAv1", "winvoker"):
    confs = ("paper", "e3_epoch3") if d in ("TRSAv1", "winvoker") else ("paper",)
    bs[d] = {}
    for conf in confs:
        c = bs[d][conf] = {"models": {}}
        for m in MAIN:
            rows = []
            for s in range(3):
                x = pd.read_parquet(f"out/splits/{d}_s{0 if d == 'winvoker' else s}.parquet"); te = x[x.part == "test"]
                y = te.label.values; p = test_pred(conf, m, d, s); cl = (te.clean_drop_reason == "").values
                r = dict(dirty=f1_score(y, p, average="macro"), clean=f1_score(y[cl], p[cl], average="macro"), acc=(y == p).mean(), clean_acc=(y[cl] == p[cl]).mean(),
                         removed_share=1 - cl.mean(), acc_removed_all=(y[~cl] == p[~cl]).mean() if (~cl).any() else np.nan)
                for reason in ("exact_in_train", "neardup_in_train", "label_conflict"):
                    k = (te.clean_drop_reason == reason).values; r[f"acc_{reason}"] = (y[k] == p[k]).mean() if k.any() else np.nan
                if d == "winvoker":
                    labs = sorted(np.unique(y)); rv = ~te.source.isin(["wiki", "random"]).values
                    r["neutral_f1_full_test"] = f1_score(y, p, labels=labs, average=None)[labs.index("neutral")]
                    r["reviewonly_acc"] = (y[rv] == p[rv]).mean(); r["reviewonly_pred_neutral_share"] = (p[rv] == "neutral").mean()
                rows.append(r)
            T = pd.DataFrame(rows); c["models"][m] = {k: r4(T[k].mean()) for k in T}; c["models"][m]["dirty_sd"] = r4(T.dirty.std(ddof=1)); c["models"][m]["clean_sd"] = r4(T.clean.std(ddof=1))
        f = float(np.mean([c["models"][m]["removed_share"] for m in MAIN]))
        c["removed_share"] = r4(f)
        c["max_possible_acc_change"] = {m: r4(f / (1 - f) * max(c["models"][m]["acc"], 1 - c["models"][m]["acc"])) for m in MAIN}
        c["min_gap_dirty"] = r4(np.min(np.abs(np.diff(sorted(c["models"][m]["dirty"] for m in MAIN)))))
        c["max_abs_dirty_clean_change"] = r4(max(abs(c["models"][m]["clean"] - c["models"][m]["dirty"]) for m in MAIN))
        c["rank_dirty"] = rank({m: c["models"][m]["dirty"] for m in MAIN}); c["rank_clean"] = rank({m: c["models"][m]["clean"] for m in MAIN})
    if d in ("TRSAv1", "winvoker"):
        E2 = R2["more_epochs"][d]["e3_epoch3"]["models"]
        out["checks"][d]["e3_benchmark_vs_rev_is2"] = bool(all(abs(bs[d]["e3_epoch3"]["models"][m][k] - E2[m][k]) < 6e-5 for m in MAIN for k in ("dirty", "clean")))
    else:
        out["checks"][d]["benchmark_vs_rev_results"] = bool(all(abs(bs[d]["paper"]["models"][m]["dirty"] - R1[d]["dirty_clean"][m]["dirty"]) < 6e-5 for m in MAIN))
# all four models on the same 2,000 test items (seed 0), as rev_extra.py, with 3-epoch transformers where applicable
same = out["same_items_seed0"] = {}
for d in ("TMPR", "TMRD", "TRSAv1", "winvoker"):
    x = pd.read_parquet(f"out/splits/{d}_s0.parquet"); te = x[x.part == "test"]; lt = pd.read_parquet(f"{LLM}/{d}_test.parquet").set_index("idx")
    pos = te.index.get_indexer(lt.index); assert (pos >= 0).all()
    y = te.label.values[pos]; cl = (te.clean_drop_reason.values[pos] == "")
    r = {"n": int(len(pos)), "n_clean": int(cl.sum()), "llm": [r4(f1_score(y, lt.pred.values, average="macro")), r4(f1_score(y[cl], lt.pred.values[cl], average="macro"))]}
    conf = "e3_epoch3" if d in ("TRSAv1", "winvoker") else "paper"
    for m in MAIN:
        p = test_pred(conf, m, d, 0)[pos]; r[m] = [r4(f1_score(y, p, average="macro")), r4(f1_score(y[cl], p[cl], average="macro"))]
    same[d] = r
print(json.dumps(out["checks"], indent=0)); print(json.dumps(same)); print(json.dumps(bs, indent=0)[:6000])
json.dump(out, open(OUTJ, "w"), indent=1, ensure_ascii=False, default=lambda v: v.item() if hasattr(v, "item") else str(v))
