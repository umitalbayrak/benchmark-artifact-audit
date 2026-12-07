"""Revision job 1 (revision R1): remaining CPU analyses. Run from repo root after tools/prepare_from_release.py.
Usage: PYTHONPATH=. python3 scripts/revision/rev_is1.py <llm_dir> <out_json> [section ...]
Sections: negcontrol neutral_reverse bench_pairs llm_gold   (IMDB leakage: rev_imdb_leak.py)
Existing keys of <out_json> are kept, so sections can be run one at a time."""
import json, sys, itertools, os
import numpy as np, pandas as pd
from scipy.stats import binomtest, fisher_exact, norm
from sklearn.metrics import roc_auc_score
from auditkit import core
from auditkit.models import tfidf_lr

LLM, OUTJ, SECT = sys.argv[1], sys.argv[2], sys.argv[3:] or ["negcontrol", "neutral_reverse", "bench_pairs", "llm_gold"]
REL = "release_data/predictions"; PR = "out/r1pred"; os.makedirs(PR, exist_ok=True)
DS = ["TMPR", "TMRD", "TRSAv1", "winvoker"]; MAIN = ["tfidf", "berturk", "xlmr"]; B = 2000
out = json.load(open(OUTJ)) if os.path.exists(OUTJ) else {}
def save(): json.dump(out, open(OUTJ, "w"), indent=1, ensure_ascii=False, default=lambda v: v.item() if hasattr(v, "item") else str(v))
r4 = lambda v: round(float(v), 4)
def ci(a): return [r4(np.percentile(a, 2.5)), r4(np.percentile(a, 97.5))]
def preds(m, d, s, gold=False):
    pre = "predgold" if gold else "pred"
    if m in ("berturk", "xlmr"): return pd.read_parquet(f"{REL}/faz4_transformers/{pre}_{m}_{d}_s{s}.parquet").pred.values
    tag = "tfidf100k" if d == "winvoker" else "tfidf"
    return pd.read_parquet(f"{REL}/tfidf/{pre}_{tag}_{d}_s{s}.parquet").pred.values
def fit_predict(name, train, targets):
    """Fit TF-IDF+LR once; cache predictions and class probabilities for each target frame."""
    paths = {t: f"{PR}/{name}__{t}.parquet" for t in targets}
    if not all(os.path.exists(p) for p in paths.values()):
        m = tfidf_lr().fit(train.text, train.label)
        for t, df in targets.items():
            P = m.predict_proba(df.text)
            r = pd.DataFrame(P, columns=[f"p_{c}" for c in m.classes_]); r["pred"] = m.classes_[P.argmax(1)]
            r.to_parquet(paths[t], index=False)
        print("fit", name, flush=True)
    return {t: pd.read_parquet(p) for t, p in paths.items()}

wv = pd.read_parquet("out/splits/winvoker_s0.parquet")
wtr = wv[wv.part == "train"]
def sub100k(s): return wtr.groupby("label").sample(frac=100_000 / len(wtr), random_state=s)
GOLD = {d: pd.read_parquet(f"out/splits/gold_{d}.parquet").reset_index(drop=True) for d in DS}

# ------------------------------------------------------------------ 1. negative control
if "negcontrol" in SECT:
    import statsmodels.formula.api as smf
    tm = core.add_keys(pd.read_parquet("out/splits/TMRD_s0.parquet").query("part == 'test'").reset_index(drop=True))
    def keyset(df):
        k = df.text.map(core.fold); n = df.k_norm.str.split().str.len()
        return set(k[n >= 4])
    in_full = (tm.k_fold.isin(keyset(wtr)) & (tm.n_words >= 4)).values
    full = fit_predict("wvfull", wtr, {"tmrd": tm, "wvgold": GOLD["winvoker"]})
    o = out["negative_control"] = {"definition": "TMRD seed-0 test; overlap = ASCII-folded key of a text with >=4 words also in the winvoker training split",
        "n_test": len(tm), "n_overlap": int(in_full.sum()), "n_nonoverlap": int((~in_full).sum()), "n_winvoker_train": len(wtr), "seeds": {}}
    y = tm.label.values
    def acc_block(pred, mask):
        ex = pred[mask] == "neutral"
        return dict(n=int(mask.sum()), neutral_excluded=int(ex.sum()),
                    acc_excl_neutral=r4((pred[mask][~ex] == y[mask][~ex]).mean()), acc_neutral_as_error=r4((pred[mask] == y[mask]).mean()))
    def compare(pred, a, b, seed=0):
        res = {}
        for mode in ("excl_neutral", "neutral_as_error"):
            ka = a & (pred != "neutral") if mode == "excl_neutral" else a
            kb = b & (pred != "neutral") if mode == "excl_neutral" else b
            ca, cb = (pred[ka] == y[ka]), (pred[kb] == y[kb])
            p1, p2 = ca.mean(), cb.mean(); pool = (ca.sum() + cb.sum()) / (len(ca) + len(cb))
            z = (p1 - p2) / np.sqrt(pool * (1 - pool) * (1 / len(ca) + 1 / len(cb)))
            rng = np.random.default_rng(seed)
            bs = rng.binomial(len(ca), p1, 20000) / len(ca) - rng.binomial(len(cb), p2, 20000) / len(cb)
            df = pd.DataFrame({"correct": np.r_[ca, cb].astype(int), "grp": np.r_[np.ones(len(ca)), np.zeros(len(cb))].astype(int),
                               "logw": np.log1p(np.r_[tm.n_words.values[ka], tm.n_words.values[kb]])})
            f = smf.logit("correct ~ grp + logw", df).fit(disp=0)
            res[mode] = dict(n_a=len(ca), n_b=len(cb), acc_a=r4(p1), acc_b=r4(p2), diff=r4(p1 - p2), ci=ci(bs),
                             p_ztest=r4(2 * norm.sf(abs(z))), p_fisher=r4(fisher_exact([[ca.sum(), len(ca) - ca.sum()], [cb.sum(), len(cb) - cb.sum()]]).pvalue),
                             odds_ratio_length_controlled=r4(np.exp(f.params["grp"])), p_length_controlled=float(f"{f.pvalues['grp']:.3g}"))
        return res
    pf = full["tmrd"].pred.values
    o["full_model"] = {"overlap": acc_block(pf, in_full), "nonoverlap": acc_block(pf, ~in_full), "overlap_vs_nonoverlap": compare(pf, in_full, ~in_full),
                       "mixed_acc_excl_neutral": r4((pf[pf != "neutral"] == y[pf != "neutral"]).mean()), "neutral_excluded_total": int((pf == "neutral").sum())}
    for s in (0, 1, 2):
        sub = sub100k(s)
        ps = fit_predict(f"wv100k_s{s}", sub, {"tmrd": tm, "wvgold": GOLD["winvoker"]})["tmrd"].pred.values
        in_sub = in_full & tm.k_fold.isin(keyset(sub)).values
        absent = in_full & ~in_sub
        z = o["seeds"][f"s{s}"] = {"n_train": len(sub), "n_overlap_in_subsample": int(in_sub.sum()), "n_overlap_absent": int(absent.sum()),
             "share_overlap_in_subsample": r4(in_sub.sum() / in_full.sum()),
             "sub_model": {"overlap_all": acc_block(ps, in_full), "overlap_in_subsample": acc_block(ps, in_sub), "overlap_absent": acc_block(ps, absent), "nonoverlap": acc_block(ps, ~in_full),
                           "overlap_all_vs_nonoverlap": compare(ps, in_full, ~in_full),
                           "absent_vs_nonoverlap": compare(ps, absent, ~in_full), "insub_vs_nonoverlap": compare(ps, in_sub, ~in_full)},
             "full_model_same_groups": {"overlap_absent": acc_block(pf, absent), "overlap_in_subsample": acc_block(pf, in_sub),
                                        "absent_vs_nonoverlap": compare(pf, absent, ~in_full)}}
        # paired difference-in-differences: gain of full over subsample model, absent-overlap minus non-overlap (neutral = error)
        gain = (pf == y).astype(float) - (ps == y).astype(float)
        ga, gn = gain[absent], gain[~in_full]; rng = np.random.default_rng(s)
        bs = [rng.choice(ga, len(ga)).mean() - rng.choice(gn, len(gn)).mean() for _ in range(10000)]
        z["did_full_minus_sub"] = dict(gain_overlap_absent=r4(ga.mean()), gain_nonoverlap=r4(gn.mean()), difference=r4(ga.mean() - gn.mean()), ci=ci(bs))
    S = o["seeds"].values()
    g = lambda f: r4(np.mean([f(z) for z in S]))
    o["seed_mean"] = {"n_overlap_in_subsample": g(lambda z: z["n_overlap_in_subsample"]),
        **{f"acc_{k}_{mode}": g(lambda z, k=k, mode=mode: z["sub_model"][k][mode]) for k in ("overlap_all", "overlap_in_subsample", "overlap_absent", "nonoverlap") for mode in ("acc_excl_neutral", "acc_neutral_as_error")},
        "neutral_excluded_overlap_absent": g(lambda z: z["sub_model"]["overlap_absent"]["neutral_excluded"]),
        "neutral_excluded_nonoverlap": g(lambda z: z["sub_model"]["nonoverlap"]["neutral_excluded"]),
        "diff_absent_vs_nonoverlap_excl_neutral": g(lambda z: z["sub_model"]["absent_vs_nonoverlap"]["excl_neutral"]["diff"]),
        "diff_absent_vs_nonoverlap_neutral_as_error": g(lambda z: z["sub_model"]["absent_vs_nonoverlap"]["neutral_as_error"]["diff"]),
        "did_difference": g(lambda z: z["did_full_minus_sub"]["difference"])}
    save(); print("negcontrol done", flush=True)

# ------------------------------------------------------------------ 2. neutral reference, reverse direction
if "neutral_reverse" in SECT:
    g = GOLD["winvoker"]; y, w = g.label.values, g.weight.values; L = ["negative", "neutral", "positive"]
    gk = g.text.map(core.normalize)
    def metrics(P, mask):
        pred = P.pred.values; r = {}
        for c in L:
            tp = w[mask & (pred == c) & (y == c)].sum(); pp = w[mask & (pred == c)].sum(); ap = w[mask & (y == c)].sum()
            r[c] = dict(precision=float(tp / pp) if pp else None, recall=float(tp / ap) if ap else None, f1=float(2 * tp / (pp + ap)) if pp + ap else 0.0,
                        n_gold=int((mask & (y == c)).sum()), n_pred=int((mask & (pred == c)).sum()), n_correct=int((mask & (pred == c) & (y == c)).sum()))
        r["macro_f1"] = float(np.mean([r[c]["f1"] for c in L])); r["weighted_acc"] = float(w[mask & (pred == y)].sum() / w[mask].sum())
        r["pred_neutral_share_w"] = float(w[mask & (pred == "neutral")].sum() / w[mask].sum())
        r["auc_pneutral_goldneutral_vs_rest"] = float(roc_auc_score(y[mask] == "neutral", P.p_neutral.values[mask]))
        nn = mask & (y == "neutral")
        r["neutral_found"] = int((pred[nn] == "neutral").sum()); r["neutral_total"] = int(nn.sum())
        r["neutral_found_by_stratum"] = {s: [int((pred[nn & (g.stratum.values == s)] == "neutral").sum()), int((nn & (g.stratum.values == s)).sum())] for s in "AR"}
        r["pred_on_gold_neutral"] = pd.Series(pred[nn]).value_counts().to_dict()
        r["false_neutral_on_polar"] = [int((pred[mask & (y != "neutral")] == "neutral").sum()), int((mask & (y != "neutral")).sum())]
        return r
    def avg(lst):
        if isinstance(lst[0], dict):
            keys = set().union(*[x.keys() for x in lst]); return {k: avg([x.get(k, 0) for x in lst]) for k in sorted(keys)}
        if isinstance(lst[0], list): return [avg([x[i] for x in lst]) for i in range(len(lst[0]))]
        v = [x for x in lst if x is not None]; return r4(np.mean(v)) if v else None
    repro = {}
    runs = {"trsav1_model": [], "trsav1_model_overlap_removed": [], "winvoker100k_model": []}; extra = {}
    ann = pd.read_csv("out/annotation_final.csv")
    t = ann[ann.dataset == "TRSAv1"].drop_duplicates("item_id"); tg = t[t.gold_final.isin(L)].reset_index(drop=True)
    cross = {}
    for s in (0, 1, 2):
        x = pd.read_parquet(f"out/splits/TRSAv1_s{s}.parquet"); tr = x[x.part == "train"]; te = x[x.part == "test"].reset_index(drop=True)
        tr = tr[~tr.k_norm.isin(set(t.k_norm))]   # all TRSAv1 annotated texts (incl. H, E) out of training
        in_tr = gk.isin(set(tr.k_norm)).values
        a = fit_predict(f"trsav1_s{s}", tr, {"wvgold": g, "tgold": tg, "ttest": te})
        runs["trsav1_model"].append(metrics(a["wvgold"], np.ones(len(g), bool)))
        runs["trsav1_model_overlap_removed"].append(metrics(a["wvgold"], ~in_tr))
        extra[f"s{s}"] = dict(n_train=len(tr), wv_gold_texts_in_trsav1_train=int(in_tr.sum()), of_which_gold_neutral=int((in_tr & (y == "neutral")).sum()),
                              neutral_found=runs["trsav1_model"][-1]["neutral_found"])
        tm_ = core.add_keys(pd.read_parquet("out/splits/TMRD_s0.parquet").query("part == 'test'").reset_index(drop=True))
        names = ("wvgold", "tmrd", "tgold", "ttest")
        if not all(os.path.exists(f"{PR}/wv100k_s{s}__{n_}.parquet") for n_ in names):   # negcontrol cached only two targets
            for n_ in names:
                if os.path.exists(f"{PR}/wv100k_s{s}__{n_}.parquet"): os.remove(f"{PR}/wv100k_s{s}__{n_}.parquet")
        W = fit_predict(f"wv100k_s{s}", sub100k(s), {"wvgold": g, "tmrd": tm_, "tgold": tg, "ttest": te})
        # winvoker gold: use the released predictions (the model reported in the paper); the refit is only used for probabilities
        rel = preds("tfidf", "winvoker", s, True)
        repro.setdefault("winvoker100k_refit_vs_released_on_wv_gold", []).append(r4((W["wvgold"].pred.values == rel).mean()))
        repro.setdefault("trsav1_refit_vs_released_on_trsav1_test", []).append(r4((a["ttest"].pred.values == preds("tfidf", "TRSAv1", s)).mean()))
        Wg = W["wvgold"].assign(pred=rel)
        runs["winvoker100k_model"].append(metrics(Wg, np.ones(len(g), bool)))
        for nm, P in (("trsav1_model", a), ("winvoker100k_model", W)):
            tn = tg.gold_final.values == "neutral"; pt = P["tgold"].pred.values; pe = P["ttest"].pred.values
            cross.setdefault(nm, []).append(dict(
                trsav1_gold_neutral_found=int((pt[tn] == "neutral").sum()), trsav1_gold_neutral_total=int(tn.sum()), trsav1_gold_neutral_recall=float((pt[tn] == "neutral").mean()),
                trsav1_gold_polar_pred_neutral_share=float((pt[~tn] == "neutral").mean()),
                trsav1_test_neutral_labeled_recall=float((pe[te.label.values == "neutral"] == "neutral").mean()),
                trsav1_test_pred_neutral_share=float((pe == "neutral").mean())))
    full = fit_predict("wvfull", wtr, {"wvgold": g, "tmrd": core.add_keys(pd.read_parquet("out/splits/TMRD_s0.parquet").query("part == 'test'").reset_index(drop=True))})
    o = out["neutral_reference_reverse"] = {"eval_set": "winvoker gold set (design-weighted, rateable A+R items)", "n_gold": len(g),
        "gold_class_counts": g.label.value_counts().to_dict(), "gold_neutral_weighted_share": r4(w[y == "neutral"].sum() / w.sum()),
        "models_seed_mean": {k: avg(v) for k, v in runs.items()}, "winvoker_full_model": avg([metrics(full["wvgold"], np.ones(len(g), bool))]),
        "per_seed_neutral_found": {k: [x["neutral_found"] for x in v] for k, v in runs.items()}, "trsav1_training": extra,
        "on_trsav1": {k: avg(v) for k, v in cross.items()}}
    # paired test on the gold-neutral items, per seed
    nn = y == "neutral"; mc = {}
    for s in (0, 1, 2):
        a = pd.read_parquet(f"{PR}/trsav1_s{s}__wvgold.parquet").pred.values[nn] == "neutral"
        b = preds("tfidf", "winvoker", s, True)[nn] == "neutral"
        n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
        mc[f"s{s}"] = dict(trsav1_only=n01, winvoker_only=n10, p_exact=float(f"{binomtest(n01, n01 + n10).pvalue:.3g}") if n01 + n10 else 1.0)
    o["mcnemar_on_gold_neutral"] = mc
    o["refit_agreement"] = repro
    # LLM on the same items
    lg = pd.read_parquet(f"{LLM}/winvoker_gold.parquet").set_index("idx").loc[g.index].pred.values
    o["llm_neutral_found"] = [int((lg[nn] == "neutral").sum()), int(nn.sum())]
    # item-level overlap between LLM and TRSAv1-trained model
    votes = sum((pd.read_parquet(f"{PR}/trsav1_s{s}__wvgold.parquet").pred.values[nn] == "neutral").astype(int) for s in (0, 1, 2))
    o["gold_neutral_items"] = {"found_by_trsav1_all_seeds": int((votes == 3).sum()), "found_by_trsav1_any_seed": int((votes > 0).sum()),
                               "found_by_llm_and_trsav1_majority": int(((lg[nn] == "neutral") & (votes >= 2)).sum()),
                               "found_by_neither_llm_nor_any_trsav1_seed": int(((lg[nn] != "neutral") & (votes == 0)).sum())}
    save(); print("neutral_reverse done", flush=True)

# ------------------------------------------------------------------ 3. seed-averaged pairwise differences on the benchmark test
if "bench_pairs" in SECT:
    out["benchmark_pairs"] = {"method": "per-seed test predictions; difference averaged over 3 seeds; CI from 2,000 Poisson bootstrap resamples of benchmark rows (a row keeps one weight across the seeds in which it is tested)"}
    for d in DS:
        labels = None; S = []
        for s in (0, 1, 2):
            sf = 0 if d == "winvoker" else s
            sp = pd.read_csv(f"release_data/splits/{d}_s{sf}.csv.gz", keep_default_na=False)
            x = pd.read_parquet(f"out/splits/{d}_s{sf}.parquet"); assert len(sp) == len(x) and (sp.part.values == x.part.values).all()
            te = (x.part == "test").values; labels = labels or sorted(x.label.unique()); lm = {l: i for i, l in enumerate(labels)}
            y = x.label.values[te]; yi = np.array([lm[v] for v in y]); P = {}
            for m in MAIN:
                p = preds(m, d, s); P[m] = np.array([lm[v] for v in p])
            S.append((sp.orig_idx.values[te], yi, P))
        ids = np.unique(np.concatenate([a[0] for a in S])); pos = [np.searchsorted(ids, a[0]) for a in S]; K = len(labels)
        def scores(W):
            r = {m: np.zeros(2) for m in MAIN}
            for (oi, yi, P), ps in zip(S, pos):
                wt = W[ps]
                for m in MAIN:
                    cm = np.bincount(yi * K + P[m], weights=wt, minlength=K * K).reshape(K, K)
                    tp = np.diag(cm); den = cm.sum(0) + cm.sum(1)
                    r[m] += np.array([np.mean(np.where(tp > 0, 2 * tp / np.maximum(den, 1), 0.0)), tp.sum() / cm.sum()]) / 3
            return r
        pt = scores(np.ones(len(ids))); rng = np.random.default_rng(0)
        bs = [scores(rng.poisson(1.0, len(ids)).astype(float)) for _ in range(B)]
        o = out["benchmark_pairs"][d] = {"n_test_per_seed": [len(a[1]) for a in S], "n_unique_rows": len(ids),
             "models": {m: {"macro_f1": r4(pt[m][0]), "acc": r4(pt[m][1]), "macro_f1_ci": ci([b[m][0] for b in bs]), "acc_ci": ci([b[m][1] for b in bs])} for m in MAIN}, "pairs": {}}
        for a, b in itertools.combinations(MAIN, 2):
            rec = {}
            for k, nm in enumerate(("macro_f1", "acc")):
                df = np.array([z[a][k] - z[b][k] for z in bs])
                rec[nm] = dict(diff=r4(pt[a][k] - pt[b][k]), ci=ci(df), p_boot=r4(min(1, 2 * min((df <= 0).mean() + 1 / B, (df >= 0).mean() + 1 / B))))
            per = []
            for (oi, yi, P) in S:
                ca, cb = P[a] == yi, P[b] == yi; n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
                f = []
                for m in (a, b):
                    cm = np.bincount(yi * K + P[m], minlength=K * K).reshape(K, K); tp = np.diag(cm); f.append(np.mean(2 * tp / np.maximum(cm.sum(0) + cm.sum(1), 1)))
                per.append(dict(macro_f1_diff=r4(f[0] - f[1]), acc_diff=r4(ca.mean() - cb.mean()), a_only=n01, b_only=n10, p_mcnemar=float(f"{binomtest(n01, n01 + n10).pvalue:.3g}")))
            rec["per_seed"] = per
            rec["same_sign_all_seeds"] = bool(len({np.sign(z["macro_f1_diff"]) for z in per}) == 1)
            rec["n_seeds_mcnemar_p_below_05"] = int(sum(z["p_mcnemar"] < 0.05 for z in per))
            o["pairs"][f"{a}-{b}"] = rec
        save(); print("bench", d, flush=True)

# ------------------------------------------------------------------ 4. LLM labels vs human gold on audited items
if "llm_gold" in SECT:
    o = out["llm_vs_gold"] = {"model": "Qwen3-8B zero-shot (predictions on the A+R gold sets)", "scope": "rateable items of strata A and R; weights N/n"}
    pooled = []
    for d in DS:
        g = GOLD[d]; lg = pd.read_parquet(f"{LLM}/{d}_gold.parquet").set_index("idx").loc[g.index].pred.values
        z = g.assign(llm=lg, ds=d); pooled.append(z)
    pooled = pd.concat(pooled, ignore_index=True)
    def block(z, boot=True):
        y, o_, p, w, st = z.label.values, z.orig_label.values, z.llm.values, z.weight.values, z.stratum.values
        err = y != o_
        def stats(ii):
            e, ww, yy, oo, pp = err[ii], w[ii], y[ii], o_[ii], p[ii]
            sh = lambda num, den: float(ww[num].sum() / ww[den].sum()) if ww[den].sum() else np.nan
            flag = pp != oo
            return dict(on_errors_llm_equals_gold=sh(e & (pp == yy), e), on_errors_llm_equals_original=sh(e & (pp == oo), e), on_errors_llm_other=sh(e & (pp != yy) & (pp != oo), e),
                        on_correct_llm_disagrees=sh(~e & flag, ~e), flag_precision_label_is_wrong=sh(flag & e, flag), flag_precision_llm_equals_gold=sh(flag & (pp == yy), flag),
                        accuracy_original_labels=sh(yy == oo, np.ones(len(ww), bool)), accuracy_llm_labels=sh(pp == yy, np.ones(len(ww), bool)),
                        accuracy_change_llm_minus_original=sh(pp == yy, np.ones(len(ww), bool)) - sh(yy == oo, np.ones(len(ww), bool)))
        pt = stats(np.arange(len(z)))
        r = {"n_rateable": len(z), "n_errors": int(err.sum()), "n_correct_labels": int((~err).sum()),
             "raw": {"errors_llm_equals_gold": int((err & (p == y)).sum()), "errors_llm_equals_original": int((err & (p == o_)).sum()), "errors_llm_other": int((err & (p != y) & (p != o_)).sum()),
                     "correct_llm_disagrees": int((~err & (p != o_)).sum()), "llm_disagrees_total": int((p != o_).sum()), "llm_disagrees_and_label_wrong": int((err & (p != o_)).sum()),
                     "original_equals_gold": int((~err).sum()), "llm_equals_gold": int((p == y).sum())},
             "weighted": {k: (None if np.isnan(v) else r4(v)) for k, v in pt.items()}}
        r["by_stratum_raw"] = {s: {"n_errors": int((err & (st == s)).sum()), "errors_llm_equals_gold": int((err & (p == y) & (st == s)).sum()),
                                   "n_correct": int((~err & (st == s)).sum()), "correct_llm_disagrees": int((~err & (p != o_) & (st == s)).sum())} for s in "AR"}
        if boot:
            rng = np.random.default_rng(0); by = [np.where((z.ds.values == d) & (st == s))[0] for d in z.ds.unique() for s in "AR"]
            bs = [stats(np.concatenate([rng.choice(v, len(v)) for v in by])) for _ in range(B)]
            r["ci"] = {k: ci([b[k] for b in bs if not np.isnan(b[k])]) for k in pt}
        return r
    def types(z):
        e = z[z.label != z.orig_label]; res = []
        for (a, b), q in e.groupby(["orig_label", "label"]):
            res.append(dict(original=a, gold=b, n=len(q), llm_equals_gold=int((q.llm == b).sum()), llm_equals_original=int((q.llm == a).sum()), llm_other=int(((q.llm != a) & (q.llm != b)).sum()),
                            weighted_share_llm_equals_gold=r4(q.weight[q.llm == b].sum() / q.weight.sum())))
        return sorted(res, key=lambda r: -r["n"])
    for d in DS:
        z = pooled[pooled.ds == d].reset_index(drop=True); o[d] = block(z); o[d]["by_error_type"] = types(z)
    o["pooled_counts"] = block(pooled, boot=False)["raw"]
    o["pooled_by_error_type_counts"] = [{k: v for k, v in r.items() if not k.startswith("weighted")} for r in types(pooled)]
    # H stratum and semantic-conflict pairs are outside the gold sets: no zero-shot predictions are available unless the text also sits in A/R
    save(); print("llm_gold done", flush=True)
