"""Revision job 2 (revision R1): analysis of the Colab GPU runs (faz4_r1_results.zip).
Run from repo root after tools/prepare_from_release.py, rev_is1.py (cached TF-IDF predictions in out/r1pred) and rev_third_corpus.py.
Usage: PYTHONPATH=. python3 scripts/revision/rev_is2.py <faz4_r1_results.zip> <faz4_r1_derlemler.zip> <annotation_items.parquet> <llm_dir> <rev_results.json> <out_json> [section ...]
Sections: checks epochs contamination neutral. Existing keys of <out_json> are kept."""
import contextlib, json, os, shutil, sys, zipfile, itertools
import numpy as np, pandas as pd
from scipy.stats import binomtest, fisher_exact, norm
from sklearn.metrics import f1_score, roc_auc_score
from auditkit import core

ZIPR, ZIPC, ITEMS, LLM, R1J, OUTJ = sys.argv[1:7]
SECT = sys.argv[7:] or ["checks", "epochs", "contamination", "neutral"]
RES = "out/is2res"
if os.path.isdir(ZIPR):                      # release_data/predictions/faz4_r1 (shipped run folders)
    shutil.copytree(ZIPR, RES, dirs_exist_ok=True)
elif not os.path.exists(f"{RES}/ozet.csv"):
    with zipfile.ZipFile(ZIPR) as z: z.extractall(RES)
REL = "release_data/predictions"; B = 2000
BERT = ["berturk", "xlmr"]; MAIN = ["tfidf", "berturk", "xlmr"]; L3 = ["negative", "neutral", "positive"]
out = json.load(open(OUTJ)) if os.path.exists(OUTJ) else {}
def save(): json.dump(out, open(OUTJ, "w"), indent=1, ensure_ascii=False, default=lambda v: v.item() if hasattr(v, "item") else str(v))
r4 = lambda v: None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 4)
def ci(a): return [r4(np.percentile(a, 2.5)), r4(np.percentile(a, 97.5))]
def rd(run, name, ep=1): return pd.read_parquet(f"{RES}/{run}/ep{ep}_{name}.parquet")
def split(d, s): return pd.read_parquet(f"out/splits/{d}_s{0 if d == 'winvoker' else s}.parquet")
GOLD = {d: pd.read_parquet(f"out/splits/gold_{d}.parquet").reset_index(drop=True) for d in ("TRSAv1", "winvoker", "TMRD")}
def paper(m, d, s, gold=False):
    pre = "predgold" if gold else "pred"
    if m in BERT: return pd.read_parquet(f"{REL}/faz4_transformers/{pre}_{m}_{d}_s{s}.parquet").pred.values
    tag = "tfidf100k" if d == "winvoker" else "tfidf"
    return pd.read_parquet(f"{REL}/tfidf/{pre}_{tag}_{d}_s{s}.parquet").pred.values
def cmw(y, p, w, labels):
    k = len(labels); lm = {l: i for i, l in enumerate(labels)}
    yi = np.array([lm.get(v, -1) for v in y]); pi = np.array([lm.get(v, -1) for v in p]); ok = (yi >= 0) & (pi >= 0)
    return np.bincount(yi[ok] * k + pi[ok], weights=None if w is None else np.asarray(w)[ok], minlength=k * k).reshape(k, k).astype(float)
def perclass(cm):
    tp = np.diag(cm); den = cm.sum(0) + cm.sum(1); return np.where(tp > 0, 2 * tp / np.maximum(den, 1e-12), 0.0)
def mf1(y, p, w, labels): return float(perclass(cmw(y, p, w, labels)).mean())
def wacc(y, p, w): return float(np.sum(w * (np.asarray(y) == np.asarray(p))) / np.sum(w))
def rank(sc): return [m for m, _ in sorted(sc.items(), key=lambda kv: -kv[1])]

# ------------------------------------------------------------------ 0. integrity + replica agreement
if "checks" in SECT:
    runs = sorted(r for r in os.listdir(RES) if os.path.isdir(f"{RES}/{r}"))
    o = out["integrity"] = {"n_runs": len(runs), "by_part": pd.Series([r.split("_")[0] for r in runs]).value_counts().to_dict(), "max_abs_f1_recompute_error": 0.0, "environment": {}, "n_train": {}}
    for r in runs:
        done = json.load(open(f"{RES}/{r}/done.json")); part, m, d, s = r.split("_"); s = int(s[1:])
        o["environment"][r] = {k: done.get(k) for k in ("torch", "transformers", "gpu", "minutes")}
        tr = pd.read_parquet(f"{RES}/{r}/train_rows.parquet").row.values
        o["n_train"][r] = int(len(tr)); assert len(tr) == done["n_train"] and len(np.unique(tr)) == len(tr)
        if part == "third": continue
        x = split(d, s); assert (x.part.values[tr] == "train").all(), r
        te = x[x.part == "test"]
        for ep in range(1, done["epochs"] + 1):
            j = json.load(open(f"{RES}/{r}/ep{ep}.json")); p = rd(r, "test", ep).pred.values
            assert len(p) == len(te)
            f = f1_score(te.label, p, average="macro"); o["max_abs_f1_recompute_error"] = max(o["max_abs_f1_recompute_error"], abs(f - j["dirty_f1"]))
    o["environment_versions"] = sorted({(v["torch"], v["transformers"], v["gpu"]) for v in o["environment"].values()})
    o["gpu_hours"] = r4(sum(v["minutes"] for v in o["environment"].values()) / 60)
    del o["environment"]
    rep = out["replica_vs_paper"] = {}
    for d in ("TRSAv1", "winvoker"):
        for m in BERT:
            rows = []
            for s in range(3):
                x = split(d, s); te = x[x.part == "test"]; y = te.label.values; g = GOLD[d]
                a, b = paper(m, d, s), rd(f"e1_{m}_{d}_s{s}", "test").pred.values
                ag, bg = paper(m, d, s, True), rd(f"e1_{m}_{d}_s{s}", f"gold_{d}").pred.values
                labs = sorted(x.label.unique())
                rows.append(dict(seed=s, test_agreement=r4((a == b).mean()), gold_agreement=r4((ag == bg).mean()),
                                 f1_paper=r4(f1_score(y, a, average="macro")), f1_retrain=r4(f1_score(y, b, average="macro")),
                                 gold_f1_paper=r4(mf1(g.label, ag, g.weight, labs)), gold_f1_retrain=r4(mf1(g.label, bg, g.weight, labs))))
            rep[f"{m}_{d}"] = {"per_seed": rows, "max_abs_f1_diff": r4(max(abs(z["f1_paper"] - z["f1_retrain"]) for z in rows)),
                               "mean_test_agreement": r4(np.mean([z["test_agreement"] for z in rows]))}
    save(); print("checks done", flush=True)

# ------------------------------------------------------------------ 1. more-epochs check
if "epochs" in SECT:
    CONF = {"paper": None, "retrain_1ep": ("e1", 1), "e3_epoch1": ("e3", 1), "e3_epoch2": ("e3", 2), "e3_epoch3": ("e3", 3)}
    def P(conf, m, d, s, gold=False):
        if m == "tfidf" or conf == "paper": return paper(m, d, s, gold)
        part, ep = CONF[conf]
        return rd(f"{part}_{m}_{d}_s{s}", f"gold_{d}" if gold else "test", ep).pred.values
    R1 = json.load(open(R1J))
    o = out["more_epochs"] = {"note": "TF-IDF is the released model in every configuration; 'paper' = released 1-epoch predictions; e3 = retrained with 3 epochs (TRSAv1 on 95% of the training split, 5% held out; winvoker same 100k sample)."}
    for d in ("TRSAv1", "winvoker"):
        o[d] = {}; g = GOLD[d]; y, w, st = g.label.values, g.weight.values, g.stratum.values
        labs = sorted(split(d, 0).label.unique()); lm = {l: i for i, l in enumerate(labs)}; K = len(labs)
        for conf in CONF:
            c = o[d][conf] = {"models": {}}
            PG = {m: [P(conf, m, d, s, True) for s in range(3)] for m in MAIN}
            for m in MAIN:
                per = []
                for s in range(3):
                    x = split(d, s); te = x[x.part == "test"]; yt = te.label.values; p = P(conf, m, d, s); cl = (te.clean_drop_reason == "").values
                    z = dict(dirty=mf1(yt, p, None, labs), clean=mf1(yt[cl], p[cl], None, labs), acc=(yt == p).mean(), clean_acc=(yt[cl] == p[cl]).mean(),
                             gold=mf1(y, PG[m][s], w, labs), gold_acc=wacc(y, PG[m][s], w), orig_on_gold_items=mf1(g.orig_label.values, PG[m][s], w, labs))
                    if d == "TRSAv1":
                        for reason in ("exact_in_train", "neardup_in_train", "label_conflict"):
                            k = (te.clean_drop_reason == reason).values; z[f"acc_{reason}"] = (yt[k] == p[k]).mean()
                        z["acc_removed_all"] = (yt[~cl] == p[~cl]).mean()
                    else:
                        rv = ~te.source.isin(["wiki", "random"]).values; nn = y == "neutral"
                        z["reviewonly_acc"] = (yt[rv] == p[rv]).mean(); z["reviewonly_pred_neutral_share"] = (p[rv] == "neutral").mean()
                        z["gold_neutral_found"] = int((PG[m][s][nn] == "neutral").sum())
                        pol = np.isin(y, ["negative", "positive"]); z["gold_polar_only_f1"] = mf1(y[pol], PG[m][s][pol], w[pol], ["negative", "positive"])
                    per.append(z)
                T = pd.DataFrame(per)
                c["models"][m] = {k: r4(T[k].mean()) for k in T}; c["models"][m]["dirty_sd"] = r4(T.dirty.std(ddof=1)); c["models"][m]["gold_sd"] = r4(T.gold.std(ddof=1))
                if d == "winvoker": c["models"][m]["gold_neutral_found_per_seed"] = [int(v) for v in T.gold_neutral_found]
            bench = {m: c["models"][m]["dirty"] for m in MAIN}; gold = {m: float(np.mean([mf1(y, a, w, labs) for a in PG[m]])) for m in MAIN}
            c["rank_benchmark"] = rank(bench); c["rank_clean"] = rank({m: c["models"][m]["clean"] for m in MAIN}); c["rank_gold"] = rank(gold)
            c["min_gap_benchmark"] = r4(np.min(np.abs(np.diff(sorted(bench.values())))))
            # gold pair verdicts (decision 5), identical resampling to rev_analysis.py
            rng = np.random.default_rng(0); idx = np.arange(len(g)); by = [idx[st == s] for s in ("A", "R")]
            yi = np.array([lm[v] for v in y]); PI = {m: [np.array([lm[v] for v in a]) for a in PG[m]] for m in MAIN}
            bt = {m: np.empty(B) for m in MAIN}
            for b in range(B):
                ii = np.concatenate([rng.choice(v, len(v)) for v in by])
                for m in MAIN:
                    bt[m][b] = np.mean([perclass(np.bincount(yi[ii] * K + a[ii], weights=w[ii], minlength=K * K).reshape(K, K).astype(float)).mean() for a in PI[m]])
            c["gold_f1_ci"] = {m: ci(bt[m]) for m in MAIN}
            c["share_boot_rank_equals_benchmark"] = r4(np.mean([rank({m: bt[m][k] for m in MAIN}) == c["rank_benchmark"] for k in range(B)]))
            c["gold_pairs"] = {}
            for a, b_ in itertools.combinations(MAIN, 2):
                df = bt[a] - bt[b_]; lo, hi = np.percentile(df, [2.5, 97.5]); bd = bench[a] - bench[b_]; gd = gold[a] - gold[b_]
                verdict = ("confirmed" if (lo > 0 or hi < 0) and np.sign(gd) == np.sign(bd) else "contradicted" if (bd < lo or bd > hi) else "inconclusive")
                mc = []
                for s in (0,):
                    ca, cb = PG[a][s] == y, PG[b_][s] == y; n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
                    x = split(d, s); yt = x[x.part == "test"].label.values
                    ta, tb = P(conf, a, d, s) == yt, P(conf, b_, d, s) == yt; m01, m10 = int((ta & ~tb).sum()), int((~ta & tb).sum())
                    mc = dict(benchmark_p=float(f"{binomtest(m01, m01 + m10).pvalue:.3g}"), gold_p=float(f"{binomtest(n01, n01 + n10).pvalue:.3g}") if n01 + n10 else 1.0)
                c["gold_pairs"][f"{a}-{b_}"] = dict(bench_diff=r4(bd), gold_diff=r4(gd), ci=[r4(lo), r4(hi)], verdict=verdict, mcnemar_seed0=mc)
            # seed-averaged benchmark pair differences, Poisson bootstrap over rows (as rev_is1.py)
            S = []
            for s in range(3):
                sf = 0 if d == "winvoker" else s
                sp = pd.read_csv(f"release_data/splits/{d}_s{sf}.csv.gz", keep_default_na=False); x = split(d, s); te = (x.part == "test").values
                S.append((sp.orig_idx.values[te], np.array([lm[v] for v in x.label.values[te]]), {m: np.array([lm[v] for v in P(conf, m, d, s)]) for m in MAIN}))
            ids = np.unique(np.concatenate([a[0] for a in S])); pos = [np.searchsorted(ids, a[0]) for a in S]
            def scores(W):
                r = {m: 0.0 for m in MAIN}
                for (oi, yy, PP), ps in zip(S, pos):
                    wt = W[ps]
                    for m in MAIN: r[m] += perclass(np.bincount(yy * K + PP[m], weights=wt, minlength=K * K).reshape(K, K)).mean() / 3
                return r
            rng = np.random.default_rng(0); bs = [scores(rng.poisson(1.0, len(ids)).astype(float)) for _ in range(B)]
            c["benchmark_pairs"] = {f"{a}-{b_}": dict(diff=r4(bench[a] - bench[b_]), ci=ci([z[a] - z[b_] for z in bs])) for a, b_ in itertools.combinations(MAIN, 2)}
            print(d, conf, c["rank_benchmark"], c["rank_gold"], flush=True)
        # reproduction check against first-round results
        chk = o[d]["paper"]["gold_pairs"]; ref = R1[d]["boot_gold"]["pairs"]
        o[d]["reproduces_first_round"] = {k: bool(chk[k]["verdict"] == ref[k]["verdict"] and np.allclose(chk[k]["ci"], ref[k]["ci"], atol=2e-4) and abs(chk[k]["gold_diff"] - ref[k]["gold_diff"]) < 2e-4) for k in ref}
        # pre-fixed criterion
        base = o[d]["paper"]; new = o[d]["e3_epoch3"]; thr = base["min_gap_benchmark"]
        o[d]["criterion"] = {"threshold_f1_change": thr,
            "i_benchmark_ranking_changed": base["rank_benchmark"] != new["rank_benchmark"],
            "ii_f1_change": {m: r4(new["models"][m]["dirty"] - base["models"][m]["dirty"]) for m in BERT},
            "ii_met": bool(any(abs(new["models"][m]["dirty"] - base["models"][m]["dirty"]) >= thr for m in BERT)),
            "ii_f1_change_vs_retrain_1ep": {m: r4(new["models"][m]["dirty"] - o[d]["retrain_1ep"]["models"][m]["dirty"]) for m in BERT},
            "iii_verdict_changes": {k: [base["gold_pairs"][k]["verdict"], new["gold_pairs"][k]["verdict"]] for k in base["gold_pairs"] if base["gold_pairs"][k]["verdict"] != new["gold_pairs"][k]["verdict"]}}
        o[d]["criterion"]["met"] = bool(o[d]["criterion"]["i_benchmark_ranking_changed"] or o[d]["criterion"]["ii_met"] or o[d]["criterion"]["iii_verdict_changes"])
        o[d]["val_loss_acc_seed_mean"] = {m: {f"epoch{e}": [r4(np.mean([json.load(open(f"{RES}/e3_{m}_{d}_s{s}/ep{e}.json"))[k] for s in range(3)])) for k in ("val_loss", "val_acc")] for e in (1, 2, 3)} for m in BERT}
        save(); print("epochs", d, o[d]["criterion"], flush=True)

# ------------------------------------------------------------------ 2. contamination (winvoker -> TMRD seed-0 test)
if "contamination" in SECT:
    import statsmodels.formula.api as smf
    tmall = split("TMRD", 0); mask_te = (tmall.part == "test").values
    tm = core.add_keys(tmall[mask_te].reset_index(drop=True)); y = tm.label.values; nw = tm.n_words.values
    wv = split("winvoker", 0); wtr = wv[wv.part == "train"]
    def keyset(df):
        k = df.text.map(core.fold); n = df.text.map(lambda u: len(core.normalize(u).split()))
        return set(k[n >= 4])
    in_full = (tm.k_fold.isin(keyset(wtr)) & (tm.n_words >= 4)).values
    subk = {}
    def pred_of(kind, m, s):
        if m == "tfidf":
            return pd.read_parquet(f"out/r1pred/{'wvfull' if kind == 'full' else f'wv100k_s{s}'}__tmrd.parquet").pred.values
        part = {"full": "full", "sub": "e1", "sub_e3": "e3"}[kind]
        return rd(f"{part}_{m}_winvoker_s{s}", "tmrd_all", 3 if kind == "sub_e3" else 1).pred.values[mask_te]
    for s in range(3):
        a = pd.read_parquet(f"{RES}/e1_berturk_winvoker_s{s}/train_rows.parquet").row.values
        b = pd.read_parquet(f"{RES}/e1_xlmr_winvoker_s{s}/train_rows.parquet").row.values
        assert np.array_equal(np.sort(a), np.sort(b))
        subk[s] = tm.k_fold.isin(keyset(wv.iloc[a])).values & in_full
        for part in ("e3",):
            c = pd.read_parquet(f"{RES}/{part}_berturk_winvoker_s{s}/train_rows.parquet").row.values
            assert np.array_equal(np.sort(a), np.sort(c))
    def block(p, mask):
        ex = p[mask] == "neutral"
        return dict(n=int(mask.sum()), neutral_excluded=int(ex.sum()), acc_excl_neutral=r4((p[mask][~ex] == y[mask][~ex]).mean()), acc_neutral_as_error=r4((p[mask] == y[mask]).mean()))
    def compare(p, a, b):
        res = {}
        for mode in ("excl_neutral", "neutral_as_error"):
            ka = a & (p != "neutral") if mode == "excl_neutral" else a; kb = b & (p != "neutral") if mode == "excl_neutral" else b
            ca, cb = (p[ka] == y[ka]), (p[kb] == y[kb]); p1, p2 = ca.mean(), cb.mean()
            rng = np.random.default_rng(0); bs = rng.binomial(len(ca), p1, 20000) / len(ca) - rng.binomial(len(cb), p2, 20000) / len(cb)
            df = pd.DataFrame({"correct": np.r_[ca, cb].astype(int), "grp": np.r_[np.ones(len(ca)), np.zeros(len(cb))].astype(int), "logw": np.log1p(np.r_[nw[ka], nw[kb]])})
            f = smf.logit("correct ~ grp + logw", df).fit(disp=0)
            res[mode] = dict(n_a=len(ca), n_b=len(cb), acc_a=r4(p1), acc_b=r4(p2), diff=r4(p1 - p2), ci=ci(bs),
                             p_fisher=float(f"{fisher_exact([[ca.sum(), len(ca) - ca.sum()], [cb.sum(), len(cb) - cb.sum()]]).pvalue:.3g}"),
                             odds_ratio_length_controlled=r4(np.exp(f.params["grp"])), or_ci=[r4(np.exp(v)) for v in f.conf_int().loc["grp"]], p_length_controlled=float(f"{f.pvalues['grp']:.3g}"))
        return res
    q = pd.qcut(nw, 4, labels=False, duplicates="drop")
    o = out["contamination"] = {"definition": "TMRD seed-0 test; overlap = ASCII-folded key of a >=4-word text also in the winvoker training split (same as rev_is1.py negative_control)",
                                "n_test": len(tm), "n_overlap": int(in_full.sum()), "n_nonoverlap": int((~in_full).sum()),
                                "n_overlap_in_subsample": [int(subk[s].sum()) for s in range(3)], "models": {}}
    N = len(tm)
    for m in ("tfidf", "berturk", "xlmr"):
        r = o["models"][m] = {"full": {}, "sub100k": {}, "did": {}}
        for s in range(1 if m == "tfidf" else 3):
            pf = pred_of("full", m, s)
            r["full"][f"s{s}"] = {"overlap": block(pf, in_full), "nonoverlap": block(pf, ~in_full), "overlap_vs_nonoverlap": compare(pf, in_full, ~in_full),
                "mixed_acc_excl_neutral": r4((pf[pf != "neutral"] == y[pf != "neutral"]).mean()),
                "gap_by_length_quartile": [r4((pf[(q == k) & in_full & (pf != 'neutral')] == y[(q == k) & in_full & (pf != 'neutral')]).mean() - (pf[(q == k) & ~in_full & (pf != 'neutral')] == y[(q == k) & ~in_full & (pf != 'neutral')]).mean()) for k in range(int(q.max()) + 1)]}
        for kind, nm in (("sub", "sub100k"),) + ((("sub_e3", "sub100k_e3"),) if m != "tfidf" else ()):
            r[nm] = {}
            for s in range(3):
                ps = pred_of(kind, m, s); ins = subk[s]; ab = in_full & ~subk[s]
                r[nm][f"s{s}"] = {"overlap_all": block(ps, in_full), "overlap_in_subsample": block(ps, ins), "overlap_absent": block(ps, ab), "nonoverlap": block(ps, ~in_full),
                                  "overlap_all_vs_nonoverlap": compare(ps, in_full, ~in_full), "insub_vs_nonoverlap": compare(ps, ins, ~in_full), "absent_vs_nonoverlap": compare(ps, ab, ~in_full)}
        # seed-averaged quantities with a joint item bootstrap
        nf = 1 if m == "tfidf" else 3
        CF = np.array([pred_of("full", m, min(s, nf - 1)) == y for s in range(3)], float)
        CS = np.array([pred_of("sub", m, s) == y for s in range(3)], float)
        def stat(ii):
            ov, no = ii[in_full[ii]], ii[~in_full[ii]]
            fg = CF[:, ov].mean() - CF[:, no].mean()
            sab = np.mean([CS[s, ii[(in_full & ~subk[s])[ii]]].mean() - CS[s, no].mean() for s in range(3)])
            sin = np.mean([CS[s, ii[subk[s][ii]]].mean() - CS[s, no].mean() for s in range(3)])
            did = np.mean([(CF[s, ii[(in_full & ~subk[s])[ii]]] - CS[s, ii[(in_full & ~subk[s])[ii]]]).mean() - (CF[s, no] - CS[s, no]).mean() for s in range(3)])
            gain_ab = np.mean([(CF[s, ii[(in_full & ~subk[s])[ii]]] - CS[s, ii[(in_full & ~subk[s])[ii]]]).mean() for s in range(3)])
            gain_no = np.mean([(CF[s, no] - CS[s, no]).mean() for s in range(3)])
            return np.array([CF[:, ov].mean(), CF[:, no].mean(), CF[:, ii].mean(), fg, CF[:, ii].mean() - CF[:, no].mean(), sab, sin, did, gain_ab, gain_no])
        keys = ["full_acc_overlap", "full_acc_nonoverlap", "full_acc_mixed", "full_overlap_minus_nonoverlap", "full_mixed_minus_nonoverlap",
                "sub_absent_minus_nonoverlap", "sub_insub_minus_nonoverlap", "did_gain_absent_minus_gain_nonoverlap", "gain_full_minus_sub_absent", "gain_full_minus_sub_nonoverlap"]
        pt = stat(np.arange(N)); rng = np.random.default_rng(0); bs = np.array([stat(rng.integers(0, N, N)) for _ in range(B)])
        r["seed_mean_neutral_as_error"] = {k: [r4(pt[i]), ci(bs[:, i])] for i, k in enumerate(keys)}
        if m != "tfidf":
            for mode in ("excl_neutral", "neutral_as_error"):
                F = [r["full"][f"s{s}"]["overlap_vs_nonoverlap"][mode] for s in range(3)]
                r[f"seed_mean_full_{mode}"] = {k: r4(np.mean([z[k] for z in F])) for k in ("acc_a", "acc_b", "diff", "odds_ratio_length_controlled")}
        print(m, r["seed_mean_neutral_as_error"], flush=True)
    save(); print("contamination done", flush=True)

# ------------------------------------------------------------------ 3. neutral reference
if "neutral" in SECT:
    g = GOLD["winvoker"]; y, w, st = g.label.values, g.weight.values, g.stratum.values; nn = y == "neutral"
    items = pd.read_parquet(ITEMS).reset_index(drop=True)
    it = ((items.dataset == "TRSAv1") & items.gold_final.isin(L3)).values
    tg = items[it].drop_duplicates("item_id"); itx = tg.index.values; ty = tg.gold_final.values; tn = ty == "neutral"
    tk = tg.text.map(core.normalize).values; tst = tg.stratum.values; gk = g.text.map(core.normalize).values
    def trainkeys(run, d, s):
        x = split(d, s); return set(x.k_norm.values[pd.read_parquet(f"{RES}/{run}/train_rows.parquet").row.values])
    def wvm(pred, pn, mask):
        r = {}
        for c in L3:
            tp = w[mask & (pred == c) & (y == c)].sum(); pp = w[mask & (pred == c)].sum(); ap = w[mask & (y == c)].sum()
            r[c] = dict(precision=r4(tp / pp) if pp else None, recall=r4(tp / ap) if ap else None, f1=r4(2 * tp / (pp + ap)) if pp + ap else 0.0)
        r["macro_f1"] = r4(np.mean([r[c]["f1"] for c in L3])); r["weighted_acc"] = r4(w[mask & (pred == y)].sum() / w[mask].sum())
        r["neutral_found"] = int((pred[mask & nn] == "neutral").sum()); r["neutral_total"] = int((mask & nn).sum())
        r["false_neutral_on_polar"] = int((pred[mask & ~nn] == "neutral").sum()); r["polar_total"] = int((mask & ~nn).sum())
        r["neutral_precision_unweighted"] = r4(r["neutral_found"] / (r["neutral_found"] + r["false_neutral_on_polar"])) if r["neutral_found"] + r["false_neutral_on_polar"] else None
        r["auc_pneutral"] = r4(roc_auc_score(nn[mask], pn[mask])) if pn is not None else None
        return r
    def avg(L):
        if isinstance(L[0], dict): return {k: avg([x[k] for x in L]) for k in L[0]}
        v = [x for x in L if x is not None]; return r4(np.mean(v)) if v else None
    SPEC = {}   # name -> list per seed of (run, set-ep)
    for m in BERT:
        SPEC[f"{m}_trsav1_1ep"] = [(f"e1_{m}_TRSAv1_s{s}", 1, "TRSAv1", s) for s in range(3)]
        SPEC[f"{m}_trsav1_3ep"] = [(f"e3_{m}_TRSAv1_s{s}", 3, "TRSAv1", s) for s in range(3)]
        SPEC[f"{m}_winvoker100k_1ep"] = [(f"e1_{m}_winvoker_s{s}", 1, "winvoker", s) for s in range(3)]
        SPEC[f"{m}_winvoker100k_3ep"] = [(f"e3_{m}_winvoker_s{s}", 3, "winvoker", s) for s in range(3)]
        SPEC[f"{m}_winvokerfull_1ep"] = [(f"full_{m}_winvoker_s{s}", 1, "winvoker", s) for s in range(3)]
    SPEC["berturk_third_vitamin"] = [(f"third_berturk_vitamin_s{s}", 1, None, s) for s in range(3)]
    SPEC["berturk_third_musteri"] = [(f"third_berturk_musteri_s{s}", 1, None, s) for s in range(3)]
    o = out["neutral_reference_gpu"] = {"winvoker_gold": {"n": len(g), "n_neutral": int(nn.sum())}, "trsav1_audited_items": {"n": len(tg), "n_neutral": int(tn.sum()), "n_polar": int((~tn).sum())}, "models": {}}
    PW, PNW, PT = {}, {}, {}
    for name, spec in SPEC.items():
        W, Wr, T = [], [], []; PW[name], PNW[name], PT[name] = [], [], []
        for run, ep, d, s in spec:
            a = rd(run, "gold_winvoker", ep); pred, pn = a.pred.values, a.p_neutral.values
            PW[name].append(pred); PNW[name].append(pn); W.append(wvm(pred, pn, np.ones(len(g), bool)))
            b = rd(run, "items", ep).iloc[itx]; q = b.pred.values; PT[name].append(q)
            seen = np.zeros(len(tg), bool)
            if d == "TRSAv1":
                keys = trainkeys(run, d, s); seen = np.array([k in keys for k in tk])
                in_wv = np.array([k in keys for k in gk]); z = wvm(pred, pn, ~in_wv); z["n_removed"] = int(in_wv.sum()); Wr.append(z)
            z = dict(neutral_found=int((q[tn] == "neutral").sum()), neutral_total=int(tn.sum()), neutral_recall=r4((q[tn] == "neutral").mean()),
                     polar_pred_neutral_share=r4((q[~tn] == "neutral").mean()), polar_acc=r4((q[~tn] == ty[~tn]).mean()),
                     auc_pneutral=r4(roc_auc_score(tn, b.p_neutral.values)),
                     neutral_found_by_stratum={k: int((q[tn & (tst == k)] == "neutral").sum()) for k in ("A", "R", "H", "E")},
                     neutral_total_by_stratum={k: int((tn & (tst == k)).sum()) for k in ("A", "R", "H", "E")},
                     n_neutral_seen_in_training=int((tn & seen).sum()), neutral_recall_unseen=r4((q[tn & ~seen] == "neutral").mean()))
            if d == "TRSAv1":
                x = split(d, s); te = x[x.part == "test"]; p = rd(run, "test", ep).pred.values
                z["test_neutral_labelled_recall"] = r4((p[te.label.values == "neutral"] == "neutral").mean()); z["test_pred_neutral_share"] = r4((p == "neutral").mean())
            if d is None:
                x = split("TRSAv1", 0); p = rd(run, "TRSAv1_all", ep).pred.values; assert len(p) == len(x)
                z["trsav1_all_neutral_labelled_pred_neutral"] = r4((p[x.label.values == "neutral"] == "neutral").mean()); z["trsav1_all_pred_neutral_share"] = r4((p == "neutral").mean())
            T.append(z)
        o["models"][name] = {"winvoker_gold": avg(W), "winvoker_gold_neutral_found_per_seed": [v["neutral_found"] for v in W],
                             "trsav1_items": avg(T), "trsav1_neutral_found_per_seed": [v["neutral_found"] for v in T]}
        if Wr: o["models"][name]["winvoker_gold_trsav1_train_texts_removed"] = avg(Wr)
    # released (paper) winvoker-trained transformers on winvoker gold
    for m in BERT:
        o["models"][f"{m}_winvoker100k_paper"] = {"winvoker_gold_neutral_found_per_seed": [int((paper(m, 'winvoker', s, True)[nn] == 'neutral').sum()) for s in range(3)],
                                                  "winvoker_gold": avg([wvm(paper(m, 'winvoker', s, True), None, np.ones(len(g), bool)) for s in range(3)])}
    # paired exact test on the gold-neutral items, per seed
    def paired(a, b, mask_y, A, Bm):
        res = []
        for s in range(3):
            u, v = A[a][s][mask_y] == "neutral", Bm[b][s][mask_y] == "neutral"; n01, n10 = int((u & ~v).sum()), int((~u & v).sum())
            res.append(dict(a_only=n01, b_only=n10, p_exact=float(f"{binomtest(n01, n01 + n10).pvalue:.3g}") if n01 + n10 else 1.0))
        return res
    o["paired_on_winvoker_gold_neutral"] = {f"{a}__vs__{b}": paired(a, b, nn, PW, PW) for m in BERT for a, b in ((f"{m}_trsav1_1ep", f"{m}_winvoker100k_1ep"), (f"{m}_trsav1_1ep", f"{m}_winvokerfull_1ep"))}
    o["paired_on_winvoker_gold_neutral"].update({f"{a}__vs__berturk_winvoker100k_1ep": paired(a, "berturk_winvoker100k_1ep", nn, PW, PW) for a in ("berturk_third_vitamin", "berturk_third_musteri")})
    o["paired_on_trsav1_gold_neutral"] = {f"{a}__vs__{b}": paired(a, b, tn, PT, PT) for a, b in (("berturk_third_vitamin", "berturk_winvoker100k_1ep"), ("berturk_third_musteri", "berturk_winvoker100k_1ep"), ("berturk_trsav1_1ep", "berturk_winvoker100k_1ep"), ("xlmr_trsav1_1ep", "xlmr_winvoker100k_1ep"))}
    # threshold-free comparison: AUC of p(neutral) on winvoker gold, stratified paired bootstrap
    al = np.arange(len(g)); rng = np.random.default_rng(0); by = [al[st == s] for s in "AR"]; reps = []
    for _ in range(B):
        ii = np.concatenate([rng.choice(v, len(v)) for v in by])
        if nn[ii].sum() not in (0, len(ii)): reps.append(ii)
    def aucm(name, ii): return float(np.mean([roc_auc_score(nn[ii], p[ii]) for p in PNW[name]]))
    boot = {name: np.array([aucm(name, ii) for ii in reps]) for name in SPEC}
    o["auc_winvoker_gold"] = {name: [r4(aucm(name, al)), ci(boot[name])] for name in SPEC}
    pairs = [(f"{m}_trsav1_1ep", f"{m}_winvoker100k_1ep") for m in BERT] + [(f"{m}_trsav1_1ep", f"{m}_winvokerfull_1ep") for m in BERT] + [(f"{m}_trsav1_3ep", f"{m}_winvoker100k_3ep") for m in BERT] + [(a, "berturk_winvoker100k_1ep") for a in ("berturk_third_vitamin", "berturk_third_musteri")]
    o["auc_differences"] = {f"{a}__minus__{b}": [r4(aucm(a, al) - aucm(b, al)), ci(boot[a] - boot[b])] for a, b in pairs}
    o["top20_by_pneutral_goldneutral_hits"] = {name: [int(nn[np.argsort(-p, kind="stable")[:20]].sum()) for p in PNW[name]] for name in SPEC}
    # item-level view of the 20 gold-neutral winvoker reviews
    lg = pd.read_parquet(f"{LLM}/winvoker_gold.parquet").set_index("idx").loc[g.index].pred.values
    maj = {name: sum((p[nn] == "neutral").astype(int) for p in PW[name]) >= 2 for name in SPEC}
    refs = ["berturk_trsav1_1ep", "xlmr_trsav1_1ep", "berturk_third_vitamin", "berturk_third_musteri"]
    cnt = sum(maj[n].astype(int) for n in refs)
    o["winvoker_gold_neutral_items"] = {"found_by_majority_of_seeds": {n: int(maj[n].sum()) for n in SPEC}, "llm_found": int((lg[nn] == "neutral").sum()),
                                        "reference_models": refs, "n_found_by_k_of_4_reference_models": {str(k): int((cnt == k).sum()) for k in range(5)}}
    # third corpus: rebuild the notebook's split to score its own test set (checks that cleaning replicates)
    STAR = {1: "negative", 2: "negative", 3: "neutral", 4: "positive", 5: "positive"}
    ann = pd.read_csv("out/annotation_final.csv")
    longk = [set(split(d, 0).text.map(core.fold)) for d in ("TRSAv1", "winvoker")]
    evk = set(items.text.map(core.fold)) | set(GOLD["TRSAv1"].text.map(core.fold)) | set(g.text.map(core.fold))
    o["third_corpus"] = {}
    with (zipfile.ZipFile(ZIPC) if os.path.exists(ZIPC) else contextlib.nullcontext()) as z:   # raw third-party corpora are optional
        for name in (("vitamin", "musteri") if z is not None else ()):
            x = pd.read_parquet(z.open(f"third_{name}_raw.parquet")).dropna(subset=["text"]).reset_index(drop=True)
            x["label"] = x.star.astype(int).map(STAR); x["k"] = x.text.map(core.fold); x = x[x.k != ""]
            x = x[x.groupby("k").label.transform("nunique") == 1]; x = x.drop_duplicates("k").reset_index(drop=True)
            lng = x.text.map(lambda u: len(core.normalize(u).split()) >= 4)
            drop = (lng & (x.k.isin(longk[0]) | x.k.isin(longk[1]))) | x.k.isin(evk)
            x = x[~drop].reset_index(drop=True)
            rep = json.load(open(f"{RES}/third_{name}_report.json")); assert len(x) == rep["n_final"], (len(x), rep["n_final"])
            per = []
            for s in range(3):
                te = x.groupby("label").sample(frac=0.2, random_state=s).sort_index(); rest = x.drop(te.index)
                k = min(rest.label.value_counts().min(), 100_000 // 3); tr = rest.groupby("label").sample(n=int(k), random_state=s)
                run = f"third_berturk_{name}_s{s}"; got = pd.read_parquet(f"{RES}/{run}/train_rows.parquet").row.values
                same = bool(np.array_equal(np.sort(got), np.sort(tr.index.values)))
                p = rd(run, "test").pred.values; assert len(p) == len(te)
                j = json.load(open(f"{RES}/{run}/ep1.json")); f = f1_score(te.label, p, average="macro")
                per.append(dict(seed=s, n_train=len(got), train_rows_reproduced=same, own_test_macro_f1=r4(f), matches_run_log=bool(abs(f - j["dirty_f1"]) < 1e-6),
                                own_test_recall={c: r4((p[te.label.values == c] == c).mean()) for c in L3}))
            o["third_corpus"][name] = {"cleaning": rep, "per_seed": per, "own_test_macro_f1": r4(np.mean([v["own_test_macro_f1"] for v in per])),
                                       "own_test_neutral_recall": r4(np.mean([v["own_test_recall"]["neutral"] for v in per]))}
    save(); print("neutral done", flush=True)
