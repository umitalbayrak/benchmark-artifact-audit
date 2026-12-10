"""Supplementary Tables S1-S14 of the revised paper, computed from the shared predictions and result files.

Usage (repo root, after tools/prepare_from_release.py):
    PYTHONPATH=. python scripts/revision/make_supplement_tables.py <out_dir> [<json_dir>]
<json_dir> holds rev_results.json, rev_is1.json, rev_is2.json, rev_is4.json and rev_is7c.json (default: release_data/results/revision).
Writes <out_dir>/supplement_tables.json (titles, headers, formatted cells, notes) and one CSV per table panel.
TRSAv1 and winvoker transformer rows use the three-epoch runs unless a column says otherwise."""
import csv, json, sys, itertools
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import binomtest

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
J = Path(sys.argv[2] if len(sys.argv) > 2 else "release_data/results/revision")
R, N, G = (json.load(open(J / f"{n}.json")) for n in ("rev_results", "rev_is1", "rev_is2"))
REL = Path("release_data/predictions"); OLD = Path("release_data/results"); ANN = Path("release_data/annotation")
GPU = Path("out/is2res") if Path("out/is2res").is_dir() else REL / "faz4_r1"

DS = ["TMPR", "TMRD", "TRSAv1", "winvoker"]; MAIN = ["tfidf", "berturk", "xlmr"]; BERT = ["berturk", "xlmr"]
NM = {"tfidf": "TF-IDF+LR", "berturk": "BERTurk", "xlmr": "XLM-R", "tfidf_svm": "TF-IDF+LinearSVC", "tfidf_lr": "TF-IDF+LR",
      "nb": "Multinomial NB", "bert": "BERT-base", "roberta": "RoBERTa-base", "llm": "Qwen3-8B (zero-shot)†"}
THREE = ("TRSAv1", "winvoker")
DASH = "—"; MINUS = "−"

# ------------------------------------------------------------------ formatting
def num(v, d=3, sign=False, scale=0):
    """v * 10**scale with d decimals; ties are rounded away from zero on the stored decimal value."""
    if v is None or (isinstance(v, float) and np.isnan(v)): return DASH
    q = Decimal(repr(float(v))).scaleb(scale).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)
    if q == 0: return f"{0:.{d}f}"
    s = f"{q:+f}" if sign else f"{q:f}"
    return s.replace("-", MINUS)
def ci(v, d=3, sign=False): return f"[{num(v[0], d, sign)}, {num(v[1], d, sign)}]"
def pct(v, d=1): return DASH if v is None else num(v, d, scale=2) + "%"
def pts(v, d=1, sign=True): return num(v, d, sign, scale=2)
def pci(v, d=1): return f"[{pts(v[0], d, False)}, {pts(v[1], d, False)}]"
def pval(p):
    if p is None: return DASH
    s = f"{p:.3g}"
    return s.replace("-", MINUS)
def seeds(v, d=0): return ", ".join(num(float(x), d) for x in v)

TABLES = {}
def table(key, title, panels, note=""):
    TABLES[key] = {"title": title, "panels": panels, "note": note}
    for i, p in enumerate(panels):
        suffix = f"_{chr(97 + i)}" if len(panels) > 1 else ""
        with open(OUT / f"{key}{suffix}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(p["columns"]); w.writerows(p["rows"])
def panel(columns, rows, heading="", widths=None):
    assert all(len(r) == len(columns) for r in rows), (heading, columns)
    return {"heading": heading, "columns": columns, "rows": [[str(c) for c in r] for r in rows], "widths": widths}

# ------------------------------------------------------------------ data
def split(d, s): return pd.read_parquet(f"out/splits/{d}_s{0 if d == 'winvoker' else s}.parquet")
GOLD = {d: pd.read_parquet(f"out/splits/gold_{d}.parquet").reset_index(drop=True) for d in DS}
def pred(m, d, s, gold=False, conf="main"):
    """conf: main (revised paper), released (first submission)"""
    pre = "predgold" if gold else "pred"
    if m == "tfidf":
        return pd.read_parquet(REL / f"tfidf/{pre}_{'tfidf100k' if d == 'winvoker' else 'tfidf'}_{d}_s{s}.parquet").pred.values
    if conf == "main" and d in THREE:
        return pd.read_parquet(GPU / f"e3_{m}_{d}_s{s}/ep3_{'gold_' + d if gold else 'test'}.parquet").pred.values
    return pd.read_parquet(REL / f"faz4_transformers/{pre}_{m}_{d}_s{s}.parquet").pred.values
def mf1(y, p, w, labels):
    w = np.ones(len(y)) if w is None else np.asarray(w, float); f = []
    for c in labels:
        tp = w[(y == c) & (p == c)].sum(); den = w[y == c].sum() + w[p == c].sum()
        f.append(2 * tp / den if tp else 0.0)
    return float(np.mean(f))
def recall(y, p, w, c):
    if not (y == c).any(): return None
    return float(w[(y == c) & (p == c)].sum() / w[y == c].sum())
def mcnemar(a, b):
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    return float(binomtest(n01, n01 + n10).pvalue) if n01 + n10 else 1.0

# ================================================================== S1
rows = []
for d in DS:
    g = GOLD[d]; y, w = g.label.values, g.weight.values
    for s in (0, 1, 2):
        x = split(d, s); te = x[x.part == "test"]; yt = te.label.values; cl = (te.clean_drop_reason == "").values
        labs = sorted(x.label.unique())
        for m in MAIN:
            p, pg = pred(m, d, s), pred(m, d, s, True)
            rows.append([d, s, NM[m], num(mf1(yt, p, None, labs), 4), num(mf1(yt[cl], p[cl], None, labs), 4), num(mf1(y, pg, w, labs), 4),
                         num(recall(y, pg, w, "negative"), 4), num(recall(y, pg, w, "positive"), 4), num(recall(y, pg, w, "neutral"), 4)])
    for m in MAIN:   # cross-check against the json behind the main tables
        mean = np.mean([float(r[5]) for r in rows if r[0] == d and r[2] == NM[m]])
        ref = G["more_epochs"][d]["e3_epoch3"]["models"][m]["gold"] if d in THREE else R[d]["gold_f1"][m]
        assert abs(mean - ref) < 2e-4, (d, m, mean, ref)
table("S1", "Per-seed macro-F1 and gold-set class recalls.",
      [panel(["Dataset", "Seed", "Model", "Dirty", "Clean", "Gold", "Gold recall: negative", "Gold recall: positive", "Gold recall: neutral"], rows,
             widths=[12, 6, 12, 9, 9, 9, 14, 14, 14])],
      "Dirty = benchmark test split; clean = cleaned test; gold = human-validated gold set (macro-F1 and recalls with design weights). "
      "TRSAv1 and winvoker: BERTurk and XLM-R after three training epochs (one-epoch results of the first submission: Table S7). "
      "winvoker has one official split; its seeds differ in training subsample and initialization. — = class not in the label set.")

# ================================================================== S2
rows = []
for d in ["winvoker", "TRSAv1", "TMRD", "TMPR"]:
    y = GOLD[d].label.values
    for a, b in itertools.combinations(MAIN, 2):
        p_dirty, p_clean = [], []
        for s in (0, 1, 2):
            x = split(d, s); te = x[x.part == "test"]; yt = te.label.values; cl = (te.clean_drop_reason == "").values
            ca, cb = pred(a, d, s) == yt, pred(b, d, s) == yt
            p_dirty.append(mcnemar(ca, cb)); p_clean.append(mcnemar(ca[cl], cb[cl]))
        ga, gb = pred(a, d, 0, True) == y, pred(b, d, 0, True) == y
        z = G["more_epochs"][d]["e3_epoch3"]["gold_pairs"][f"{a}-{b}"] if d in THREE else R[d]["boot_gold"]["pairs"][f"{a}-{b}"]
        pg_ = mcnemar(ga, gb)
        if d in THREE:
            assert np.isclose(p_dirty[0], z["mcnemar_seed0"]["benchmark_p"], rtol=0.01) and np.isclose(pg_, z["mcnemar_seed0"]["gold_p"], rtol=0.01)
        rows.append([d, f"{NM[a]} {MINUS} {NM[b]}", *(pval(v) for v in p_dirty), ", ".join(pval(v) for v in p_clean), pval(pg_), f"{num(z['gold_diff'], 3, True)} {ci(z['ci'], 3, True)}"])
table("S2", "Pairwise model comparisons.",
      [panel(["Dataset", "Pair (first − second)", "McNemar p, dirty: seed 0", "seed 1", "seed 2", "McNemar p, clean (seeds 0, 1, 2)", "McNemar p, gold (seed 0)", "Gold ΔF1 [95% CI]"], rows,
             widths=[10, 21, 11, 10, 10, 24, 11, 19])],
      "Exact binomial McNemar tests, separately for each seed on the benchmark test. The gold-set test ignores the design weights and is given for reference only. "
      "Gold ΔF1: seed-averaged, design-weighted paired stratified bootstrap, the intervals of Table 10; for TMPR and TMRD they differ from the first submission "
      "by at most 0.002 because the revision uses a different resampling stream. TRSAv1 and winvoker: three-epoch transformers.")

# ================================================================== S3
mh = {}
for f in ("neardup_winvoker.json", "neardup_TMPR_TMRD_TRSAv1.json", "neardup_IMDB_winvoker.json"): mh.update(json.load(open(OLD / f)))
em = json.load(open(OLD / "embed_neardup.json"))
rows = []
for d in ["winvoker", "TRSAv1", "TMRD", "TMPR", "IMDB"]:
    a, b = mh[d], em[d]
    rows.append([d, *(num(a[f"pct_texts_with_neardup@{t}"], 2) + "%" for t in (0.7, 0.8, 0.9)),
                 *(num(b[f"pct_texts_with_neighbor@{t}"], 2) + "%" for t in (0.9, 0.95, 0.98)),
                 a["label_conflict_pairs@0.8"], b["label_conflict_pairs@0.98"]])
table("S3", "Near-duplicate threshold sensitivity.",
      [panel(["Dataset", "MinHash J≥0.7", "J≥0.8", "J≥0.9", "Embedding cos≥0.90", "cos≥0.95", "cos≥0.98", "Label-conflict pairs (J≥0.8)", "Label-conflict pairs (cos≥0.98)"], rows,
             widths=[12, 11, 9, 9, 13, 10, 10, 15, 15])],
      "Share of unique texts of at least five words with a near-duplicate neighbour. Cosine ≥ 0.98 was fixed as the semantic-duplicate threshold before any "
      "model was trained, after an exploratory reading of random pairs from each band during the audit phase, whose number was not recorded; "
      "a documented blind inspection of 150 pairs made for the revision is given in Table S10.")

# ================================================================== S4
rows = []
for d in DS:
    for s in ([0] if d == "winvoker" else [0, 1, 2]):
        x = split(d, s); te = x[x.part == "test"]; r = te.clean_drop_reason.value_counts()
        n, k = len(te), int((te.clean_drop_reason == "").sum())
        rows.append([f"{d} seed {s}", n, k, num(100 * (n - k) / n, 1) + "%", *(int(r.get(c, 0)) for c in ("exact_in_train", "neardup_in_train", "label_conflict", "empty"))])
        assert n - k == sum(int(v) for i, v in r.items() if i != ""), (d, s, r)
table("S4", "Items removed from the clean test.",
      [panel(["Split", "Dirty test", "Clean test", "Removed", "Exact/normalized duplicate in train", "Near/semantic duplicate in train", "Label conflict", "Empty"], rows,
             widths=[18, 11, 11, 10, 18, 18, 11, 8])],
      "Each removed item is counted once, under the first applicable reason. winvoker has one official split. The counts depend only on the data splits, "
      "so they are unaffected by the change to three training epochs.")

# ================================================================== S5
H = json.load(open(OLD / "h3_gold_final.json")); A = json.load(open(OLD / "artifact_h3.json"))
rows = []
for key, label in (("winvoker_model", "winvoker"), ("trsav1_model", "TRSAv1")):
    z = H[key]; dist = z["neutral"]["pred_dist"]
    rows.append([label, z["neutral"]["n"], num(z["neutral"]["recall"], 3), ", ".join(f"{c} {dist[c]}" for c in ("neutral", "positive", "negative") if c in dist), num(z["acc_all_gold"], 3)])
T = N["neutral_reference_reverse"]["on_trsav1"]["trsav1_model"]
table("S5", "Neutral-class transfer on human-validated TRSAv1 reviews.",
      [panel(["Training data (TF-IDF+LR)", "Gold-neutral reviews", "Neutral recall", "Predictions for gold-neutral reviews", "Accuracy on all gold"], rows, widths=[22, 16, 13, 36, 16])],
      f"Gold = {H['n_gold']} TRSAv1 items with a polar or neutral gold label. Here the TRSAv1 model is trained once on the whole of TRSAv1 without the annotated "
      f"texts and the winvoker model on its full official training split; Tables 11 and S13 instead train the TRSAv1 reference on the training split of each seed "
      f"({num(T['trsav1_gold_neutral_found'], 1)} of {num(T['trsav1_gold_neutral_total'], 0)} gold-neutral reviews recognized, seed mean). "
      f"For comparison, on the TRSAv1 test split with original labels the winvoker model has a neutral recall of {num(A['C_trsav1_neutral_recall_winvokermodel'], 3)} "
      f"and the in-domain model {num(A['C_ref_trsav1_neutral_recall_inDomain'], 3)}.")

# ================================================================== S6
I = json.load(open(Path("out/imdb_tf_results.json") if Path("out/imdb_tf_results.json").exists() else OLD / "imdb_tf_results.json"))
rows = []
def a3(v): return f"{v:.3f}"       # same formatting as the table of the first submission (values are unchanged)
for m in ["roberta", "bert", "tfidf_svm", "tfidf_lr", "nb"]:
    sc, c = I["scores"][m], I["corrected_minus_dirty"][m]
    cis = {k: f"[{a3(I['acc_ci'][m][k][0])}, {a3(I['acc_ci'][m][k][1])}]" for k in ("dirty", "corrected")}
    rows.append([NM[m], f"{a3(sc['dirty'])} {cis['dirty']}", a3(sc["clean"]), f"{a3(sc['corrected'])} {cis['corrected']}",
                 f"{pts(c[0], 2)} [{pts(c[1], 2)}, {pts(c[2], 2)}]", pct(I["reviewed_subset"][m]["acc_vs_given"])])
z, e = I["llm_subsets"]["llm"], I["llm_est_ci"]["llm"]
rows.append([NM["llm"], f"{num(z['est_full_dirty'])} {ci(e['dirty'])}", DASH, f"{num(z['est_full_corrected'])} {ci(e['corrected'])}",
             f"{pts(z['est_full_corrected'] - z['est_full_dirty'], 2)} [{pts(e['gain'][0], 2)}, {pts(e['gain'][1], 2)}]", pct(z["reviewed_vs_given"])])
table("S6", "IMDB English comparison (accuracy).",
      [panel(["Model", "Dirty accuracy [95% CI]", "Clean", "Northcutt-corrected [95% CI]", "Corrected − dirty (points) [95% CI]", "Agreement with original label on MTurk-reviewed candidates"], rows,
             widths=[19, 20, 8, 20, 20, 19])],
      "Corrected test: of the 725 human-confirmed label issues, 173 with an MTurk majority for the opposite label are flipped and 552 judged ambiguous, "
      "neutral or off-topic are removed. The corrections come from a candidate-only validation without a random reference stratum. Transformers: mean of "
      "3 seeds, one training epoch. † Estimated on 1,310 MTurk-reviewed + 2,000 random test items, reweighted to the full test.")

# ================================================================== S7
CONF = [("paper", "1 epoch, released (first submission)"), ("retrain_1ep", "1 epoch, retrained"), ("e3_epoch3", "3 epochs (main text)")]
SHORT = {"paper": "1 epoch, released", "retrain_1ep": "1 epoch, retrained", "e3_epoch3": "3 epochs"}
a_rows, b_rows, c_rows, d_rows = [], [], [], []
for d in THREE:
    E = G["more_epochs"][d]
    for m in MAIN:
        for k, label in (CONF if m in BERT else [("e3_epoch3", "unchanged in all three")]):
            v = E[k]["models"][m]
            a_rows.append([d, NM[m], label, f"{num(v['dirty'])} ± {num(v['dirty_sd'])}", num(v["clean"]), f"{num(v['gold'])} {ci(E[k]['gold_f1_ci'][m])}"])
    for a, b in itertools.combinations(MAIN, 2):
        for k, label in CONF:
            z = E[k]["gold_pairs"][f"{a}-{b}"]; q = E[k]["benchmark_pairs"][f"{a}-{b}"]
            b_rows.append([d, f"{NM[a]} {MINUS} {NM[b]}", SHORT[k], f"{num(q['diff'], 3, True)} {ci(q['ci'], 3, True)}",
                           f"{num(z['gold_diff'], 3, True)} {ci(z['ci'], 3, True)}", z["verdict"]])
    for k, label in CONF:
        z = E[k]
        c_rows.append([d, SHORT[k], " > ".join(NM[m] for m in z["rank_benchmark"]), " > ".join(NM[m] for m in z["rank_gold"]), pct(z["share_boot_rank_equals_benchmark"], 0)])
    for m in BERT:
        z = G["replica_vs_paper"][f"{m}_{d}"]
        d_rows.append([d, NM[m], seeds([100 * r["test_agreement"] for r in z["per_seed"]], 1), seeds([100 * r["gold_agreement"] for r in z["per_seed"]], 1), num(z["max_abs_f1_diff"], 4)])
w4 = G["more_epochs"]["winvoker"]["e3_epoch3"]["gold_pairs"]["berturk-xlmr"]["ci"]
vc = G["verdict_checks"]["verdict_counts_all_four_benchmarks"]
cnt = lambda z: f"{z['confirmed']} confirmed, {z['contradicted']} contradicted, {z['inconclusive']} inconclusive"
table("S7", "TRSAv1 and winvoker under one and three training epochs.",
      [panel(["Dataset", "Model", "Transformer training", "Dirty macro-F1 (mean ± SD)", "Clean", "Gold macro-F1 [95% CI]"], a_rows, "(a) Scores", [11, 12, 30, 19, 9, 22]),
       panel(["Dataset", "Pair (first − second)", "Transformer training", "Benchmark ΔF1 [95% CI]", "Gold ΔF1 [95% CI]", "Gold verdict"], b_rows, "(b) Pairwise comparisons and verdicts", [11, 24, 18, 21, 21, 13]),
       panel(["Dataset", "Transformer training", "Benchmark ranking", "Gold ranking", "Resamples with gold ranking = benchmark ranking"], c_rows, "(c) Rankings", [11, 18, 30, 30, 18]),
       panel(["Dataset", "Model", "Test items with the same prediction, % (seeds 0, 1, 2)", "Gold items with the same prediction, %", "Largest macro-F1 difference"], d_rows,
             "(d) Retrained one-epoch models against the released predictions", [12, 12, 34, 28, 18])],
      "Before the three-epoch runs it was fixed that the main tables would be replaced if the results differed materially (a changed benchmark ranking, a change in "
      "benchmark macro-F1 at least as large as the smallest model gap, or a changed gold-set verdict). Model weights of the first submission had not been stored, "
      "so the one-epoch models were also retrained with the original settings. TF-IDF+LR is the released model in every configuration. "
      f"Verdicts over the 12 comparisons of the four Turkish benchmarks: {cnt(vc['paper'])} with the first-submission transformers; {cnt(vc['e3'])} with three epochs "
      "on TRSAv1 and winvoker. The three-epoch winvoker BERTurk − XLM-R contradiction is formal only: the two models give identical predictions on every "
      f"random-stratum item in all seeds, so the gold interval {ci(w4, 4, True)} is degenerate.")

# ================================================================== S8
rows = []
for d in THREE:
    E = G["more_epochs"][d]
    for m in BERT:
        V = E["val_loss_acc_seed_mean"][m]
        for ep in (1, 2, 3):
            loss, acc = V[f"epoch{ep}"]; k = f"e3_epoch{ep}"
            rows.append([d, NM[m], ep, num(loss), num(acc, 4), num(E[k]["models"][m]["dirty"], 4), num(E[k]["models"][m]["gold"])])
table("S8", "Validation loss and accuracy per training epoch (three-epoch runs).",
      [panel(["Dataset", "Model", "Epoch", "Validation loss", "Validation accuracy", "Benchmark macro-F1 (dirty)", "Gold macro-F1"], rows, widths=[12, 12, 8, 14, 16, 18, 14])],
      "Means over 3 seeds. Validation data: a stratified 5% of the TRSAv1 training split (the models are trained on the remaining 95%); about 5,000 winvoker "
      "training rows outside the 100,000-item subsample. Rows whose text occurs in the training data were excluded from validation. "
      "The reported model is the one after the third epoch; no epoch was selected on test or gold results.")

# ================================================================== S9
P = N["refit_reproducibility"]; NR = N["neutral_reference_reverse"]["refit_agreement"]
a_rows = []
for d in ("TMPR", "TMRD"):
    a_rows.append([d, "full training split", "benchmark test", ", ".join(pct(P["small_benchmarks_agreement"][f"{d}_s{s}"]["agreement_with_released"]) for s in range(3))])
a_rows.append(["TRSAv1", "full training split", "benchmark test", ", ".join(pct(v) for v in NR["trsav1_refit_vs_released_on_trsav1_test"])])
a_rows.append(["winvoker", "100,000-item subsample", "gold set", ", ".join(pct(v) for v in NR["winvoker100k_refit_vs_released_on_wv_gold"])])
wf = P["winvoker_full_s0"]
a_rows.append(["winvoker", "full training split (seed 0)", "benchmark test", pct(wf["test_agreement_with_released"])])
a_rows.append(["winvoker", "full training split (seed 0)", "gold set", pct(wf["gold_agreement_with_released"])])
V = P["trsav1_s0_same_machine_variants"]
def vr(label, z): return [label, z["n_iter"], pct(z["agreement_with_released"] if "agreement_with_released" in z else z["test_agreement_with_released"], 2), num(z["macro_f1"] if "macro_f1" in z else z["test_macro_f1"], 4)]
b_rows = [["Released predictions (first release)", DASH, pct(1.0, 2), num(P["released_macro_f1"], 4)],
          vr("Refit, released settings (single precision)", P["as_released_float32"]),
          vr("Single thread", V["single_thread"]), vr("numpy AVX-512 code paths disabled", V["numpy_avx512_disabled"]),
          vr("Double precision, tight tolerance", P["float64_tight"]), vr("Iteration cap 100 (stopped before convergence)", V["iteration_cap_100"])]
NC = N["negative_control"]; rl = NC["released_full_model"]; fm = NC["full_model"]; f6 = P["winvoker_full_float64_tight"]
rn = lambda z: int(round(z["neutral_pred_share"] * z["n"]))
cmpx = fm["overlap_vs_nonoverlap"]["excl_neutral"]
def acc6(z): return z["n_correct"] / (z["n"] - z["neutral_excluded"])
c_rows = [["Released fit (first submission)", pct(rl["overlap"]["acc_excl_neutral_pred"]), pct(rl["nonoverlap"]["acc_excl_neutral_pred"]),
           pts(rl["overlap"]["acc_excl_neutral_pred"] - rl["nonoverlap"]["acc_excl_neutral_pred"]), DASH, f"{rn(rl['overlap'])} / {rn(rl['nonoverlap'])}", num(rl["length_controlled_odds_ratio"], 2)],
          ["Refit, released settings (used in the revision)", pct(fm["overlap"]["acc_excl_neutral"]), pct(fm["nonoverlap"]["acc_excl_neutral"]),
           pts(cmpx["diff"]), pci(cmpx["ci"]), f"{fm['overlap']['neutral_excluded']} / {fm['nonoverlap']['neutral_excluded']}", num(cmpx["odds_ratio_length_controlled"], 2)],
          [f"Double precision, tight tolerance ({f6['n_iter']} iterations)", pct(acc6(f6["tmrd_overlap"])), pct(acc6(f6["tmrd_nonoverlap"])),
           pts(acc6(f6["tmrd_overlap"]) - acc6(f6["tmrd_nonoverlap"])), DASH, f"{f6['tmrd_overlap']['neutral_excluded']} / {f6['tmrd_nonoverlap']['neutral_excluded']}", DASH]]
CL = json.load(open(OLD / "cross_len.json"))
d_rows = []
for z in fm["by_length_quartile"]:
    q = str(z["quartile"] - 1); old = CL["by_quartile"]["('mean', True)"][q] - CL["by_quartile"]["('mean', False)"][q]
    d_rows.append([f"{z['quartile']} ({z['words_min']}–{z['words_max']} words)", pts(old), pts(z["gap_points"] / 100)])
relmix = json.load(open(OLD / "tfidf_results.json"))["winvoker_on_TMRD"]
k = {c: relmix[c]["n"] * (1 - relmix[c]["neutral_pred_share"]) for c in ("true", "false")}
mixed = sum(k[c] * relmix[c]["acc_excl_neutral_pred"] for c in k) / sum(k.values())
d_rows.append(["Whole test (accuracy)", pct(mixed), pct(fm["mixed_acc_excl_neutral"])])
d_rows.append(["Whole test − non-overlapping (points)", pts(mixed - rl["nonoverlap"]["acc_excl_neutral_pred"]), pts(fm["mixed_minus_nonoverlap_points"] / 100)])
table("S9", "Refitting the TF-IDF+LR models: agreement with the released predictions and the contamination estimate.",
      [panel(["Benchmark", "Training data", "Compared on", "Items with the same prediction (seeds 0, 1, 2)"], a_rows, "(a) Refits with the released code and settings", [14, 28, 18, 36]),
       panel(["TRSAv1, seed 0, benchmark test", "Solver iterations", "Same prediction as released", "Macro-F1"], b_rows, "(b) Variants tried on one machine", [46, 18, 24, 14]),
       panel(["winvoker full-data model on the TMRD test", "Overlapping texts", "Non-overlapping texts", "Gap (points)", "95% CI", "Neutral predictions excluded (overlapping / not)", "Length-adjusted odds ratio"], c_rows,
             "(c) Contamination estimate in three fits (accuracy, neutral predictions excluded)", [34, 13, 14, 10, 12, 18, 13]),
       panel(["TMRD length quartile", "Released fit: gap (points)", "Refit: gap (points)"], d_rows, "(d) Gap between overlapping and non-overlapping texts by length", [38, 24, 24])],
      f"The first release did not store item-level predictions of the winvoker-trained models on TMRD, so these models were retrained. Retraining reproduces the "
      f"released predictions exactly for TMPR and TMRD but not for the two large training sets. On the machine used for the revision, repeated fits are identical; "
      f"changing only the numerical precision changes {num(100 * (1 - P['agreement_float32_vs_float64']), 1)}% of TRSAv1 predictions. The source of the difference from the "
      "environment of the first submission could not be identified. Software versions were those pinned in requirements.txt. — = not computed.")

# ================================================================== S10
E = pd.read_csv(ANN / "threshold_inspection.csv")
JD = {"Kopya": "duplicate", "Parafraz": "paraphrase", "Farkli": "different"}; E["j"] = E.Karar.map(JD); assert E.j.notna().all()
BANDS = ["0.90-0.95", "0.95-0.98", ">=0.98"]; BN = {"0.90-0.95": "0.90–0.95", "0.95-0.98": "0.95–0.98", ">=0.98": "≥ 0.98"}
def counts(z):
    n = len(z); c = [int((z.j == v).sum()) for v in ("duplicate", "paraphrase", "different")]
    return [n, *(f"{v} ({100 * v / n:.0f}%)" for v in c)]
a_rows = [[BN[b], *counts(E[E.band == b])] for b in BANDS]
b_rows = [[BN[b], d, int(q.pool.iloc[0]), *counts(q)] for b in BANDS for d in ["TMPR", "TMRD", "TRSAv1", "winvoker"] for q in [E[(E.band == b) & (E.dataset == d)]] if len(q)]
cols = ["Pairs inspected", "Duplicate", "Paraphrase", "Different"]
table("S10", "Blind inspection of 150 embedding neighbour pairs by similarity band.",
      [panel(["Cosine band", *cols], a_rows, "(a) By band", [22, 18, 18, 18, 18]),
       panel(["Cosine band", "Benchmark", "Candidate pairs in band", *cols], b_rows, "(b) By band and benchmark", [15, 14, 18, 14, 14, 14, 14])],
      "50 pairs per band, drawn at random within benchmark (seed 20261203). The author judged each pair without seeing its similarity or band: duplicate = the same "
      "text, differing only in spelling, letter case, punctuation, suffixes, word order or one word that does not change the meaning; paraphrase = same meaning and "
      "sentiment, clearly different wording; different = different content, object or sentiment, even if the topic is similar. A pair in which one text evaluates an "
      "additional aspect counted as different; filler such as thanks or seller names was ignored. When in doubt the lower category was chosen.")

# ================================================================== S11
L = N["llm_vs_gold"]
a_rows, b_rows = [], []
for d in DS:
    z = L[d]; w, c, r = z["weighted"], z["ci"], z["raw"]
    a_rows.append([d, z["n_errors"], r["errors_llm_equals_gold"], r["errors_llm_equals_original"], r["errors_llm_other"],
                   f"{pct(w['on_errors_llm_equals_gold'])} [{pct(c['on_errors_llm_equals_gold'][0])}, {pct(c['on_errors_llm_equals_gold'][1])}]"])
    b_rows.append([d, z["n_rateable"], f"{r['correct_llm_disagrees']} of {z['n_correct_labels']}", pct(w["accuracy_original_labels"]), pct(w["accuracy_llm_labels"]),
                   f"{pts(w['accuracy_change_llm_minus_original'])} {pci(c['accuracy_change_llm_minus_original'])}"])
pc = L["pooled_counts"]; ne = pc["errors_llm_equals_gold"] + pc["errors_llm_equals_original"] + pc["errors_llm_other"]
a_rows.append(["All four", ne, pc["errors_llm_equals_gold"], pc["errors_llm_equals_original"], pc["errors_llm_other"], DASH])
c_rows = []
for z in L["pooled_by_error_type_counts"]:
    key = (z["original"], z["gold"]); cells = []
    for d in DS:
        q = [e for e in L[d]["by_error_type"] if (e["original"], e["gold"]) == key]
        cells.append(f"{q[0]['llm_equals_gold']} / {q[0]['llm_equals_original']} / {q[0]['llm_other']}" if q else DASH)
    assert sum(e["n"] for d in DS for e in L[d]["by_error_type"] if (e["original"], e["gold"]) == key) == z["n"]
    c_rows.append([f"{z['original']} → {z['gold']}", *cells, z["n"], f"{z['llm_equals_gold']} / {z['llm_equals_original']} / {z['llm_other']}"])
# external relabels (ChatGPT-4o-mini labels provided by the authors of Ezin et al., 2024 / Savran Kiziltepe et al., 2025; only derived counts are shipped)
X = json.load(open(J / "rev_is7c.json"))["external_llm_vs_gold"]; XD = ["TRSAv1", "winvoker"]
d_rows, e_rows, f_rows = [], [], []
for d in XD:
    x = X[d]
    for nm, k, nk, pk in (("ChatGPT-4o-mini", "external_llm", "external_neutral", "external_on_polar_gold"), ("Qwen3-8B, same items", "qwen_same_items", "qwen_neutral", "qwen_on_polar_gold")):
        z = x[k]; w, c, r = z["weighted"], z["ci"], z["raw"]
        d_rows.append([d, nm, f"{x['matched']['n']} of {x['gold_set']['n']}", z["n_errors"], r["errors_llm_equals_gold"], r["errors_llm_equals_original"], r["errors_llm_other"],
                       f"{pct(w['on_errors_llm_equals_gold'])} [{pct(c['on_errors_llm_equals_gold'][0])}, {pct(c['on_errors_llm_equals_gold'][1])}]"])
        e_rows.append([d, nm, f"{r['correct_llm_disagrees']} of {z['n_correct_labels']}", pct(w["accuracy_original_labels"]), pct(w["accuracy_llm_labels"]),
                       f"{pts(w['accuracy_change_llm_minus_original'])} {pci(c['accuracy_change_llm_minus_original'])}",
                       f"{x['gold_neutral'][nk]} of {x['gold_neutral']['n']}", f"{x['neutral_predictions'][pk]} of {x['neutral_predictions']['n_polar_gold']}"])
keys = []
for d in XD:
    for e in X[d]["external_llm"]["by_error_type"]:
        if (e["original"], e["gold"]) not in keys: keys.append((e["original"], e["gold"]))
tot = {k: [0, 0, 0, 0] for k in keys}
for k in keys:
    cells = []
    for d in XD:
        q = [e for e in X[d]["external_llm"]["by_error_type"] if (e["original"], e["gold"]) == k]
        cells.append(f"{q[0]['llm_equals_gold']} / {q[0]['llm_equals_original']} / {q[0]['llm_other']}" if q else DASH)
        if q: tot[k] = [a + b for a, b in zip(tot[k], (q[0]["n"], q[0]["llm_equals_gold"], q[0]["llm_equals_original"], q[0]["llm_other"]))]
    f_rows.append([tot[k][0], f"{k[0]} → {k[1]}", *cells, tot[k][0], f"{tot[k][1]} / {tot[k][2]} / {tot[k][3]}"])
f_rows = [r[1:] for r in sorted(f_rows, key=lambda r: -r[0])]
xp, xt, xv = X["provided"], X["TRSAv1"], X["winvoker"]; iv = xt["external_llm_id_verified_only"]
table("S11", "LLM labels against the human gold labels on the audited items: zero-shot Qwen3-8B (a–c) and the ChatGPT-4o-mini relabels of Ezin et al. (2024) and Savran Kızıltepe et al. (2025) (d–f).",
      [panel(["Benchmark", "Mislabelled items (original ≠ gold)", "LLM = gold", "LLM = original", "LLM = other class", "Design-weighted share LLM = gold [95% CI]"], a_rows, "(a) Qwen3-8B: items whose original label is wrong", [14, 22, 12, 13, 14, 30]),
       panel(["Benchmark", "Rateable items", "Correct original labels the LLM disagrees with", "Label accuracy: original", "Label accuracy: LLM", "Change, LLM − original (points) [95% CI]"], b_rows,
             "(b) Qwen3-8B: relabelling with the LLM (design-weighted label accuracy against gold)", [14, 12, 24, 16, 16, 26]),
       panel(["Original → gold label", *DS, "All: items", "All: LLM"], c_rows, "(c) Qwen3-8B: mislabelled items by type of error: number of items where the LLM gives the gold label / the original label / another class", [22, 14, 14, 14, 14, 10, 14]),
       panel(["Benchmark", "Labels", "Gold items with a ChatGPT-4o-mini label", "Mislabelled items among them", "LLM = gold", "LLM = original", "LLM = other class", "Design-weighted share LLM = gold [95% CI]"], d_rows,
             "(d) ChatGPT-4o-mini relabels: items whose original label is wrong (TRSAv1 and winvoker; Qwen3-8B on the same items for comparison)", [11, 19, 15, 13, 9, 10, 10, 24]),
       panel(["Benchmark", "Labels", "Correct original labels the LLM disagrees with", "Label accuracy: original", "Label accuracy: LLM", "Change, LLM − original (points) [95% CI]", "Gold-neutral items labelled neutral", "Polar gold items labelled neutral"], e_rows,
             "(e) ChatGPT-4o-mini relabels: relabelling with the LLM (design-weighted label accuracy against gold, same items)", [11, 19, 15, 11, 10, 20, 12, 12]),
       panel(["Original → gold label", *XD, "Both: items", "Both: LLM"], f_rows, "(f) ChatGPT-4o-mini relabels: mislabelled items by type of error: number of items where the label is the gold label / the original label / another class", [26, 18, 18, 14, 18])],
      "Gold sets: rateable items of strata A (label-issue candidates) and R (random non-candidates). Qwen3-8B: one model, one prompt; a secondary analysis. "
      "Confidence intervals: 2,000 bootstrap resamples within strata. "
      f"Panels (d)–(f): the ChatGPT-4o-mini labels were provided by their authors for this comparison on 9 December 2026 and are not redistributed; they were matched to the audited items by "
      f"record identifier and text. Labels exist for all {xp['TRSAv1']['items_sent']} audited TRSAv1 items and for {xp['winvoker']['labels_returned']} of the {xp['winvoker']['items_sent']} audited winvoker items; the relabelled corpus covers "
      f"product and store reviews only, so {xv['unmatched']['n']} of the {xv['gold_set']['n']} winvoker gold items have no label (the {xv['matched']['n']} items with a label carry {pct(xv['matched']['weighted_share_of_gold_population'])} of the weighted gold population; "
      f"effective sample size {num(xv['matched']['kish_neff'], 0)}). Design weights are those of the full design. "
      f"Three TRSAv1 gold items could be matched by text only; without them the TRSAv1 counts in (d) are {iv['raw']['errors_llm_equals_gold']} / {iv['raw']['errors_llm_equals_original']} / {iv['raw']['errors_llm_other']} of {iv['n_errors']} "
      f"and label accuracy changes from {pct(iv['weighted']['accuracy_original_labels'])} to {pct(iv['weighted']['accuracy_llm_labels'])}.")

# ================================================================== S12
C = G["contamination"]; a_rows, b_rows, c_rows, d_rows = [], [], [], []
for m in MAIN:
    z = C["models"][m]
    for s, q in z["full"].items():
        e, x = q["overlap_vs_nonoverlap"]["neutral_as_error"], q["overlap_vs_nonoverlap"]["excl_neutral"]
        a_rows.append([NM[m], "single fit" if m == "tfidf" else s[1:], pct(q["overlap"]["acc_neutral_as_error"]), pct(q["nonoverlap"]["acc_neutral_as_error"]),
                       f"{pts(e['diff'])} {pci(e['ci'])}", f"{q['overlap']['neutral_excluded']} / {q['nonoverlap']['neutral_excluded']}",
                       f"{num(e['odds_ratio_length_controlled'], 2)} ({pval(e['p_length_controlled'])})", f"{num(x['odds_ratio_length_controlled'], 2)} ({pval(x['p_length_controlled'])})"])
        b_rows.append([NM[m], "single fit" if m == "tfidf" else s[1:], *(pts(v) for v in q["gap_by_length_quartile"])])
    for kind, label in (("sub100k", "1" if m != "tfidf" else DASH), ("sub100k_e3", "3")):
        if kind not in z: continue
        for s, q in z[kind].items():
            i, a = q["insub_vs_nonoverlap"]["neutral_as_error"], q["absent_vs_nonoverlap"]["neutral_as_error"]
            c_rows.append([NM[m], label, s[1:], f"{q['overlap_in_subsample']['n']} / {q['overlap_absent']['n']}", pct(q["overlap_in_subsample"]["acc_neutral_as_error"]),
                           pct(q["overlap_absent"]["acc_neutral_as_error"]), pct(q["nonoverlap"]["acc_neutral_as_error"]), f"{pts(i['diff'])} {pci(i['ci'])}", f"{pts(a['diff'])} {pci(a['ci'])}"])
KEYS = [("full_acc_overlap", "Full training split: accuracy, overlapping (%)", False), ("full_acc_nonoverlap", "Full training split: accuracy, non-overlapping (%)", False),
        ("full_overlap_minus_nonoverlap", "Full training split: overlapping − non-overlapping", True), ("full_mixed_minus_nonoverlap", "Full training split: whole test − non-overlapping", True),
        ("sub_insub_minus_nonoverlap", "100k: overlapping texts in the subsample − non-overlapping", True), ("sub_absent_minus_nonoverlap", "100k: overlapping texts absent from the subsample − non-overlapping", True),
        ("gain_full_minus_sub_absent", "Gain full − 100k on overlapping texts absent from the subsample", True), ("gain_full_minus_sub_nonoverlap", "Gain full − 100k on non-overlapping texts", True),
        ("did_gain_absent_minus_gain_nonoverlap", "Difference in differences (gain attributable to exposure)", True)]
for key, label, signed in KEYS:
    d_rows.append([label, *(f"{pts(C['models'][m]['seed_mean_neutral_as_error'][key][0], 1, signed)} {pci(C['models'][m]['seed_mean_neutral_as_error'][key][1])}" for m in MAIN)])
from auditkit import core
_t = split("TMRD", 0); _nw = core.add_keys(_t[_t.part == "test"].reset_index(drop=True)).n_words.values
_q = pd.qcut(_nw, 4, labels=False, duplicates="drop"); LIM = [(int(_nw[_q == k].min()), int(_nw[_q == k].max())) for k in range(4)]
q4 = N["negative_control"]["full_model"]["by_length_quartile"]
e3 = C["subsample_seed_means_neutral_as_error"]
d_rows.append(["100k, three epochs: overlapping texts in the subsample − non-overlapping (no CI computed)", DASH, *(pts(e3[m]["sub100k_e3"]["insub_vs_nonoverlap"]) for m in BERT)])
d_rows.append(["100k, three epochs: overlapping texts absent from the subsample − non-overlapping (no CI computed)", DASH, *(pts(e3[m]["sub100k_e3"]["absent_vs_nonoverlap"]) for m in BERT)])
table("S12", "Cross-dataset contamination by seed, text length and model family (winvoker-trained models on the TMRD test of seed 0).",
      [panel(["Model", "Seed", "Accuracy, overlapping", "Accuracy, non-overlapping", "Difference (points) [95% CI]", "Neutral predictions (overlapping / not)", "Length-adjusted odds ratio (p), neutral = error", "Same, neutral excluded"], a_rows,
             "(a) Trained on the full winvoker training split (one epoch for the transformers)", [11, 9, 12, 13, 17, 14, 18, 16]),
       panel(["Model", "Seed", *(f"Quartile {k + 1} ({lo}–{hi} words)" for k, (lo, hi) in enumerate(LIM))], b_rows,
             "(b) Full-data models: overlapping − non-overlapping by length quartile (points, neutral predictions excluded)", [14, 12, 18, 18, 18, 18]),
       panel(["Model", "Epochs", "Seed", "Overlapping texts in / absent from subsample", "Accuracy: in", "Accuracy: absent", "Accuracy: non-overlapping", "In − non-overlapping (points) [95% CI]", "Absent − non-overlapping (points) [95% CI]"], c_rows,
             "(c) Trained on 100,000-item subsamples (neutral predictions counted as errors)", [11, 8, 6, 15, 10, 10, 12, 16, 16]),
       panel(["Seed-mean quantity (points unless stated; neutral = error)", *(NM[m] for m in MAIN)], d_rows, "(d) Seed means with 95% CIs from a text-level bootstrap", [40, 18, 18, 18])],
      f"TMRD test of seed 0: {C['n_test']:,} texts, {C['n_overlap']:,} of which also occur (ASCII-folded, at least four words) in the winvoker training split. "
      "TF-IDF+LR models were retrained for the revision (Table S9). In panel (b) the quartile limits are set on all test texts, so that they are the same for every model; "
      f"when they are set after excluding a model's neutral predictions, as in Section 4.7 and Table S9(d), the TF-IDF+LR gaps are {', '.join(pts(z['gap_points'] / 100) for z in q4)} points. "
      "No three-epoch runs were made on the full winvoker training split.")

# ================================================================== S13
O = G["neutral_reference_gpu"]; IR = N["neutral_reference_reverse"]; TC = N["neutral_reference_third_corpus"]
auc_tf = TC["threshold_free"]["winvoker_gold"]["auc"]
a_rows = []
def row_tf(label, per, falsen, prec, acc, f1, auc): a_rows.append(["TF-IDF+LR", label, per, num(falsen, 1), num(prec, 3), num(acc, 3), num(f1, 3), DASH if auc is None else (num(auc[0], 2) + (" " + ci(auc[1], 2) if len(auc) > 1 else ""))])
v = IR["models_seed_mean"]
row_tf("winvoker, 100k", seeds(IR["per_seed_neutral_found"]["winvoker100k_model"]), v["winvoker100k_model"]["false_neutral_on_polar"][0], v["winvoker100k_model"]["neutral"]["precision"], v["winvoker100k_model"]["weighted_acc"], v["winvoker100k_model"]["macro_f1"], auc_tf["winvoker100k_model"])
f_ = IR["winvoker_full_model"]
row_tf("winvoker, full", num(f_["neutral_found"], 0), f_["false_neutral_on_polar"][0], f_["neutral"]["precision"], f_["weighted_acc"], f_["macro_f1"], [f_["auc_pneutral_goldneutral_vs_rest"]])
row_tf("TRSAv1", seeds(IR["per_seed_neutral_found"]["trsav1_model"]), v["trsav1_model"]["false_neutral_on_polar"][0], v["trsav1_model"]["neutral"]["precision"], v["trsav1_model"]["weighted_acc"], v["trsav1_model"]["macro_f1"], auc_tf["trsav1_model"])
for c_, label in (("vitamin", "Vitamins-Supplements"), ("musteri", "MüşteriYorumları")):
    sm = TC[c_]["seed_mean"]
    row_tf(label, seeds([r["wv_goldset_neutral_found"] for r in TC[c_]["per_seed"]]), sm["wv_goldset_false_neutral_on_polar"], sm["wv_goldset_neutral_precision_w"], sm["wv_goldset_acc_w"], sm["wv_goldset_macro_f1_w"], auc_tf[c_])
SPEC = [("winvoker100k_paper", "winvoker, 100k (1 epoch, released)"), ("winvoker100k_1ep", "winvoker, 100k (1 epoch, retrained)"), ("winvoker100k_3ep", "winvoker, 100k (3 epochs)"),
        ("winvokerfull_1ep", "winvoker, full (1 epoch)"), ("trsav1_1ep", "TRSAv1 (1 epoch)"), ("trsav1_3ep", "TRSAv1 (3 epochs)"), ("third_vitamin", "Vitamins-Supplements (1 epoch)"), ("third_musteri", "MüşteriYorumları (1 epoch)")]
def key_of(m, k): return f"berturk_{k}" if k.startswith("third") else f"{m}_{k}"
for m in BERT:
    for k, label in SPEC:
        if k.startswith("third") and m != "berturk": continue
        z = O["models"][key_of(m, k)]; g = z["winvoker_gold"]; auc = O["auc_winvoker_gold"].get(key_of(m, k))
        a_rows.append([NM[m], label, seeds(z["winvoker_gold_neutral_found_per_seed"]), num(g["false_neutral_on_polar"], 1), num(g["neutral"]["precision"], 3) if g["neutral"]["precision"] is not None else DASH,
                       num(g["weighted_acc"], 3), num(g["macro_f1"], 3), DASH if auc is None else f"{num(auc[0], 2)} {ci(auc[1], 2)}"])
a_rows.append(["Qwen3-8B", "zero-shot", str(IR["llm_neutral_found"][0]), DASH, DASH, num(R["winvoker"]["gold_acc"]["llm"], 3), num(R["winvoker"]["gold_f1"]["llm"], 3), DASH])
b_rows = []
for key, label in (("winvoker100k_model", "winvoker, 100k"), ("trsav1_model", "TRSAv1")):
    z = IR["on_trsav1"][key]; b_rows.append(["TF-IDF+LR", label, num(z["trsav1_gold_neutral_found"], 1), pct(z["trsav1_gold_polar_pred_neutral_share"]), DASH, DASH])
for c_, label in (("vitamin", "Vitamins-Supplements"), ("musteri", "MüşteriYorumları")):
    sm = TC[c_]["seed_mean"]; b_rows.append(["TF-IDF+LR", label, num(sm["trsav1_gold_neutral_found"], 1), pct(sm["trsav1_gold_polar_pred_neutral_share"]), DASH, DASH])
for m in BERT:
    for k, label in SPEC:
        if k.endswith("paper") or (k.startswith("third") and m != "berturk"): continue
        z = O["models"][key_of(m, k)]["trsav1_items"]; n_by = z["neutral_found_by_stratum"]
        b_rows.append([NM[m], label, num(z["neutral_found"], 1), pct(z["polar_pred_neutral_share"]), num(z["auc_pneutral"], 2), " / ".join(num(n_by[s], 1) for s in "ARHE")])
c_rows = []
for pair, (d_, c_) in O["auc_differences"].items():
    a, b = pair.split("__minus__")
    def lab(key):
        m, k = ("berturk", key[len("berturk_"):]) if key.startswith("berturk_") else ("xlmr", key[len("xlmr_"):])
        return f"{NM[m]}, {dict(SPEC)[k]}"
    c_rows.append([lab(a), lab(b), f"{num(d_, 3, True)} {ci(c_, 3, True)}"])
tfd = TC["threshold_free"]["winvoker_gold"]["auc_difference_vs_winvoker100k"]
for k, label in (("trsav1_model", "TRSAv1"), ("vitamin", "Vitamins-Supplements"), ("musteri", "MüşteriYorumları")):
    c_rows.append([f"TF-IDF+LR, {label}", "TF-IDF+LR, winvoker, 100k", f"{num(tfd[k][0], 3, True)} {ci(tfd[k][1], 3, True)}"])
d_rows = []
mc = IR["mcnemar_on_gold_neutral"]
d_rows.append(["winvoker gold (20 neutral)", "TF-IDF+LR, TRSAv1", "TF-IDF+LR, winvoker, 100k", ", ".join(pval(mc[f"s{s}"]["p_exact"]) for s in range(3))])
for c_, label in (("vitamin", "Vitamins-Supplements"), ("musteri", "MüşteriYorumları")):
    d_rows.append(["winvoker gold (20 neutral)", f"TF-IDF+LR, {label}", "TF-IDF+LR, winvoker, 100k", ", ".join(pval(p) for p in TC["threshold_free"]["winvoker_gold"]["mcnemar_vs_winvoker100k_on_gold_neutral"][c_])])
for setname, key in (("winvoker gold (20 neutral)", "paired_on_winvoker_gold_neutral"), ("TRSAv1 audited (69 neutral)", "paired_on_trsav1_gold_neutral")):
    for pair, z in O[key].items():
        a, b = pair.split("__vs__"); d_rows.append([setname, lab(a), lab(b), ", ".join(pval(r["p_exact"]) for r in z)])
for m in BERT:
    ref = O["models"][f"{m}_trsav1_3ep"]["winvoker_gold_neutral_found_per_seed"]
    assert all(v == 0 for v in O["models"][f"{m}_winvoker100k_3ep"]["winvoker_gold_neutral_found_per_seed"])
    d_rows.append(["winvoker gold (20 neutral)", f"{NM[m]}, TRSAv1 (3 epochs)", f"{NM[m]}, winvoker, 100k (3 epochs)", ", ".join(pval(float(binomtest(0, int(k)).pvalue)) for k in ref)])
e_rows = []
for c_, label in (("vitamin", "Vitamins-Supplements"), ("musteri", "MüşteriYorumları")):
    z = TC[c_]["cleaning"]; src = TC[c_]["source"]
    gpu = G["neutral_reference_gpu"]["third_corpus"][c_]; bm = O["models"][f"berturk_third_{c_}"]["trsav1_items"]; sm = TC[c_]["seed_mean"]
    e_rows.append([label, f"{z['n_raw']:,}", f"{z['n_after_conflict']:,}", f"{z['n_after_dedup']:,}", f"{num(z['overlap_ge4_TRSAv1_pct'], 2)}% / {num(z['overlap_ge4_winvoker_pct'], 2)}%",
                   f"{z['n_final']:,} ({z['label_counts']['neutral']:,})", f"{num(gpu['own_test_macro_f1'])} / {num(sm['own_test_macro_f1'])}",
                   f"{num(gpu['own_test_neutral_recall'], 2)} / {num(sm['own_test_neutral_recall'], 2)}",
                   f"{pct(bm['trsav1_all_neutral_labelled_pred_neutral'], 0)} / {pct(sm['trsav1_neutral_labelled_pred_neutral'], 0)}", src["revision"][:8]])
it = O["winvoker_gold_neutral_items"]
dist = it["n_found_by_k_of_4_reference_models"]
table("S13", "Neutral-class reference: full results.",
      [panel(["Model", "Training data", "Gold-neutral found (of 20; per seed)", "Polar items predicted neutral (of 173)", "Neutral precision", "Weighted accuracy", "Macro-F1", "AUC of p(neutral) [95% CI]"], a_rows,
             "(a) winvoker gold set (193 items: 20 neutral, 173 polar)", [11, 27, 14, 14, 10, 10, 9, 17]),
       panel(["Model", "Training data", "Gold-neutral found (of 69)", "Polar items predicted neutral (of 254)", "AUC of p(neutral)", "Gold-neutral found by stratum A / R / H / E"], b_rows,
             "(b) Audited TRSAv1 items with a gold label (seed means)", [12, 28, 15, 16, 12, 23]),
       panel(["First model", "Second model", "AUC difference [95% CI]"], c_rows, "(c) Differences in AUC of p(neutral) on the winvoker gold set", [40, 40, 24]),
       panel(["Items", "First model", "Second model", "Exact paired test, p (seeds 0, 1, 2)"], d_rows, "(d) Paired exact tests on the gold-neutral items", [20, 31, 31, 26]),
       panel(["Corpus", "Raw rows", "After removing label conflicts", "After removing duplicates", "Overlap with TRSAv1 / winvoker (≥ 4 words)", "Final rows (neutral)", "Own-test macro-F1: BERTurk / TF-IDF", "Own-test neutral recall: BERTurk / TF-IDF", "TRSAv1 neutral-labelled rows predicted neutral: BERTurk / TF-IDF", "Source commit"], e_rows,
             "(e) Independent review corpora used as references", [14, 9, 11, 11, 13, 12, 12, 12, 15, 9])],
      "Seed means unless stated; neutral precision and accuracy are design-weighted; AUC separates gold-neutral from polar items and does not depend on a decision threshold "
      "(stratified bootstrap). Corpora (turkish-nlp-suite on Hugging Face): 1–2 stars negative, 3 neutral, 4–5 positive; this mapping is ours. "
      f"Of the 20 gold-neutral winvoker reviews, {dist['4']} are found (majority of seeds) by all four of the one-epoch TRSAv1 BERTurk, TRSAv1 XLM-R and the two corpus-trained BERTurk models, "
      f"{dist['0']} by none; Qwen3-8B finds {it['llm_found']}. — = not computed.")

# ================================================================== S14
R4 = json.load(open(J / "rev_is4.json"))
ANNO = pd.read_csv(ANN / "annotations.csv")
CONF4 = {d: ("e3_epoch3" if d in THREE else "paper") for d in DS}
def neff(w): w = np.asarray(w, float); return float(w.sum() ** 2 / (w ** 2).sum())
a_rows, b_rows = [], []
for d in DS:
    x = R4[d][CONF4[d]]
    for m in MAIN + ["llm"]:
        a_rows.append([d, NM[m], num(x["gold_f1"][m])] + [f"{num(x[k][m])} {ci(x[b]['ci'][m])}" for k, b in
                                                      (("gold_f1_agreed", "boot_agreed"), ("gold_f1_R_only", "boot_R_only"))])
    g = pd.read_csv(f"release_data/splits/gold_{d}.csv")
    ag = ANNO[(ANNO.dataset == d) & ANNO.stratum.isin(["A", "R"])].drop_duplicates("item_id").set_index("item_id").agree.loc[g.item_id].values.astype(bool)
    b_rows.append([d] + [f"{int(s.sum())} / {num(neff(g.weight.values[s]), 0)}" for s in (np.ones(len(g), bool), ag, (g.stratum == "R").values)])
table("S14", "Gold-set macro-F1 on all gold items, on initially agreed items and on the random stratum alone.",
      [panel(["Dataset", "Model", "All gold items (CI: Table 5)", "Initially agreed items [95% CI]", "Random stratum only [95% CI]"], a_rows,
             "(a) Design-weighted macro-F1 (seed means)", [12, 22, 18, 24, 24]),
       panel(["Dataset", "All gold items: n / n_eff", "Initially agreed items: n / n_eff", "Random stratum only: n / n_eff"], b_rows,
             "(b) Number of items and Kish effective sample size", [16, 28, 28, 28])],
      "Initially agreed items: items to which both annotators independently gave the same label before adjudication (sensitivity analysis for annotation reliability). "
      "Random stratum: non-candidate items (R), which do not depend on the TF-IDF-based selection of candidates. Macro-F1 with design weights N/n; "
      "95% CIs from 2,000 bootstrap resamples within strata, seed-averaged; for all gold items the values and CIs are those of Table 5. TRSAv1 and winvoker transformers: three epochs. "
      "Verdicts for every pair of models on each item set: Table 10. n_eff = (Σw)² / Σw² (Kish). † Secondary analysis: zero-shot, single prompt.")

json.dump(TABLES, open(OUT / "supplement_tables.json", "w"), indent=1, ensure_ascii=False)
print("supplement tables:", ", ".join(TABLES))
