"""Agreement of externally provided LLM relabels (GPT-4o-mini labels of Ezin et al., 2024 / Savran Kiziltepe et al., 2025)
with the human gold labels on the audited TRSAv1 and winvoker items. Same estimators as the llm_vs_gold block of rev_is1.py.

    python rev_extlabels.py <labels.xlsx> <annotation_items.parquet> <repo_root> <out.json>

The label file was provided by the authors for this comparison only and is NOT redistributed; annotation_items.parquet
(tools: make_faz4_r1_extra.py) holds benchmark text and original labels and is not redistributed either.
Only the derived counts and shares in <out.json> are shared."""
import sys, json, numpy as np, pandas as pd
LAB, ITEMS, REPO, OUTJ = sys.argv[1:5]
B = 2000; r4 = lambda v: None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 4)
ci = lambda a: [r4(np.percentile(a, 2.5)), r4(np.percentile(a, 97.5))]
lab = pd.read_excel(LAB, sheet_name="yorumlar")
lab["ext"] = lab.chatgpt4mini.str.lower()
items = pd.read_parquet(ITEMS)[["dataset", "item_id", "stratum", "orig_label", "gold_final"]]
out = {"labels": "ChatGPT-4o-mini relabels provided by the authors of Ezin et al. (2024) / Savran Kiziltepe et al. (2025) on 9 December 2026; not redistributed",
       "scope": "rateable items of strata A and R (gold sets) with a provided label; weights N/n of the full design",
       "provided": {}}
for d, q in lab.groupby("dataset"):
    out["provided"][d] = {"items_sent": int(len(q)), "labels_returned": int(q.ext.notna().sum()), "id_and_text_verified": int((q.gecerlilik == "Geçerli").sum()),
                          "matched_by_text_only": int(q.gecerlilik.isin(["Geçerli (yalnız metin)", "Şüpheli"]).sum()), "text_only_with_conflicting_labels": int(q.gecerlilik_nedeni.astype(str).str.contains("farklı etiket").sum()),
                          "not_in_relabelled_corpus": int(q.ext.isna().sum()), "returned_label_counts": q.ext.value_counts().to_dict()}
def stats(z, ii, col):
    y, o_, p, w = z.label.values[ii], z.orig_label.values[ii], z[col].values[ii], z.weight.values[ii]; e = y != o_
    sh = lambda num, den: float(w[num].sum() / w[den].sum()) if w[den].sum() else np.nan
    al = np.ones(len(w), bool); flag = p != o_
    return dict(on_errors_llm_equals_gold=sh(e & (p == y), e), on_errors_llm_equals_original=sh(e & (p == o_), e), on_errors_llm_other=sh(e & (p != y) & (p != o_), e),
                on_correct_llm_disagrees=sh(~e & flag, ~e), accuracy_original_labels=sh(y == o_, al), accuracy_llm_labels=sh(p == y, al),
                accuracy_change_llm_minus_original=sh(p == y, al) - sh(y == o_, al))
def block(z, col, boot=True):
    y, o_, p, st = z.label.values, z.orig_label.values, z[col].values, z.stratum.values; err = y != o_
    pt = stats(z, np.arange(len(z)), col)
    r = {"n_rateable": int(len(z)), "n_errors": int(err.sum()), "n_correct_labels": int((~err).sum()),
         "raw": {"errors_llm_equals_gold": int((err & (p == y)).sum()), "errors_llm_equals_original": int((err & (p == o_)).sum()), "errors_llm_other": int((err & (p != y) & (p != o_)).sum()),
                 "correct_llm_disagrees": int((~err & (p != o_)).sum()), "llm_equals_gold": int((p == y).sum()), "original_equals_gold": int((~err).sum())},
         "weighted": {k: r4(v) for k, v in pt.items()},
         "by_stratum_raw": {s: {"n": int((st == s).sum()), "n_errors": int((err & (st == s)).sum()), "errors_llm_equals_gold": int((err & (p == y) & (st == s)).sum()),
                                "n_correct": int((~err & (st == s)).sum()), "correct_llm_disagrees": int((~err & (p != o_) & (st == s)).sum())} for s in "AR"}}
    if boot:
        rng = np.random.default_rng(0); by = [np.where(st == s)[0] for s in "AR"]
        bs = [stats(z, np.concatenate([rng.choice(v, len(v)) for v in by]), col) for _ in range(B)]
        r["ci"] = {k: ci([b[k] for b in bs if not np.isnan(b[k])]) for k in pt}
    e = z[z.label != z.orig_label]
    r["by_error_type"] = sorted([dict(original=a, gold=b, n=int(len(q)), llm_equals_gold=int((q[col] == b).sum()), llm_equals_original=int((q[col] == a).sum()),
                                      llm_other=int(((q[col] != a) & (q[col] != b)).sum())) for (a, b), q in e.groupby(["orig_label", "label"])], key=lambda t: -t["n"])
    return r
for d in ("TRSAv1", "winvoker"):
    g = pd.read_csv(f"{REPO}/release_data/splits/gold_{d}.csv").rename(columns={"gold_label": "label"})
    qw = pd.read_parquet(f"{REPO}/release_data/predictions/faz4_llm/{d}_gold.parquet").set_index("idx").loc[g.index].pred.values
    g = g.assign(qwen=qw).merge(items[items.dataset == d][["item_id", "orig_label"]].drop_duplicates("item_id"), on="item_id", how="left")
    g = g.merge(lab[["item_id", "ext", "gecerlilik"]], on="item_id", how="left")
    assert g.orig_label.notna().all()
    m = g[g.ext.notna()].reset_index(drop=True); u = g[g.ext.isna()]
    o = out[d] = {"gold_set": {"n": int(len(g)), "n_errors": int((g.label != g.orig_label).sum()), "kish_neff": r4(g.weight.sum() ** 2 / (g.weight ** 2).sum())},
                  "matched": {"n": int(len(m)), "by_stratum": m.stratum.value_counts().to_dict(), "n_errors": int((m.label != m.orig_label).sum()),
                              "weighted_share_of_gold_population": r4(m.weight.sum() / g.weight.sum()), "kish_neff": r4(m.weight.sum() ** 2 / (m.weight ** 2).sum()),
                              "gold_label_counts": m.label.value_counts().to_dict(), "orig_label_counts": m.orig_label.value_counts().to_dict()},
                  "unmatched": {"n": int(len(u)), "by_stratum": u.stratum.value_counts().to_dict(), "n_errors": int((u.label != u.orig_label).sum()),
                                "gold_label_counts": u.label.value_counts().to_dict(), "orig_label_counts": u.orig_label.value_counts().to_dict()},
                  "external_llm": block(m, "ext"), "qwen_same_items": block(m, "qwen"), "qwen_all_gold_items": block(g, "qwen", boot=False)}
    v = m[m.gecerlilik == "Geçerli"].reset_index(drop=True)
    o["external_llm_id_verified_only"] = block(v, "ext") if len(v) < len(m) else "identical to external_llm (all matched gold items are ID-verified)"
    o["external_vs_qwen_same_items"] = {"agree": int((m.ext == m.qwen).sum()), "n": int(len(m)),
        "errors_both_gold": int(((m.label != m.orig_label) & (m.ext == m.label) & (m.qwen == m.label)).sum()),
        "errors_only_external_gold": int(((m.label != m.orig_label) & (m.ext == m.label) & (m.qwen != m.label)).sum()),
        "errors_only_qwen_gold": int(((m.label != m.orig_label) & (m.ext != m.label) & (m.qwen == m.label)).sum()),
        "errors_neither_gold": int(((m.label != m.orig_label) & (m.ext != m.label) & (m.qwen != m.label)).sum())}
    # gold-neutral items
    n = m[m.label == "neutral"]; o["gold_neutral"] = {"n": int(len(n)), "external_neutral": int((n.ext == "neutral").sum()), "qwen_neutral": int((n.qwen == "neutral").sum()),
        "n_in_full_gold_set": int((g.label == "neutral").sum())}
    o["neutral_predictions"] = {"external_on_polar_gold": int(((m.label != "neutral") & (m.ext == "neutral")).sum()), "qwen_on_polar_gold": int(((m.label != "neutral") & (m.qwen == "neutral")).sum()),
                                "n_polar_gold": int((m.label != "neutral").sum())}
# all audited TRSAv1 items with a gold class label (strata A, R, E, H), unweighted
a = items[(items.dataset == "TRSAv1") & items.gold_final.isin(["positive", "negative", "neutral"])].drop_duplicates("item_id").merge(lab[["item_id", "ext"]], on="item_id")
out["TRSAv1_all_audited_unweighted"] = {"n": int(len(a)), "external_equals_gold": int((a.ext == a.gold_final).sum()), "original_equals_gold": int((a.orig_label == a.gold_final).sum()),
    "gold_neutral": int((a.gold_final == "neutral").sum()), "gold_neutral_external_neutral": int(((a.gold_final == "neutral") & (a.ext == "neutral")).sum())}
h = items[(items.dataset == "TRSAv1") & (items.stratum == "H")].merge(lab[["item_id", "ext"]], on="item_id")
out["TRSAv1_H_stratum"] = {"n": int(len(h)), "gold_counts": h.gold_final.value_counts().to_dict(), "external_counts": h.ext.value_counts().to_dict(),
                           "external_equals_gold": int((h.ext == h.gold_final).sum())}
json.dump({"external_llm_vs_gold": out}, open(OUTJ, "w"), indent=1, ensure_ascii=False)
print("done")
