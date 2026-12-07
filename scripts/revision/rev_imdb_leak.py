"""Revision job 1: IMDB leakage count (Table 3: 0.49%; Section 4.3: 125) verified from raw data.
Usage: PYTHONPATH=. python3 scripts/revision/rev_imdb_leak.py <out_json>"""
import hashlib, json, sys, os
from pathlib import Path
import numpy as np, pandas as pd
from auditkit import core
rows = []
for split in ("train", "test"):
    for lab in ("pos", "neg"):
        for f in sorted((Path("data/imdb/aclImdb") / split / lab).glob("*.txt")):
            rows.append((f.read_text(encoding="utf-8").replace("<br />", " "), "positive" if lab == "pos" else "negative", split, f"{split}/{lab}/{f.stem}"))
df = pd.DataFrame(rows, columns=["text", "label", "split", "doc_id"])
df["k"] = df.text.map(core.normalize)
tr = set(df.k[df.split == "train"]); te = df[df.split == "test"].set_index("doc_id")
exact = te.k.isin(tr)
raw_exact = te.text.isin(set(df.text[df.split == "train"]))
C = pd.read_parquet("release_data/predictions/imdb/imdb_preds_classical.parquet")
K = pd.read_parquet("release_data/predictions/imdb/imdb_test_keys.parquet")
C = C.set_index("doc_id"); assert set(C.index) == set(te.index); te = te.loc[C.index]; exact = exact.loc[C.index]
assert (te.text.map(lambda t: hashlib.md5(t.encode("utf-8")).hexdigest()) == C.h).all()
reason = C.clean_drop_reason
assert int(((reason == "exact_in_train") != exact).sum()) == 0, "released exact flags differ from raw recomputation"
S = {"exact_normalized": exact.values, "near_duplicate_only": (reason == "neardup_in_train").values}
S["exact_or_near"] = S["exact_normalized"] | S["near_duplicate_only"]
out = json.load(open(sys.argv[1])) if os.path.exists(sys.argv[1]) else {}
o = out["imdb_leakage"] = {"test_rows": len(te), "identical_raw_text_in_train": int(raw_exact.sum()),
    "counts": {k: int(v.sum()) for k, v in S.items()}, "share_pct": {k: round(100 * float(v.mean()), 3) for k, v in S.items()},
    "clean_drop_reasons": reason[reason != ""].value_counts().to_dict()}
y = te.label.values
P = {m: [C[f"pred_{m}"].values] for m in ("tfidf_lr", "tfidf_svm", "nb")}
for m in ("bert", "roberta"):
    P[m] = []
    for s in range(3):
        p = pd.read_parquet(f"release_data/predictions/imdb/pred_{m}_s{s}.parquet").drop_duplicates("h").set_index("h").pred
        v = C.h.map(p); assert v.notna().all(); P[m].append(v.values)
cl = (reason == "").values
o["accuracy"] = {}
for m, arrs in P.items():
    r = {k: round(float(np.mean([(a[v] == y[v]).mean() for a in arrs])), 4) for k, v in S.items() if v.sum()}
    r["dirty"] = float(np.mean([(a == y).mean() for a in arrs])); r["clean"] = float(np.mean([(a[cl] == y[cl]).mean() for a in arrs]))
    r["clean_minus_dirty_points"] = round(100 * (r["clean"] - r["dirty"]), 3); r["dirty"] = round(r["dirty"], 4); r["clean"] = round(r["clean"], 4)
    o["accuracy"][m] = r
llm = pd.read_parquet("release_data/predictions/imdb/llm.parquet").drop_duplicates("h").set_index("h").pred
v = C.h.map(llm)
o["llm_on_leaked"] = {k: dict(n_with_prediction=int((v.notna().values & s).sum()), acc=round(float((v.values[v.notna().values & s] == y[v.notna().values & s]).mean()), 4)) for k, s in S.items() if (v.notna().values & s).sum()}
o["decision"] = "Leakage as defined in Section 3.2.3 (normalized key also in the official training split) = exact_normalized. The 125 in Section 4.3 are all rows the cleaning step removed for train overlap (exact + near duplicate)."
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(json.dumps(o, indent=1))
