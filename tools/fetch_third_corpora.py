"""Download the two third-party review corpora used as additional neutral references, at the revisions used in the paper,
and pack them as faz4_r1_derlemler.zip. The texts are not part of this repository (see DATA_SHARING.md).

    pip install datasets huggingface_hub
    python tools/fetch_third_corpora.py faz4_r1_derlemler.zip

Same loading rules as fetch_corpus() in notebooks/Faz4_R1.ipynb."""
import json, sys, zipfile, io
import pandas as pd
from datasets import load_dataset

CORPORA = {"vitamin": ("turkish-nlp-suite/vitamins-supplements-reviews", "c4c0928ed0a5c60a08ef7205564967e3cde3ae9e",
                       {1: 12404, 2: 4767, 3: 10442, 4: 23252, 5: 187725}),
           "musteri": ("turkish-nlp-suite/MusteriYorumlari", "7579c67929d30832253649fb21bab99185c8b9cd",
                       {1: 12873, 2: 11472, 3: 18054, 4: 31207, 5: 30314})}
out = sys.argv[1] if len(sys.argv) > 1 else "faz4_r1_derlemler.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for name, (repo, rev, stars) in CORPORA.items():
        ds = load_dataset(repo, revision=rev)
        x = pd.concat([ds[k].to_pandas().assign(split=k) for k in ds], ignore_index=True)
        x["star"] = x.star.astype(int) if name == "vitamin" else x.label.astype(int) + 1
        got = {int(k): int(v) for k, v in x.star.value_counts().items()}
        if got != stars: sys.exit(f"{name}: star counts differ from the version used in the paper: {got}")
        b = io.BytesIO(); x[["text", "star", "split"]].to_parquet(b, index=False)
        z.writestr(f"third_{name}_raw.parquet", b.getvalue())
        z.writestr(f"third_{name}_source.json", json.dumps({"repo": repo, "revision": rev, "n": len(x), "stars": got}, indent=1))
        print(name, len(x), "rows")
print("written:", out)
