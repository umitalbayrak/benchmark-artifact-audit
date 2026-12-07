"""faz4_r1_extra.zip: anotasyon öğeleri (metin içerir; paketle DAĞITILMAZ). Depo kökünden, tools/prepare_from_release.py sonrası çalıştırılır."""
import sys, zipfile, pandas as pd
fin = pd.read_csv("out/annotation_final.csv")
x = fin[["dataset", "item_id", "stratum", "text", "orig_label", "gold_final"]].reset_index(drop=True)
out = sys.argv[1]
x.to_parquet(f"{out}/annotation_items.parquet", index=False)
with zipfile.ZipFile(f"{out}/faz4_r1_extra.zip", "w", zipfile.ZIP_DEFLATED) as z:
    z.write(f"{out}/annotation_items.parquet", "annotation_items.parquet")
print(len(x), "öğe")
