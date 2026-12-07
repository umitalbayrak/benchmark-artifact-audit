"""Belgeli eşik incelemesi: gömme benzerliği bantlarından kör, tabakalı çift örneği (tohum 20261203)."""
import hashlib, numpy as np, pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation
from auditkit.loaders import LOADERS
from auditkit import core
SEED = 20261203
h16 = lambda s: hashlib.sha1(str(s).encode("utf-8")).hexdigest()[:16]
PLAN = {"0.90-0.95": {"TMPR": 10, "TMRD": 10, "TRSAv1": 15, "winvoker": 15},
        "0.95-0.98": {"TMRD": 10, "TRSAv1": 20, "winvoker": 20},
        ">=0.98": {"TMRD": 2, "TRSAv1": 24, "winvoker": 24}}
p = pd.read_csv("release_data/embeddings/embed_pairs.csv.gz").drop_duplicates(["dataset", "i", "j"])
p["band"] = pd.cut(p.cos, [0.9, 0.95, 0.98, 1.01], right=False, labels=list(PLAN)).astype(str)
mh = pd.read_csv("release_data/embeddings/embed_meta_hashes.csv.gz")
meta = {}
for d in ["TMPR", "TMRD", "TRSAv1", "winvoker"]:
    x = core.add_keys(LOADERS[d]()); x = x[x.n_words >= 5]
    u = x.groupby("k_norm").agg(text=("text", "first")).reset_index()
    ref = mh[mh.dataset == d]
    assert len(ref) == len(u) and (u.k_norm.map(h16).values == ref.k_norm_sha1_16.values).all(), d
    meta[d] = u
rows = []
for band, alloc in PLAN.items():
    for d, n in alloc.items():
        q = p[(p.dataset == d) & (p.band == band)]
        assert len(q) >= n, (band, d, len(q))
        for _, r in q.sample(n, random_state=SEED).iterrows():
            rows.append(dict(dataset=d, band=band, i=int(r.i), j=int(r.j), cos=float(r.cos),
                             metin1=meta[d].text.iloc[int(r.i)], metin2=meta[d].text.iloc[int(r.j)],
                             pool=len(q)))
k = pd.DataFrame(rows).sample(frac=1, random_state=SEED).reset_index(drop=True)
k.insert(0, "cift_id", [f"C{n+1:03d}" for n in range(len(k))])
import os; os.makedirs("out", exist_ok=True)
k[["cift_id", "dataset", "band", "i", "j", "cos", "pool"]].to_csv("out/threshold_key.csv", index=False)

F = "Arial"; thin = Side(style="thin", color="BBBBBB"); bd = Border(left=thin, right=thin, top=thin, bottom=thin)
wb = Workbook(); a = wb.active; a.title = "Aciklama"
lines = [("Anlamsal kopya eşiği — belgeli inceleme", True),
 ("Amaç: gömme benzerliği bantlarının (0,90–0,95 / 0,95–0,98 / ≥0,98) ne tür metin çiftleri içerdiğini kayıt altına almak.", False),
 ("150 çift var. Benzerlik değeri ve bant bilerek gizlendi; sıra karıştırıldı. Anahtar dosyasını değerlendirme bitmeden açmayın.", False),
 ("Doldurulacak hücreler: 'Inceleme' sayfasında sarı 'Karar' sütunu (açılır listeden seçin). 'Not' sütunu isteğe bağlı.", False),
 ("", False), ("Karar ölçütü", True),
 ("Kopya — İki metin aynı yorumdur. Fark yalnızca yazım, büyük/küçük harf, noktalama, ek, kelime sırası veya anlamı değiştirmeyen tek bir kelimedir.", False),
 ("Parafraz — Aynı anlam ve aynı duygu yönü, ama ifade belirgin biçimde farklı (kalıp cümlelerin farklı sözcüklerle kurulması dahil).", False),
 ("Farkli — Konu benzer olsa bile içerik, ürün/nesne veya duygu yönü farklı.", False),
 ("Kararsız kalırsanız daha düşük benzerlik kategorisini seçin (Kopya yerine Parafraz, Parafraz yerine Farkli).", False),
 ("", False), ("Örnek (bu satır değerlendirmeye dahil değildir)", True)]
for r, (t, b) in enumerate(lines, 1):
    c = a.cell(r, 1, t); c.font = Font(name=F, bold=b, size=12 if r == 1 else 10); c.alignment = Alignment(wrap_text=True, vertical="top")
r0 = len(lines) + 1
for j, v in enumerate(["Metin 1", "Metin 2", "Karar"], 1):
    c = a.cell(r0, j, v); c.font = Font(name=F, bold=True); c.border = bd
for j, v in enumerate(["uygun fiyata harika bir ürün", "Uygun fiyatlı harika bir ürün", "Kopya"], 1):
    c = a.cell(r0 + 1, j, v); c.font = Font(name=F); c.border = bd
a.cell(r0 + 3, 1, "Tamamlanan çift sayısı:").font = Font(name=F, bold=True)
a.cell(r0 + 3, 2, "=COUNTA(Inceleme!D2:D151)").font = Font(name=F)
a.cell(r0 + 4, 1, "Toplam çift: 150 (kullanıcının talebiyle hazırlanan örneklem; tohum 20261203)").font = Font(name=F, italic=True)
a.column_dimensions["A"].width = 95; a.column_dimensions["B"].width = 40; a.column_dimensions["C"].width = 14

s = wb.create_sheet("Inceleme")
for j, v in enumerate(["Çift", "Metin 1", "Metin 2", "Karar", "Not"], 1):
    c = s.cell(1, j, v); c.font = Font(name=F, bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="404040")
    c.alignment = Alignment(horizontal="center", vertical="center"); c.border = bd
yellow = PatternFill("solid", fgColor="FFFF00")
for n, r in k.iterrows():
    for j, v in enumerate([r.cift_id, r.metin1, r.metin2, None, None], 1):
        c = s.cell(n + 2, j, v); c.font = Font(name=F, size=10); c.border = bd
        c.alignment = Alignment(wrap_text=True, vertical="top")
    s.cell(n + 2, 4).fill = yellow; s.cell(n + 2, 4).alignment = Alignment(horizontal="center", vertical="center")
    L = max(len(str(r.metin1)), len(str(r.metin2))); s.row_dimensions[n + 2].height = min(400, max(30, 13.5 * (L // 62 + 1)))
dv = DataValidation(type="list", formula1='"Kopya,Parafraz,Farkli"', allow_blank=True, showErrorMessage=True,
                    errorTitle="Geçersiz", error="Listeden seçin: Kopya, Parafraz veya Farkli")
s.add_data_validation(dv); dv.add("D2:D151")
for col, wd in zip("ABCDE", [7, 62, 62, 12, 28]): s.column_dimensions[col].width = wd
s.freeze_panes = "B2"; wb.active = 1
wb.save("out/threshold_sheet.xlsx")   # contains benchmark texts: do not redistribute
print(k.groupby(["band", "dataset"]).size().unstack(fill_value=0)); print(k.groupby("band").cos.agg(["min", "max"]))
print(k.assign(L=k.metin1.str.len()).L.describe())
