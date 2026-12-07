"""Collect all revision tables into one workbook; every block names its source JSON field.
Usage: python3 scripts/revision/rev_tables.py <kod_dir_with_json> <esik_csv> <out_xlsx>"""
import ast, json, sys
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
J, ESIK, OUT = sys.argv[1:4]
R = json.load(open(f"{J}/rev_results.json")); X = json.load(open(f"{J}/rev_extra.json")); N = json.load(open(f"{J}/rev_is1.json"))
DS = ["TMPR", "TMRD", "TRSAv1", "winvoker"]; MAIN = ["tfidf", "berturk", "xlmr"]; ALL = MAIN + ["llm"]
NM = {"tfidf": "TF-IDF+LR", "berturk": "BERTurk", "xlmr": "XLM-R", "llm": "Qwen3-8B"}
VERDICT = {"confirmed": "doğrulandı", "contradicted": "çelişiyor", "inconclusive": "karar verilemez"}
CLS = {"negative": "negatif", "neutral": "nötr", "positive": "pozitif", "ambiguous": "belirsiz", "offtopic": "konu dışı"}
def pair(k): return " − ".join(NM[a] for a in k.split("-"))
def ciS(c): return f"[{c[0]:.3f}, {c[1]:.3f}]"

wb = Workbook(); index = []
F = "Arial"; HFILL = PatternFill("solid", fgColor="D9E1F2"); thin = Side(style="thin", color="BFBFBF")
class Sheet:
    def __init__(s, name, title, note=None):
        s.ws = wb.create_sheet(name); s.r = 1; s.widths = {}
        s.line(title, Font(name=F, bold=True, size=13))
        if note: s.line(note, Font(name=F, italic=True, size=9))
        index.append((name, title, []))
    def line(s, text, font): s.ws.cell(s.r, 1, text).font = font; s.r += 1
    def block(s, caption, source, header, rows, fmts=None):
        s.r += 1
        s.line(caption, Font(name=F, bold=True, size=10)); s.line("Kaynak: " + source, Font(name=F, size=8, color="595959"))
        index[-1][2].append(source)
        for j, h in enumerate(header, 1):
            c = s.ws.cell(s.r, j, h); c.font = Font(name=F, bold=True, size=10); c.fill = HFILL
            c.alignment = Alignment(wrap_text=True, vertical="top"); c.border = Border(bottom=thin)
        s.r += 1
        for row in rows:
            for j, v in enumerate(row, 1):
                if isinstance(v, str) and v.startswith("=?"): v = v[1:].replace("{r}", str(s.r)); v = "=" + v[1:]
                c = s.ws.cell(s.r, j, v); c.font = Font(name=F, size=10)
                f = (fmts or {}).get(header[j - 1])
                if f: c.number_format = f
                elif isinstance(v, float): c.number_format = "0.000"
                w = len(f"{v:.3f}" if isinstance(v, float) else str(v if v is not None else ""))
                if isinstance(v, str) and v.startswith("="): w = 10
                s.widths[j] = max(s.widths.get(j, 10), min(w + 2, 34))
            s.r += 1
        for j, h in enumerate(header, 1): s.widths[j] = max(s.widths.get(j, 10), min(len(h) // 2 + 4, 22))
    def done(s):
        for j, w in s.widths.items(): s.ws.column_dimensions[get_column_letter(j)].width = w
        s.ws.page_setup.orientation = "landscape"; s.ws.page_setup.fitToWidth = 1; s.ws.page_setup.fitToHeight = 0
        s.ws.sheet_properties.pageSetUpPr.fitToPage = True
PCT = "0.0%"

# 1 negative control
n = N["negative_control"]
s = Sheet("Negatif kontrol", "Bulaşma analizi ve yeniden kurulan negatif kontrol (winvoker → TMRD tohum 0 testi, TF-IDF+LR)",
          f"TMRD testi {n['n_test']} metin; winvoker eğitiminde de geçen {n['n_overlap']}, geçmeyen {n['n_nonoverlap']}. Makalede bu bölümün tüm sayıları yeniden eğitilen modellerden alınır (plan dosyası, karar 17); ilk gönderimdeki değerler karşılaştırma için en altta.")
G = [("overlap_all", "örtüşen (tümü)"), ("overlap_in_subsample", "örtüşen, alt örneklemde VAR"), ("overlap_absent", "örtüşen, alt örneklemde YOK"), ("nonoverlap", "örtüşmeyen")]
rows = [["tam eğitim", "—", lab, v["n"], v["neutral_excluded"], v["acc_excl_neutral"], v["acc_neutral_as_error"]] for lab, v in (("örtüşen (tümü)", n["full_model"]["overlap"]), ("örtüşmeyen", n["full_model"]["nonoverlap"]))]
for sd, z in n["seeds"].items():
    rows += [["100 bin", sd, lab, *[z["sub_model"][k][c] for c in ("n", "neutral_excluded", "acc_excl_neutral", "acc_neutral_as_error")]] for k, lab in G]
    rows += [["tam eğitim (aynı alt grup)", sd, lab, *[z["full_model_same_groups"][k][c] for c in ("n", "neutral_excluded", "acc_excl_neutral", "acc_neutral_as_error")]] for k, lab in G[1:3]]
s.block("Grup doğrulukları", "rev_is1.json :: negative_control.full_model, .seeds.s*.sub_model, .seeds.s*.full_model_same_groups",
        ["model", "alt örneklem tohumu", "grup", "n", "dışlanan nötr tahmin", "doğruluk (nötr tahmin dışlanmış)", "doğruluk (nötr = hata)"], rows)
rows = []
def addc(model, sd, name, obj):
    for mode, ml in (("excl_neutral", "nötr dışlanmış"), ("neutral_as_error", "nötr = hata")):
        v = obj[mode]; rows.append([model, sd, name, ml, v["n_a"], v["n_b"], v["acc_a"], v["acc_b"], v["diff"], v["ci"][0], v["ci"][1], v["p_ztest"], v["p_fisher"], v["odds_ratio_length_controlled"], v["p_length_controlled"]])
addc("tam eğitim", "—", "örtüşen − örtüşmeyen", n["full_model"]["overlap_vs_nonoverlap"])
for sd, z in n["seeds"].items():
    addc("100 bin", sd, "örtüşen (tümü) − örtüşmeyen (eski kontrol)", z["sub_model"]["overlap_all_vs_nonoverlap"])
    addc("100 bin", sd, "örtüşen YOK − örtüşmeyen (yeni kontrol)", z["sub_model"]["absent_vs_nonoverlap"])
    addc("100 bin", sd, "örtüşen VAR − örtüşmeyen", z["sub_model"]["insub_vs_nonoverlap"])
    addc("tam eğitim", sd, "örtüşen YOK (aynı grup) − örtüşmeyen", z["full_model_same_groups"]["absent_vs_nonoverlap"])
s.block("Farklar", "rev_is1.json :: negative_control.*.overlap_vs_nonoverlap / *_vs_nonoverlap",
        ["model", "tohum", "karşılaştırma", "skorlama", "n (a)", "n (b)", "doğruluk a", "doğruluk b", "fark", "GA alt", "GA üst", "p (z)", "p (Fisher)", "olasılık oranı (uzunluk kontrollü)", "p (uzunluk kontrollü)"], rows,
        {"p (z)": "0.0000", "p (Fisher)": "0.0000", "p (uzunluk kontrollü)": "0.00E+00"})
s.block("Farkların farkı: tam eğitimin 100 bin modeline göre kazancı (nötr = hata)", "rev_is1.json :: negative_control.seeds.s*.did_full_minus_sub",
        ["tohum", "kazanç: örtüşen, alt örneklemde YOK", "kazanç: örtüşmeyen", "fark", "GA alt", "GA üst"],
        [[sd, z["did_full_minus_sub"]["gain_overlap_absent"], z["did_full_minus_sub"]["gain_nonoverlap"], z["did_full_minus_sub"]["difference"], *z["did_full_minus_sub"]["ci"]] for sd, z in n["seeds"].items()])
s.block("Tohum ortalamaları", "rev_is1.json :: negative_control.seed_mean", ["alan", "değer"], [[k, v] for k, v in n["seed_mean"].items()])
rl = n["released_full_model"]; fm = n["full_model"]
s.block("Tam eğitim modeli: paketteki (makaledeki) değerler ve bu ortamdaki yeniden eğitim", "rev_is1.json :: negative_control.released_full_model, .full_model",
        ["grup", "n", "paket: doğruluk (nötr dışlanmış)", "paket: dışlanan nötr payı", "yeniden eğitim: doğruluk (nötr dışlanmış)", "yeniden eğitim: dışlanan nötr n"],
        [[l, rl[k]["n"], rl[k]["acc_excl_neutral_pred"], rl[k]["neutral_pred_share"], fm[k]["acc_excl_neutral"], fm[k]["neutral_excluded"]] for k, l in (("overlap", "örtüşen"), ("nonoverlap", "örtüşmeyen"))], {"paket: dışlanan nötr payı": "0.00%"})
if "by_length_quartile" in fm:
    s.block("Tam eğitim modeli (yeniden eğitim): uzunluk çeyreklerinde örtüşen ve örtüşmeyen", "rev_is1.json :: negative_control.full_model.by_length_quartile",
            ["çeyrek", "kelime (en az)", "kelime (en çok)", "n örtüşen", "n örtüşmeyen", "doğruluk örtüşen", "doğruluk örtüşmeyen", "fark (puan)"],
            [[q["quartile"], q["words_min"], q["words_max"], q["n_overlap"], q["n_nonoverlap"], q["acc_overlap"], q["acc_nonoverlap"], q["gap_points"]] for q in fm["by_length_quartile"]], {"fark (puan)": "0.0"})
    s.block("Tam eğitim modeli (yeniden eğitim): tüm test ve örtüşmeyen alt küme", "rev_is1.json :: negative_control.full_model.mixed_acc_excl_neutral, .nonoverlap.acc_excl_neutral, .mixed_minus_nonoverlap_points",
            ["tüm TMRD testi", "örtüşmeyen alt küme", "fark (puan)"], [[fm["mixed_acc_excl_neutral"], fm["nonoverlap"]["acc_excl_neutral"], fm["mixed_minus_nonoverlap_points"]]], {"fark (puan)": "0.0"})
s.block("Uzunluk kontrollü olasılık oranı", "rev_is1.json :: negative_control.released_full_model, .full_model.overlap_vs_nonoverlap.excl_neutral", ["koşu", "olasılık oranı", "p"],
        [["paket (makale)", rl["length_controlled_odds_ratio"], rl["length_controlled_p"]], ["yeniden eğitim", fm["overlap_vs_nonoverlap"]["excl_neutral"]["odds_ratio_length_controlled"], fm["overlap_vs_nonoverlap"]["excl_neutral"]["p_length_controlled"]]], {"p": "0.00E+00"})
s.done()

# 2 IMDB
m = N["imdb_leakage"]
s = Sheet("IMDB sızıntı", "IMDB resmî bölme sızıntısı: 123 mü 125 mi", "Bölüm 3.2.3 tanımı (normalize metin eğitimde de geçiyor) = 123. 125 = temizlik adımında eğitim örtüşmesi için çıkarılan satırlar (123 birebir + 2 yakın kopya).")
s.block("Sayılar", "rev_is1.json :: imdb_leakage.counts, .share_pct", ["küme", "satır", "test içindeki pay (%)"],
        [[l, m["counts"][k], m["share_pct"][k]] for k, l in (("exact_normalized", "birebir / normalize"), ("near_duplicate_only", "yalnız yakın kopya"), ("exact_or_near", "toplam"))])
s.block("Alt küme doğrulukları (transformer: 3 tohum ortalaması)", "rev_is1.json :: imdb_leakage.accuracy",
        ["model", "sızan 123", "yakın kopya 2", "toplam 125", "test (özgün)", "test (temiz)", "temiz − özgün (puan)"],
        [[k, v["exact_normalized"], v["near_duplicate_only"], v["exact_or_near"], v["dirty"], v["clean"], v["clean_minus_dirty_points"]] for k, v in m["accuracy"].items()])
s.done()

# 3 benchmark pairs
b = N["benchmark_pairs"]
s = Sheet("Benchmark model farkları", "Benchmark testinde tohum ortalamalı model farkları", b["method"] + ". McNemar sütunları tohum tohum. Altın güç sayfasındaki 'benchmark farkı' ile 0,0001'lik farklar yuvarlama sırasından gelir.")
s.block("Model skorları", "rev_is1.json :: benchmark_pairs.<veri>.models", ["veri", "model", "makro-F1", "GA", "doğruluk", "GA "],
        [[d, NM[k], v["macro_f1"], ciS(v["macro_f1_ci"]), v["acc"], ciS(v["acc_ci"])] for d in DS for k, v in b[d]["models"].items()])
rows = []
for d in DS:
    for k, v in b[d]["pairs"].items():
        p = v["per_seed"]
        rows.append([d, pair(k), v["macro_f1"]["diff"], v["macro_f1"]["ci"][0], v["macro_f1"]["ci"][1], v["macro_f1"]["p_boot"], v["acc"]["diff"], v["acc"]["ci"][0], v["acc"]["ci"][1],
                     *[x["macro_f1_diff"] for x in p], *[x["p_mcnemar"] for x in p], v["n_seeds_mcnemar_p_below_05"]])
s.block("Çift farkları", "rev_is1.json :: benchmark_pairs.<veri>.pairs",
        ["veri", "çift", "Δ makro-F1", "GA alt", "GA üst", "p (bootstrap)", "Δ doğruluk", "GA alt ", "GA üst ", "Δ F1 s0", "Δ F1 s1", "Δ F1 s2", "McNemar p s0", "McNemar p s1", "McNemar p s2", "p<0,05 olan tohum"], rows,
        {"McNemar p s0": "0.00E+00", "McNemar p s1": "0.00E+00", "McNemar p s2": "0.00E+00"})
s.done()

# 4 neutral reference
q = N["neutral_reference_reverse"]
s = Sheet("Nötr referans ters yön", "Nötr referans, ters yön: TRSAv1 ile eğitilen TF-IDF, winvoker altın kümesinde", "Altın küme 193 öğe, 20 altın-nötr (ağırlıklı pay %3,9). Tasarım ağırlıklı; tohum ortalaması (sayılar kesirli olabilir). winvoker 100 bin sütunu paketteki tahminlerdir.")
MS = [("trsav1_model", "TRSAv1 ile eğitilmiş"), ("winvoker100k_model", "winvoker 100 bin"), ("full", "winvoker tam eğitim")]
get = lambda k: q["winvoker_full_model"] if k == "full" else q["models_seed_mean"][k]
s.block("Sınıf bazında", "rev_is1.json :: neutral_reference_reverse.models_seed_mean, .winvoker_full_model",
        ["model", "sınıf", "kesinlik", "duyarlılık", "F1", "altın n", "tahmin n", "doğru n"],
        [[l, CLS[c], *[get(k)[c][f] for f in ("precision", "recall", "f1", "n_gold", "n_pred", "n_correct")]] for k, l in MS for c in ("negative", "neutral", "positive")])
s.block("Özet", "rev_is1.json :: neutral_reference_reverse.models_seed_mean, .winvoker_full_model",
        ["model", "makro-F1", "ağırlıklı doğruluk", "ağırlıklı nötr tahmin payı", "bulunan altın-nötr (/20)", "polar öğede yanlış nötr (/173)", "AUC p(nötr), tohum ort."],
        [[l, get(k)["macro_f1"], get(k)["weighted_acc"], get(k)["pred_neutral_share_w"], get(k)["neutral_found"], get(k)["false_neutral_on_polar"][0], get(k)["auc_pneutral_goldneutral_vs_rest"]] for k, l in MS], {"ağırlıklı nötr tahmin payı": PCT})
t = q["threshold_free"]
s.block("Eşikten bağımsız karşılaştırma", "rev_is1.json :: neutral_reference_reverse.threshold_free", ["ölçü", "TRSAv1 modeli", "winvoker 100 bin", "not"],
        [["AUC p(nötr)", t["auc"]["trsav1_model"][0], t["auc"]["winvoker100k_model"][0], f"GA {ciS(t['auc']['trsav1_model'][1])} / {ciS(t['auc']['winvoker100k_model'][1])}"],
         ["AUC farkı", t["auc_difference_trsav1_minus_winvoker"][0], None, "GA " + ciS(t["auc_difference_trsav1_minus_winvoker"][1])]] +
        [[f"en yüksek {k} p(nötr) içinde altın-nötr (s0/s1/s2)", " / ".join(map(str, v["trsav1_model"])), " / ".join(map(str, v["winvoker100k_model"])), f"rastgele beklenti {v['chance_expectation']}"] for k, v in t["top_k_by_pneutral"].items()])
s.block("Tohum başına ve eşleştirilmiş test (20 altın-nötr)", "rev_is1.json :: neutral_reference_reverse.per_seed_neutral_found, .mcnemar_on_gold_neutral",
        ["tohum", "TRSAv1 modeli bulduğu", "winvoker modeli bulduğu", "yalnız TRSAv1", "yalnız winvoker", "kesin McNemar p"],
        [[f"s{i}", q["per_seed_neutral_found"]["trsav1_model"][i], q["per_seed_neutral_found"]["winvoker100k_model"][i], q["mcnemar_on_gold_neutral"][f"s{i}"]["trsav1_only"], q["mcnemar_on_gold_neutral"][f"s{i}"]["winvoker_only"], q["mcnemar_on_gold_neutral"][f"s{i}"]["p_exact"]] for i in range(3)], {"kesin McNemar p": "0.0000"})
gi = q["gold_neutral_items"]
s.block("Öğe düzeyi", "rev_is1.json :: neutral_reference_reverse.gold_neutral_items, .llm_neutral_found", ["ölçü", "öğe (/20)"],
        [["TRSAv1 modeli üç tohumda da buldu", gi["found_by_trsav1_all_seeds"]], ["TRSAv1 modeli en az bir tohumda buldu", gi["found_by_trsav1_any_seed"]], ["Qwen3-8B buldu", q["llm_neutral_found"][0]],
         ["Qwen3-8B ve TRSAv1 çoğunluğu birlikte buldu", gi["found_by_llm_and_trsav1_majority"]], ["Qwen3-8B de hiçbir TRSAv1 tohumu da bulamadı", gi["found_by_neither_llm_nor_any_trsav1_seed"]]])
o = q["on_trsav1"]
s.block("Aynı iki model TRSAv1 üzerinde", "rev_is1.json :: neutral_reference_reverse.on_trsav1", ["ölçü", "TRSAv1 modeli (alan içi)", "winvoker 100 bin (alan dışı)"],
        [[l, o["trsav1_model"][k], o["winvoker100k_model"][k]] for k, l in (("trsav1_gold_neutral_found", "bulunan altın-nötr (/69)"), ("trsav1_gold_neutral_recall", "altın-nötr duyarlılığı"), ("trsav1_gold_polar_pred_neutral_share", "altın-polar öğede nötr tahmin payı"), ("trsav1_test_neutral_labeled_recall", "test: nötr etiketli yorumda nötr tahmin"), ("trsav1_test_pred_neutral_share", "test: tüm nötr tahmin payı"))])
s.done()

# 4b neutral reference, third corpus
if "neutral_reference_third_corpus" in N:
    T3 = N["neutral_reference_third_corpus"]; C3 = [(k, l) for k, l in (("vitamin", "Vitamins-Supplements"), ("musteri", "MüşteriYorumları")) if k in T3]
    s = Sheet("Nötr referans üçüncü derlem", "Nötr referans: nötr sınıfı gerçek yorumlardan oluşan üçüncü derlemlerle eğitilen TF-IDF",
              "1–2 yıldız negatif, 3 nötr, 4–5 pozitif; sınıf dengeli eğitim; üç tohum ortalaması. Karşılaştırma sütunları: TRSAv1 ile ve winvoker 100 bin ile eğitilen modeller (Nötr referans ters yön sayfası).")
    cl = [("n_raw", "ham satır"), ("n_nonempty", "boş olmayan"), ("n_after_conflict", "etiketi çelişenler çıkınca"), ("n_after_dedup", "kopyalar çıkınca"), ("n_ge4_words", "en az 4 kelimeli"),
          ("overlap_ge4_TRSAv1", "TRSAv1 ile ortak (çıkarıldı)"), ("overlap_ge4_TRSAv1_pct", "TRSAv1 ile ortak, %"), ("overlap_ge4_winvoker", "winvoker ile ortak (çıkarıldı)"), ("overlap_ge4_winvoker_pct", "winvoker ile ortak, %"),
          ("removed_eval_match_other", "altın/anotasyon öğesiyle eşleşen (çıkarıldı)"), ("n_final", "kalan")]
    s.block("Derlem temizliği ve örtüşme denetimi", "rev_is1.json :: neutral_reference_third_corpus.<derlem>.cleaning, .source", ["adım"] + [l for _, l in C3],
            [[l] + [T3[k]["cleaning"][f] for k, _ in C3] for f, l in cl] + [[f"kalan: {CLS[c]}"] + [T3[k]["cleaning"]["label_counts"][c] for k, _ in C3] for c in ("negative", "neutral", "positive")]
            + [["eğitim örneklemi (sınıf dengeli)"] + [T3[k]["seed_mean"]["n_train"] for k, _ in C3], ["derlem sürümü (commit)"] + [T3[k]["source"]["revision"][:12] for k, _ in C3]],
            {l: "#,##0.###" for _, l in C3})
    ot = N["neutral_reference_reverse"]["on_trsav1"]; ms = N["neutral_reference_reverse"]["models_seed_mean"]
    ref = {"trsav1_gold_neutral_found": "trsav1_gold_neutral_found", "trsav1_gold_polar_pred_neutral_share": "trsav1_gold_polar_pred_neutral_share", "trsav1_test_neutral_labelled_pred_neutral": "trsav1_test_neutral_labeled_recall"}
    rows = [[l] + [T3[k]["seed_mean"][f] for k, _ in C3] + [ot[m].get(ref.get(f)) if f in ref else None for m in ("trsav1_model", "winvoker100k_model")] for f, l in (
        ("own_test_macro_f1", "kendi testinde makro-F1"), ("own_test_neutral_recall", "kendi testinde nötr duyarlılığı"),
        ("trsav1_neutral_labelled_pred_neutral", "TRSAv1 nötr etiketli tüm yorumlarda nötr tahmin payı"), ("trsav1_test_neutral_labelled_pred_neutral", "TRSAv1 testi, nötr etiketli yorumlarda nötr tahmin payı"),
        ("trsav1_polar_labelled_pred_neutral", "TRSAv1 pozitif/negatif etiketli yorumlarda nötr tahmin payı"),
        ("trsav1_gold_neutral_found", "bulunan TRSAv1 altın-nötr (/69)"), ("trsav1_gold_polar_pred_neutral_share", "TRSAv1 altın-polar öğede nötr tahmin payı (254 öğe)"),
        ("trsav1_goldset_neutral_recall_w", "TRSAv1 altın küme: ağırlıklı nötr duyarlılığı"), ("trsav1_goldset_neutral_precision_w", "TRSAv1 altın küme: ağırlıklı nötr kesinliği"),
        ("trsav1_goldset_macro_f1_w", "TRSAv1 altın küme: ağırlıklı makro-F1"), ("trsav1_goldset_auc_pneutral", "TRSAv1 altın küme: AUC p(nötr)"))]
    s.block("TRSAv1 üzerinde", "rev_is1.json :: neutral_reference_third_corpus.<derlem>.seed_mean; karşılaştırma: neutral_reference_reverse.on_trsav1",
            ["ölçü"] + [l for _, l in C3] + ["TRSAv1 ile eğitilmiş", "winvoker 100 bin"], rows)
    wref = lambda m, f: {"wv_goldset_neutral_found": ms[m]["neutral_found"], "wv_goldset_false_neutral_on_polar": ms[m]["false_neutral_on_polar"][0], "wv_goldset_neutral_precision_w": ms[m]["neutral"]["precision"],
                         "wv_goldset_neutral_recall_w": ms[m]["neutral"]["recall"], "wv_goldset_macro_f1_w": ms[m]["macro_f1"], "wv_goldset_acc_w": ms[m]["weighted_acc"], "wv_goldset_pred_neutral_share_w": ms[m]["pred_neutral_share_w"]}.get(f)
    rows = [[l] + [T3[k]["seed_mean"][f] for k, _ in C3] + [wref(m, f) for m in ("trsav1_model", "winvoker100k_model")] for f, l in (
        ("wv_goldset_neutral_found", "bulunan altın-nötr (/20)"), ("wv_goldset_false_neutral_on_polar", "polar öğede yanlış nötr (/173)"), ("wv_goldset_neutral_recall_w", "ağırlıklı nötr duyarlılığı"),
        ("wv_goldset_neutral_precision_w", "ağırlıklı nötr kesinliği"), ("wv_goldset_pred_neutral_share_w", "ağırlıklı nötr tahmin payı"), ("wv_goldset_acc_w", "ağırlıklı doğruluk"), ("wv_goldset_macro_f1_w", "ağırlıklı makro-F1"))]
    s.block("winvoker altın kümesinde (193 öğe, 20 altın-nötr)", "rev_is1.json :: neutral_reference_third_corpus.<derlem>.seed_mean; karşılaştırma: neutral_reference_reverse.models_seed_mean",
            ["ölçü"] + [l for _, l in C3] + ["TRSAv1 ile eğitilmiş", "winvoker 100 bin"], rows)
    s.block("Tohum başına sayılar", "rev_is1.json :: neutral_reference_third_corpus.<derlem>.per_seed", ["derlem", "tohum", "TRSAv1 altın-nötr (/69)", "winvoker altın-nötr (/20)", "winvoker polar öğede yanlış nötr (/173)"],
            [[l, r["seed"], r["trsav1_gold_neutral_found"], r["wv_goldset_neutral_found"], r["wv_goldset_false_neutral_on_polar"]] for k, l in C3 for r in T3[k]["per_seed"]])
    tf = T3["threshold_free"]["winvoker_gold"]; MN = dict(C3) | {"trsav1_model": "TRSAv1 ile eğitilmiş", "winvoker100k_model": "winvoker 100 bin"}
    s.block("Eşikten bağımsız karşılaştırma, winvoker altın kümesi", "rev_is1.json :: neutral_reference_third_corpus.threshold_free.winvoker_gold",
            ["model", "AUC p(nötr)", "GA alt", "GA üst", "winvoker 100 bin modeline göre fark", "fark GA alt", "fark GA üst", "en yüksek 20 p(nötr) içinde altın-nötr (s0/s1/s2)"],
            [[MN[m], v[0], *v[1], *( [tf["auc_difference_vs_winvoker100k"][m][0], *tf["auc_difference_vs_winvoker100k"][m][1]] if m in tf["auc_difference_vs_winvoker100k"] else [None, None, None]),
              " / ".join(map(str, tf["top20_by_pneutral_gold_neutral_count"][m]))] for m, v in tf["auc"].items()])
    tg_ = T3["threshold_free"]["TRSAv1_gold"]
    s.block("Eşikten bağımsız ölçü, TRSAv1 altın kümesi (210 öğe, 36 altın-nötr)", "rev_is1.json :: neutral_reference_third_corpus.threshold_free.TRSAv1_gold", ["model", "AUC p(nötr)", "GA alt", "GA üst"], [[MN[m], v[0], *v[1]] for m, v in tg_["auc"].items()])
    s.done()

# 5-6 LLM vs gold
L = N["llm_vs_gold"]
s = Sheet("LLM - hatalı öğeler", "Hatalı bulunan öğelerde Qwen3-8B etiketi altınla mı, özgün etiketle mi uyuşuyor", "Kapsam: A ve R tabakalarındaki değerlendirilebilir öğeler (altın küme). Ağırlıklı = N/n tasarım ağırlığı. Ezin / Savran Kızıltepe etiketleri henüz yok.")
rows = []
for d in DS:
    v = L[d]; w, c, r = v["weighted"], v["ci"], v["raw"]
    rows.append([d, v["n_errors"], r["errors_llm_equals_gold"], r["errors_llm_equals_original"], r["errors_llm_other"], w["on_errors_llm_equals_gold"], ciS(c["on_errors_llm_equals_gold"]), w["on_errors_llm_equals_original"], w["on_errors_llm_other"]])
s.block("Hatalı öğeler", "rev_is1.json :: llm_vs_gold.<veri>.raw, .weighted, .ci", ["veri", "hata n", "LLM = altın", "LLM = özgün", "LLM = üçüncü", "ağırlıklı LLM = altın", "GA", "ağırlıklı LLM = özgün", "ağırlıklı LLM = üçüncü"], rows,
        {"ağırlıklı LLM = altın": PCT, "ağırlıklı LLM = özgün": PCT, "ağırlıklı LLM = üçüncü": PCT})
s.block("Tabaka bazında ham sayılar", "rev_is1.json :: llm_vs_gold.<veri>.by_stratum_raw", ["veri", "tabaka", "hata n", "hatada LLM = altın", "doğru etiket n", "doğru etikette LLM ayrışıyor"],
        [[d, st, v["n_errors"], v["errors_llm_equals_gold"], v["n_correct"], v["correct_llm_disagrees"]] for d in DS for st, v in L[d]["by_stratum_raw"].items()])
s.block("Hata türü bazında", "rev_is1.json :: llm_vs_gold.<veri>.by_error_type", ["veri", "özgün", "altın", "n", "LLM = altın", "LLM = özgün", "LLM = üçüncü", "ağırlıklı LLM = altın"],
        [[d, CLS[x["original"]], CLS[x["gold"]], x["n"], x["llm_equals_gold"], x["llm_equals_original"], x["llm_other"], x["weighted_share_llm_equals_gold"]] for d in DS for x in L[d]["by_error_type"]], {"ağırlıklı LLM = altın": PCT})
s.done()
s = Sheet("LLM - yeniden etiketleme", "Qwen3-8B ile yeniden etiketleme hataları düzeltir miydi", "Değerlendirilebilir öğelerde, tasarım ağırlıklı. Etiket doğruluğu = altın etiketle uyum. Değişim sütunu formüldür.")
s.block("Etiket doğruluğu", "rev_is1.json :: llm_vs_gold.<veri>.weighted, .ci", ["veri", "özgün etiket doğruluğu", "LLM etiket doğruluğu", "değişim", "değişim GA", "LLM ayrışınca özgün etiket yanlış (kesinlik)", "kesinlik GA", "doğru etikette LLM ayrışma payı"],
        [[d, L[d]["weighted"]["accuracy_original_labels"], L[d]["weighted"]["accuracy_llm_labels"], "=?=C{r}-B{r}", ciS(L[d]["ci"]["accuracy_change_llm_minus_original"]), L[d]["weighted"]["flag_precision_label_is_wrong"], ciS(L[d]["ci"]["flag_precision_label_is_wrong"]), L[d]["weighted"]["on_correct_llm_disagrees"]] for d in DS],
        {k: PCT for k in ("özgün etiket doğruluğu", "LLM etiket doğruluğu", "değişim", "LLM ayrışınca özgün etiket yanlış (kesinlik)", "doğru etikette LLM ayrışma payı")})
s.done()

# ---- round 1 tables
s = Sheet("Altın sınıf bazında", "Altın kümede sınıf bazında kesinlik, duyarlılık, F1 ve ağırlıklı doğruluk (ana madde 1)")
rows = []
for d in DS:
    for m_ in ALL:
        for c, v in R[d]["gold_perclass"][m_].items(): rows.append([d, NM[m_], CLS[c], *v, R[d]["gold_acc"][m_], R[d]["gold_f1"][m_]])
s.block("Sınıf bazında", "rev_results.json :: <veri>.gold_perclass, .gold_acc, .gold_f1", ["veri", "model", "sınıf", "kesinlik", "duyarlılık", "F1", "ağırlıklı doğruluk", "makro-F1"], rows)
w = R["winvoker"]
s.block("winvoker: nötr sınıfın etkisi", "rev_results.json :: winvoker.gold_polar_only_f1, .gold_pred_neutral_share_w, .gold_pred_neutral_on_gold_neutral",
        ["model", "yalnız pozitif/negatif makro-F1", "ağırlıklı nötr tahmin payı", "altın-nötrde nötr tahmin (tohum başına)"],
        [[NM[k], w["gold_polar_only_f1"][k], w["gold_pred_neutral_share_w"][k], ", ".join(map(str, w["gold_pred_neutral_on_gold_neutral"][k]))] for k in ALL], {"ağırlıklı nötr tahmin payı": PCT})
s.block("winvoker benchmark testi, yalnız yorum satırları", "rev_results.json :: winvoker.winvoker_dirty_detail", ["model", "benchmark nötr F1 (tüm test)", "yorum satırlarında doğruluk", "yorum satırlarında nötr tahmin payı", "negatif F1", "pozitif F1"],
        [[NM[k], v["dirty_perclass_f1"]["neutral"], v["dirty_reviewonly_acc"], v["dirty_reviewonly_pred_neutral_share"], v["dirty_reviewonly_perclass"]["negative"]["F"], v["dirty_reviewonly_perclass"]["positive"]["F"]] for k, v in w["winvoker_dirty_detail"].items()], {"yorum satırlarında nötr tahmin payı": PCT})
s.done()

s = Sheet("Etiket ve bileşim ayrımı", "Aynı altın öğeler: özgün etiket ve altın etiket (ana madde 2)", "Makro-F1. Bileşim = özgün etiketli altın öğeler − benchmark testi; etiket = altın etiket − özgün etiket (formül).")
s.block("Ayrıştırma", "rev_results.json :: <veri>.dirty_f1, .rateable_origlabel_f1, .gold_f1", ["veri", "model", "benchmark testi", "altın öğeler, özgün etiket", "altın öğeler, altın etiket", "bileşim etkisi", "etiket etkisi"],
        [[d, NM[m_], R[d]["dirty_f1"].get(m_, X[d]["llm"][0] if m_ == "llm" else None), R[d]["rateable_origlabel_f1"][m_], R[d]["gold_f1"][m_], "=?=D{r}-C{r}", "=?=E{r}-D{r}"] for d in DS for m_ in MAIN])
t = X["TMPR_label_effect"]
s.block("TMPR: etiket değişince model başına skor farkı", "rev_extra.json :: TMPR_label_effect.per_model", ["model", "altın − özgün", "GA alt", "GA üst"], [[NM[k], *v] for k, v in t["per_model"].items()])
s.block("TMPR: etiket değişince çift farkındaki değişim", "rev_extra.json :: TMPR_label_effect.pair_diff_change", ["çift", "değişim", "GA alt", "GA üst"], [[pair(k), *v] for k, v in t["pair_diff_change"].items()])
s.done()

s = Sheet("Yapısal temizlik", "Temizlikte çıkarılan pay ve mümkün olan en büyük etki (ana madde 3)")
s.block("Kirli ve temiz test", "rev_results.json :: <veri>.dirty_clean, .max_possible_acc_change, .min_gap_dirty", ["veri", "model", "çıkarılan pay", "kirli makro-F1", "temiz makro-F1", "kirli doğruluk", "temiz doğruluk", "mümkün en büyük doğruluk değişimi", "en küçük model farkı (F1)"],
        [[d, NM[m_], v["removed_share"], v["dirty"], v["clean"], v["dirty_acc"], v["clean_acc"], R[d]["max_possible_acc_change"][m_], R[d]["min_gap_dirty"]] for d in DS for m_, v in R[d]["dirty_clean"].items()], {"çıkarılan pay": PCT})
s.block("Çıkarılan alt gruplarda doğruluk", "rev_results.json :: <veri>.dirty_clean.<model>.acc_*", ["veri", "model", "çıkarılanların tümü", "eğitimde birebir", "yakın kopya", "etiketi çelişen"],
        [[d, NM[m_], v.get("acc_removed_all"), v.get("acc_exact_in_train"), v.get("acc_neardup_in_train"), v.get("acc_label_conflict")] for d in DS for m_, v in R[d]["dirty_clean"].items()])
s.block("Tohum başına ortalama çıkarılan satır", "rev_results.json :: <veri>.removed_counts_seed_mean", ["veri", "eğitimde birebir", "yakın kopya", "etiket çelişkisi", "boş"],
        [[d, *[R[d]["removed_counts_seed_mean"][k] for k in ("n_exact_in_train", "n_neardup_in_train", "n_label_conflict", "n_empty")]] for d in DS]); s.done()

s = Sheet("Altın güç ve hüküm", "Altın kümelerde çift farkları, güç ve tek karar kuralı (ana maddeler 4 ve 5)", "Doğrulandı: altın fark aralığı sıfırı dışlıyor ve yön aynı. Çelişiyor: benchmark farkı altın aralığın dışında. Diğerleri: karar verilemez.")
for key, cap in (("boot_gold", "Altın etiket (ana tablo)"), ("boot_agreed", "Yalnız ilk anlaşılan öğeler"), ("boot_origlabel", "Altın öğeler, özgün etiket")):
    rows = [[d, pair(k), v["bench_diff"], v["gold_diff"], v["ci"][0], v["ci"][1], v["p_boot"], v["mdd80"], v["power_for_bench_diff"], VERDICT[v["verdict"]]] for d in DS if key in R[d] for k, v in R[d][key]["pairs"].items()]
    s.block(cap, f"rev_results.json :: <veri>.{key}.pairs", ["veri", "çift", "benchmark farkı", "altın farkı", "GA alt", "GA üst", "p (bootstrap)", "%80 güçle saptanabilir fark", "benchmark farkı için güç", "hüküm"], rows, {"benchmark farkı için güç": PCT})
s.block("Benchmark sıralamasının yeniden örneklemelerde görülme payı", "rev_results.json :: <veri>.boot_*.share_boot_rank_equals_benchmark", ["veri", "altın etiket", "yalnız anlaşılan", "özgün etiket"],
        [[d, *[R[d].get(k, {}).get("share_boot_rank_equals_benchmark") for k in ("boot_gold", "boot_agreed", "boot_origlabel")]] for d in DS], {k: PCT for k in ("altın etiket", "yalnız anlaşılan", "özgün etiket")})
s.block("Altın makro-F1 güven aralıkları (Tablo 5)", "rev_results.json :: <veri>.gold_f1, .boot_gold.ci", ["veri", "model", "altın makro-F1", "GA alt", "GA üst"], [[d, NM[m_], R[d]["gold_f1"][m_], *R[d]["boot_gold"]["ci"][m_]] for d in DS for m_ in ALL]); s.done()

s = Sheet("Altın alt kümeler", "Altın makro-F1: tüm öğeler, yalnız rastgele tabaka, yalnız ilk anlaşılanlar (ana madde 5 ve küçük madde)")
s.block("Skorlar", "rev_results.json :: <veri>.gold_f1, .gold_f1_R_only, .gold_f1_agreed, .gold_acc*", ["veri", "model", "F1 tümü", "F1 yalnız R", "F1 anlaşılan", "doğruluk tümü", "doğruluk R", "doğruluk anlaşılan"],
        [[d, NM[m_], *[R[d].get(k, {}).get(m_) for k in ("gold_f1", "gold_f1_R_only", "gold_f1_agreed", "gold_acc", "gold_acc_R_only", "gold_acc_agreed")]] for d in DS for m_ in ALL])
s.block("Sıralamalar", "rev_results.json :: <veri>.rank", ["veri", "ölçüm", "sıralama"], [[d, k, " > ".join(NM[a] for a in v)] for d in DS for k, v in R[d]["rank"].items()])
s.block("Altın küme bileşimi", "rev_results.json :: <veri>.gold_n", ["veri", "n", "etkin n (Kish)", "A", "R", "anlaşılan n", "etkin n (anlaşılan)"],
        [[d, v["n"], v["kish_neff"], v["by_stratum"]["A"], v["by_stratum"]["R"], v["n_agreed"], v["kish_neff_agreed"]] for d in DS for v in [R[d]["gold_n"]]], {"etkin n (Kish)": "0.0", "etkin n (anlaşılan)": "0.0"})
s.block("Altın sınıf sayıları ve ağırlıklı pay", "rev_results.json :: <veri>.gold_n.gold_label_by_stratum, .weighted_class_share", ["veri", "sınıf", "A", "R", "ağırlıklı pay"],
        [[d, CLS[c], R[d]["gold_n"]["gold_label_by_stratum"]["A"].get(c, 0), R[d]["gold_n"]["gold_label_by_stratum"]["R"].get(c, 0), sh] for d in DS for c, sh in R[d]["gold_n"]["weighted_class_share"].items()], {"ağırlıklı pay": PCT}); s.done()

s = Sheet("Anotasyon güvenilirliği", "Sınıf ve tabaka bazında kappa, TMPR hataları, uzlaşma (ana madde 5)")
A = R["agreement"]
s.block("Sınıf bazında kappa", "rev_results.json :: agreement.<veri>.per_class_kappa, .kappa5", ["veri", "5 sınıf", "pozitif", "negatif", "nötr", "belirsiz", "konu dışı", "n"],
        [[d, A[d]["kappa5"], *[A[d]["per_class_kappa"][c] for c in ("positive", "negative", "neutral", "ambiguous", "offtopic")], A[d]["n"]] for d in DS])
s.block("Tabaka bazında kappa", "rev_results.json :: agreement.<veri>.per_stratum_kappa", ["veri", "tabaka", "kappa", "n"], [[d, st, v[0], v[1]] for d in DS for st, v in A[d]["per_stratum_kappa"].items()])
e = R["tmpr_errors"]
s.block("TMPR'deki hatalar", "rev_results.json :: tmpr_errors", ["ölçü", "değer"], [["hata sayısı", e["n"]], ["iki anotatör bağımsız olarak pozitif", e["both_independently_positive"]], ["yalnız biri pozitif", e["one_positive"]], ["hiçbiri pozitif değil", e["neither_positive"]]])
dd = ast.literal_eval(e["agreed_items_errors_by_direction"])
s.block("TMPR: ilk anlaşılan öğelerde yön", "rev_results.json :: tmpr_errors.agreed_items_errors_by_direction", ["tabaka", "özgün etiket", "hata", "öğe"], [[k[0], CLS[k[1]], v["sum"], v["count"]] for k, v in dd.items()])
s.block("TRSAv1 nötr tabakası (H, 60 öğe) altın etiketleri", "rev_results.json :: trsav1_H_gold", ["altın etiket", "n"], [[CLS[k], v] for k, v in R["trsav1_H_gold"].items()])
ad = R["adjudication"]
s.block("Üçüncü etiket alan öğeler", "rev_results.json :: adjudication.third_label_by_dataset", ["veri", "üçüncü etiket", "uzlaşmaya giden"], [[d, v["sum"], v["count"]] for d, v in ad["third_label_by_dataset"].items()]); s.done()

s = Sheet("Aynı öğelerde dört model", "Dört model aynı 2.000 test öğesinde (tohum 0) ve altın metin çıkarma sayıları (küçük maddeler)")
s.block("Makro-F1", "rev_extra.json :: <veri>.llm, .tfidf, .berturk, .xlmr (kirli, temiz) ve .<model>_fulltest_s0", ["veri", "model", "n kirli", "n temiz", "kirli", "temiz", "tam test (s0)"],
        [[d, NM[m_], X[d]["n"], X[d]["n_clean"], *X[d][m_], X[d].get(m_ + "_fulltest_s0")] for d in DS for m_ in ALL])
s.block("Altın metinlerin normalize anahtarla çıkarılması", "rev_extra.json :: gold_removal", ["veri", "toplam satır", "benzersiz altın metin", "çıkarılan satır", "ek kopya"],
        [[d, v["rows_total"], v["unique_gold_texts"], v["rows_removed"], v["extra_copies_removed"]] for d, v in X["gold_removal"].items()]); s.done()

e = pd.read_csv(ESIK)
s = Sheet("Eşik incelemesi", "Anlamsal kopya eşiği: 150 çiftin körlenmiş yazar incelemesi (küçük madde)", "Bu sayfa json değil, inceleme sonucu CSV dosyasından sayılır; yüzdeler formüldür.")
rows = []
for bd in sorted(e.band.unique(), key=lambda v: (v.startswith(">"), v)):
    z = e[e.band == bd].Karar.value_counts()
    rows.append([bd, int(z.get("Kopya", 0)), int(z.get("Parafraz", 0)), int(z.get("Farkli", 0)), "=?=SUM(B{r}:D{r})", "=?=B{r}/E{r}", "=?=C{r}/E{r}", "=?=D{r}/E{r}"])
s.block("Bant bazında", "release_data/annotation/threshold_inspection.csv :: band, Karar", ["benzerlik bandı", "Kopya", "Parafraz", "Farklı", "n", "Kopya %", "Parafraz %", "Farklı %"], rows, {k: PCT for k in ("Kopya %", "Parafraz %", "Farklı %")}); s.done()

p = N["refit_reproducibility"]
s = Sheet("Yeniden eğitim uyumu", "TF-IDF yeniden eğitimleri paketteki tahminlerle ne kadar uyuşuyor", "Küçük kümelerde birebir uyum var; büyük eğitimlerde (TRSAv1, winvoker) yok. Aynı makinede yalnız sayı hassasiyetini değiştirmek de benzer büyüklükte ayrışma üretiyor.")
s.block("Küçük kümeler", "rev_is1.json :: refit_reproducibility.small_benchmarks_agreement", ["koşu", "test n", "paket tahminiyle uyum", "yineleme sayısı"],
        [[k, v["n_test"], v["agreement_with_released"], v["n_iter"]] for k, v in p["small_benchmarks_agreement"].items()], {"paket tahminiyle uyum": "0.00%"})
s.block("TRSAv1 tohum 0", "rev_is1.json :: refit_reproducibility.as_released_float32, .float64_tight, .released_macro_f1", ["koşu", "yineleme sayısı", "paket tahminiyle uyum", "makro-F1"],
        [[l, p[k]["n_iter"], p[k]["agreement_with_released"], p[k]["macro_f1"]] for k, l in (("as_released_float32", "paketteki ayarlar (float32)"), ("float64_tight", "float64, sıkı tolerans"))] + [["paket (v1.0.0)", None, 1.0, p["released_macro_f1"]]], {"paket tahminiyle uyum": "0.00%", "makro-F1": "0.0000"})
s.block("TRSAv1 tohum 0: iki hassasiyet arasında", "rev_is1.json :: refit_reproducibility.agreement_float32_vs_float64", ["karşılaştırma", "uyum"], [["float32 ve float64 (aynı makine)", p["agreement_float32_vs_float64"]]], {"uyum": "0.00%"})
w_ = p["winvoker_full_s0"]
s.block("winvoker tam eğitim, tohum 0", "rev_is1.json :: refit_reproducibility.winvoker_full_s0", ["ölçü", "değer"],
        [["yineleme sayısı (sınır 300)", w_["n_iter"]], ["test: paketle uyum", w_["test_agreement_with_released"]], ["test makro-F1, yeniden eğitim", w_["test_macro_f1_refit"]], ["test makro-F1, paket", w_["test_macro_f1_released"]], ["altın küme: paketle uyum", w_["gold_agreement_with_released"]]])
if "trsav1_s0_same_machine_variants" in p:
    vn = {"iteration_cap_100": "yineleme sınırı 100 (yakınsamadan durur)", "single_thread": "tek iş parçacığı", "numpy_avx512_disabled": "numpy AVX-512 yolları kapalı (X86_V4, ICL, SPR)"}
    s.block("TRSAv1 tohum 0: aynı makinede denenen diğer ayarlar", "rev_is1.json :: refit_reproducibility.trsav1_s0_same_machine_variants", ["ayar", "yineleme sayısı", "paket tahminiyle uyum", "makro-F1"],
            [[vn[k], v["n_iter"], v["test_agreement_with_released"], v["test_macro_f1"]] for k, v in p["trsav1_s0_same_machine_variants"].items()], {"paket tahminiyle uyum": "0.00%", "makro-F1": "0.0000"})
if "winvoker_full_float64_tight" in p:
    f6 = p["winvoker_full_float64_tight"]; nc = N["negative_control"]; rl_ = nc["released_full_model"]
    s.block("winvoker tam eğitim: üç ayrı eğitimde bulaşma tahmini (TMRD, nötr tahminler dışlanmış)", "rev_is1.json :: negative_control.released_full_model, .full_model, refit_reproducibility.winvoker_full_float64_tight",
            ["eğitim", "örtüşen", "örtüşmeyen", "fark", "dışlanan nötr (örtüşen)", "dışlanan nötr (örtüşmeyen)"],
            [["ilk gönderim (paket v1.0.0)", rl_["overlap"]["acc_excl_neutral_pred"], rl_["nonoverlap"]["acc_excl_neutral_pred"], "=?=B{r}-C{r}", round(rl_["overlap"]["neutral_pred_share"] * rl_["overlap"]["n"]), round(rl_["nonoverlap"]["neutral_pred_share"] * rl_["nonoverlap"]["n"])],
             ["yeniden eğitim (aynı ayarlar)", nc["full_model"]["overlap"]["acc_excl_neutral"], nc["full_model"]["nonoverlap"]["acc_excl_neutral"], "=?=B{r}-C{r}", nc["full_model"]["overlap"]["neutral_excluded"], nc["full_model"]["nonoverlap"]["neutral_excluded"]],
             [f"çift duyarlık, sıkı tolerans ({f6['n_iter']} yineleme)", f6["tmrd_overlap"]["acc_excl_neutral"], f6["tmrd_nonoverlap"]["acc_excl_neutral"], "=?=B{r}-C{r}", f6["tmrd_overlap"]["neutral_excluded"], f6["tmrd_nonoverlap"]["neutral_excluded"]]])
q_ = N["neutral_reference_reverse"]["refit_agreement"]
s.block("Diğer yeniden eğitimler", "rev_is1.json :: neutral_reference_reverse.refit_agreement", ["karşılaştırma", "s0", "s1", "s2"], [[k, *v] for k, v in q_.items()], {k: "0.00%" for k in ("s0", "s1", "s2")}); s.done()

first = wb["Sheet"]; first.title = "İçindekiler"
first["A1"] = "Revizyon tabloları (R1)"; first["A1"].font = Font(name=F, bold=True, size=14)
first["A2"] = "Sayılar json dosyalarından betikle yazılmıştır (rev_tables.py); elle sayı girilmemiştir."; first["A2"].font = Font(name=F, italic=True, size=9)
for j, h in enumerate(["sayfa", "içerik", "kaynak"], 1):
    c = first.cell(4, j, h); c.font = Font(name=F, bold=True); c.fill = HFILL
r = 5
for name, title, src in index:
    files = sorted({s_.split(" :: ")[0] for s_ in src})
    for j, v in enumerate([name, title, ", ".join(files)], 1):
        c = first.cell(r, j, v); c.font = Font(name=F, size=10); c.alignment = Alignment(wrap_text=True, vertical="top")
    first.cell(r, 1).hyperlink = f"#'{name}'!A1"; r += 1
r += 1
first.column_dimensions["A"].width = 28; first.column_dimensions["B"].width = 80; first.column_dimensions["C"].width = 42
wb.save(OUT); print("ok", len(index), "sheets")
