"""Tables for the GPU-run analyses. Usage (repo root): python3 scripts/revision/rev_is2_tables.py <rev_is2.json> <rev_results.json> <rev_is1.json> <out.xlsx>"""
import json, sys
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
J = json.load(open(sys.argv[1])); R1 = json.load(open(sys.argv[2])); I1 = json.load(open(sys.argv[3]))
wb = Workbook(); idx = wb.active; idx.title = "İçindekiler"
B = Font(name="Arial", bold=True); N = Font(name="Arial"); H = PatternFill("solid", fgColor="D9E1F2")
MN = {"tfidf": "TF-IDF+LR", "berturk": "BERTurk", "xlmr": "XLM-R"}
VD = {"confirmed": "doğrulandı", "contradicted": "çelişiyor", "inconclusive": "karar verilemez"}
CONF = {"paper": "Makaledeki (1 epoch)", "retrain_1ep": "Yeniden eğitim (1 epoch)", "e3_epoch1": "3 epoch koşusu, 1. epoch", "e3_epoch2": "3 epoch koşusu, 2. epoch", "e3_epoch3": "3 epoch (raporlanan)"}
sheets = []
def sheet(name, title, note):
    ws = wb.create_sheet(name); ws.append([title]); ws["A1"].font = Font(name="Arial", bold=True, size=13); ws.append([note]); ws["A2"].font = N; sheets.append((name, title)); return ws
def table(ws, source, head, rows):
    ws.append([]); ws.append([f"Kaynak: rev_is2.json :: {source}"]); ws.cell(ws.max_row, 1).font = Font(name="Arial", italic=True, size=9)
    ws.append(head)
    for c in ws[ws.max_row]: c.font = B; c.fill = H; c.alignment = Alignment(wrap_text=True, vertical="top")
    for r in rows:
        ws.append(r)
        for c in ws[ws.max_row]:
            c.font = N
            if isinstance(c.value, float): c.number_format = "0.000" if abs(c.value) >= 0.001 or c.value == 0 else "0.0E+00"
ci = lambda a: f"[{a[0]:.3f}; {a[1]:.3f}]"
E = J["more_epochs"]
ws = sheet("Yeniden eğitim", "Yeniden eğitilen 1 epoch modeller ile makaledeki modeller", "Ağırlık kaydedilmediği için modeller yeniden eğitildi. Altın küme ağırlıkları N/n.")
rows = []
for k, v in J["replica_vs_paper"].items():
    m, d = k.split("_", 1)
    for z in v["per_seed"]: rows.append([d, MN[m], z["seed"], z["test_agreement"], z["f1_paper"], z["f1_retrain"], z["gold_agreement"], z["gold_f1_paper"], z["gold_f1_retrain"]])
table(ws, "replica_vs_paper", ["veri seti", "model", "tohum", "testte tahmin uyumu", "makro-F1 makale", "makro-F1 yeniden", "altında uyum", "altın F1 makale", "altın F1 yeniden"], rows)
ws = sheet("Tablo 5 - epoch", "Tablo 5: 1 epoch ve 3 epoch (TRSAv1, winvoker)", "3 epoch: TRSAv1 eğitim bölümünün %95'i (kalan %5 doğrulama); winvoker aynı 100 bin örneklem. TF-IDF paketteki modeldir. TMRD ve TMPR zaten 3 epoch ile eğitilmişti.")
rows = []
for d in ("TRSAv1", "winvoker"):
    for conf in ("paper", "retrain_1ep", "e3_epoch3"):
        c = E[d][conf]
        for m in ("berturk", "xlmr", "tfidf"):
            z = c["models"][m]; rows.append([d, CONF[conf], MN[m], z["dirty"], z["dirty_sd"], z["clean"], z["gold"], ci(c["gold_f1_ci"][m]), z["acc"], z["gold_acc"], z["orig_on_gold_items"]])
table(ws, "more_epochs.<veri>.<yapılandırma>.models", ["veri seti", "yapılandırma", "model", "benchmark makro-F1", "tohum SS", "temiz makro-F1", "altın makro-F1", "altın %95 aralık", "benchmark doğruluk", "altın ağırlıklı doğruluk", "aynı öğeler, özgün etiket F1"], rows)
ws = sheet("Altın hükümler", "Altın küme çift karşılaştırmaları (karar 5 kuralı)", "Fark = ilk model − ikinci model. 'Rastgele tabakada ayrışma' = iki modelin R tabakasında farklı tahmin verdiği öğe sayısı (tohum 0/1/2). Sıfırsa bootstrap aralığı güvenilir değildir.")
rows = []
for d in ("TRSAv1", "winvoker"):
    for conf in CONF:
        for k, z in E[d][conf]["gold_pairs"].items():
            a, b = k.split("-"); key = "e3" if conf == "e3_epoch3" else "paper" if conf == "paper" else None
            dis = "/".join(map(str, J["verdict_checks"]["random_stratum_disagreements_per_seed"][key][d][k])) if key else ""
            rows.append([d, CONF[conf], f"{MN[a]} − {MN[b]}", z["bench_diff"], z["gold_diff"], ci(z["ci"]), VD[z["verdict"]], z["mcnemar_seed0"]["benchmark_p"], z["mcnemar_seed0"]["gold_p"], dis])
table(ws, "more_epochs.<veri>.<yapılandırma>.gold_pairs; verdict_checks", ["veri seti", "yapılandırma", "çift", "benchmark farkı", "altın farkı", "altın %95 aralık", "hüküm", "McNemar p (benchmark, tohum 0)", "McNemar p (altın, tohum 0)", "rastgele tabakada ayrışma"], rows)
vc = J["verdict_checks"]["verdict_counts_all_four_benchmarks"]
table(ws, "verdict_checks.verdict_counts_all_four_benchmarks (dört veri seti, 12 karşılaştırma)", ["yapılandırma", "doğrulandı", "çelişiyor", "karar verilemez"], [["Makaledeki", *[vc["paper"][k] for k in VD]], ["TRSAv1 ve winvoker 3 epoch", *[vc["e3"][k] for k in VD]]])
ws = sheet("Benchmark farkları - epoch", "Benchmark testinde tohum ortalamalı model farkları", "2.000 Poisson bootstrap.")
table(ws, "more_epochs.<veri>.<yapılandırma>.benchmark_pairs", ["veri seti", "yapılandırma", "çift", "makro-F1 farkı", "%95 aralık"], [[d, CONF[c], " − ".join(MN[x] for x in k.split("-")), z["diff"], ci(z["ci"])] for d in ("TRSAv1", "winvoker") for c in CONF for k, z in E[d][c]["benchmark_pairs"].items()])
ws = sheet("Doğrulama kaybı", "Epoch başına doğrulama kaybı ve doğruluğu (3 tohum ortalaması)", "Doğrulama kümesi eğitimden ayrıldı; epoch seçimi yapılmadı.")
table(ws, "more_epochs.<veri>.val_loss_acc_seed_mean, .models.<m>.dirty", ["veri seti", "model", "epoch", "doğrulama kaybı", "doğrulama doğruluğu", "benchmark makro-F1", "altın makro-F1"],
      [[d, MN[m], e, *E[d]["val_loss_acc_seed_mean"][m][f"epoch{e}"], E[d][f"e3_epoch{e}"]["models"][m]["dirty"], E[d][f"e3_epoch{e}"]["models"][m]["gold"]] for d in ("TRSAv1", "winvoker") for m in ("berturk", "xlmr") for e in (1, 2, 3)])
ws = sheet("Epoch - diğer bulgular", "Diğer bulgular 3 epoch ile değişiyor mu?", "TRSAv1: çıkarılan alt gruplarda doğruluk. winvoker: nötr sınıf.")
table(ws, "more_epochs.TRSAv1.<y>.models", ["yapılandırma", "model", "eğitimde birebir geçen", "yakın kopya", "çelişen etiket", "çıkarılanların tümü", "benchmark doğruluk", "temiz doğruluk"],
      [[CONF[c], MN[m], *[E["TRSAv1"][c]["models"][m][k] for k in ("acc_exact_in_train", "acc_neardup_in_train", "acc_label_conflict", "acc_removed_all", "acc", "clean_acc")]] for c in ("paper", "e3_epoch3") for m in ("tfidf", "berturk", "xlmr")])
table(ws, "more_epochs.winvoker.<y>.models", ["yapılandırma", "model", "altın-nötr bulunan (20'de, ortalama)", "yorum satırlarında doğruluk", "yorum satırlarında nötr tahmin payı", "altın yalnız pozitif/negatif F1"],
      [[CONF[c], MN[m], *[E["winvoker"][c]["models"][m][k] for k in ("gold_neutral_found", "reviewonly_acc", "reviewonly_pred_neutral_share", "gold_polar_only_f1")]] for c in ("paper", "e3_epoch3") for m in ("tfidf", "berturk", "xlmr")])
C = J["contamination"]
ws = sheet("Bulaşma özet", "winvoker → TMRD (tohum 0 testi): örtüşmenin etkisi", f"Test {C['n_test']} metin; winvoker eğitiminde de geçen {C['n_overlap']}, geçmeyen {C['n_nonoverlap']}. Nötr tahmin hata sayılır. Değerler 3 tohum ortalaması; aralıklar metin düzeyinde bootstrap. TF-IDF bu ortamda yeniden eğitilen modeldir.")
LAB = {"full_acc_overlap": "tam model: örtüşen doğruluk", "full_acc_nonoverlap": "tam model: örtüşmeyen doğruluk", "full_acc_mixed": "tam model: tüm test doğruluk", "full_overlap_minus_nonoverlap": "tam model: örtüşen − örtüşmeyen",
       "full_mixed_minus_nonoverlap": "tam model: tüm test − örtüşmeyen", "sub_insub_minus_nonoverlap": "100 bin modeli: örneklemde olan örtüşen − örtüşmeyen", "sub_absent_minus_nonoverlap": "100 bin modeli: örneklemde olmayan örtüşen − örtüşmeyen (negatif kontrol)",
       "gain_full_minus_sub_absent": "tam − 100 bin kazancı: örneklemde olmayan örtüşen", "gain_full_minus_sub_nonoverlap": "tam − 100 bin kazancı: örtüşmeyen", "did_gain_absent_minus_gain_nonoverlap": "kazanç farkı (maruz kalmaya bağlı kısım)"}
table(ws, "contamination.models.<m>.seed_mean_neutral_as_error", ["ölçü", *[f"{MN[m]} {x}" for m in ("tfidf", "berturk", "xlmr") for x in ("değer", "%95 aralık")]],
      [[LAB[k], *[v for m in ("tfidf", "berturk", "xlmr") for v in (C["models"][m]["seed_mean_neutral_as_error"][k][0], ci(C["models"][m]["seed_mean_neutral_as_error"][k][1]))]] for k in LAB])
S = C["subsample_seed_means_neutral_as_error"]
table(ws, "contamination.subsample_seed_means_neutral_as_error", ["model", "100 bin eğitimi", "örneklemde olan − örtüşmeyen", "örneklemde olmayan − örtüşmeyen"], [[MN[m], "1 epoch" if nm == "sub100k" else "3 epoch", v["insub_vs_nonoverlap"], v["absent_vs_nonoverlap"]] for m in S for nm, v in S[m].items()])
ws = sheet("Bulaşma tohum bazında", "Bulaşma: tohum bazında ayrıntı", "OR: log uzunluk kontrollü lojistik regresyon.")
rows = []
for m, r in C["models"].items():
    for nm, lab in (("full", "tam eğitim"), ("sub100k", "100 bin, 1 epoch"), ("sub100k_e3", "100 bin, 3 epoch")):
        for s, z in r.get(nm, {}).items():
            for k, kl in (("overlap_vs_nonoverlap", "örtüşen"), ("overlap_all_vs_nonoverlap", "örtüşen (tümü)"), ("insub_vs_nonoverlap", "örneklemde olan"), ("absent_vs_nonoverlap", "örneklemde olmayan")):
                if k not in z: continue
                for mode, ml in (("excl_neutral", "nötr dışlanmış"), ("neutral_as_error", "nötr = hata")):
                    c = z[k][mode]; rows.append([MN[m], lab, s, kl, ml, c["n_a"], c["n_b"], c["acc_a"], c["acc_b"], c["diff"], ci(c["ci"]), c["p_fisher"], c["odds_ratio_length_controlled"], ci(c["or_ci"]), c["p_length_controlled"]])
table(ws, "contamination.models.<m>.full / sub100k / sub100k_e3", ["model", "eğitim", "tohum", "grup (örtüşmeyene karşı)", "nötr tahmin", "n grup", "n örtüşmeyen", "doğruluk grup", "doğruluk örtüşmeyen", "fark", "%95 aralık", "Fisher p", "OR", "OR %95 aralık", "OR p"], rows)
table(ws, "contamination.models.<m>.full.s*", ["model", "tohum", "dışlanan nötr: örtüşen", "dışlanan nötr: örtüşmeyen", "uzunluk çeyreklerinde fark (1..4)"], [[MN[m], s, z["overlap"]["neutral_excluded"], z["nonoverlap"]["neutral_excluded"], " / ".join(f"{v:+.3f}" for v in z["gap_by_length_quartile"])] for m, r in C["models"].items() for s, z in r["full"].items()])
NR = J["neutral_reference_gpu"]; M = NR["models"]
NAME = {"berturk_trsav1_1ep": "BERTurk, TRSAv1 ile (1 epoch)", "xlmr_trsav1_1ep": "XLM-R, TRSAv1 ile (1 epoch)", "berturk_trsav1_3ep": "BERTurk, TRSAv1 ile (3 epoch)", "xlmr_trsav1_3ep": "XLM-R, TRSAv1 ile (3 epoch)",
        "berturk_third_vitamin": "BERTurk, Vitamins-Supplements ile", "berturk_third_musteri": "BERTurk, MüşteriYorumları ile",
        "berturk_winvoker100k_1ep": "BERTurk, winvoker 100 bin (1 epoch)", "xlmr_winvoker100k_1ep": "XLM-R, winvoker 100 bin (1 epoch)", "berturk_winvoker100k_3ep": "BERTurk, winvoker 100 bin (3 epoch)", "xlmr_winvoker100k_3ep": "XLM-R, winvoker 100 bin (3 epoch)",
        "berturk_winvokerfull_1ep": "BERTurk, winvoker tam (1 epoch)", "xlmr_winvokerfull_1ep": "XLM-R, winvoker tam (1 epoch)"}
T3 = J["neutral_reference_third_corpus"]; IR = I1["neutral_reference_reverse"]
ws = sheet("Nötr - winvoker altın", "Nötr referans: winvoker altın kümesi (193 öğe, 20 altın-nötr)", "Üç tohum ortalaması. Yanlış nötr: 173 pozitif/negatif öğede nötr tahmini. AUC: p(nötr), eşikten bağımsız.")
rows = []
for k, n in NAME.items():
    r = M[k]; w = r["winvoker_gold"]; a = NR["auc_winvoker_gold"][k]
    rows.append([n, "/".join(map(str, r["winvoker_gold_neutral_found_per_seed"])), w["neutral_found"], w["false_neutral_on_polar"], w["neutral_precision_unweighted"], w["neutral"]["f1"], w["macro_f1"], w["weighted_acc"], a[0], ci(a[1])])
for k, n in (("vitamin", "TF-IDF, Vitamins-Supplements ile"), ("musteri", "TF-IDF, MüşteriYorumları ile")):
    t = T3[k]; rows.append([n, "/".join(str(p["wv_gold_neutral_found"]) for p in t["per_seed"]), t["seed_mean"]["wv_gold_neutral_found"], t["seed_mean"]["wv_gold_false_neutral_on_polar"], None, None, None, None, None, ""])
w = IR["models_seed_mean"]["trsav1_model"]; rows.append(["TF-IDF, TRSAv1 ile", "/".join(map(str, IR["per_seed_neutral_found"]["trsav1_model"])), w["neutral_found"], w["false_neutral_on_polar"][0], None, w["neutral"]["f1"], w["macro_f1"], w["weighted_acc"], w["auc_pneutral_goldneutral_vs_rest"], ""])
rows.append(["Qwen3-8B, sıfır-atış", str(IR["llm_neutral_found"][0]), IR["llm_neutral_found"][0], None, None, None, None, None, None, ""])
table(ws, "neutral_reference_gpu.models.<m>.winvoker_gold, .auc_winvoker_gold; neutral_reference_third_corpus; rev_is1.json :: neutral_reference_reverse", ["model", "bulunan altın-nötr (tohum 0/1/2)", "ortalama (20'de)", "yanlış nötr (173'te)", "nötr kesinliği", "nötr F1 (ağırlıklı)", "makro-F1 (ağırlıklı)", "ağırlıklı doğruluk", "AUC", "AUC %95 aralık"], rows)
table(ws, "neutral_reference_gpu.auc_differences", ["AUC farkı", "değer", "%95 aralık"], [[" − ".join(NAME[x] for x in k.split("__minus__")), v[0], ci(v[1])] for k, v in NR["auc_differences"].items()])
table(ws, "neutral_reference_gpu.paired_on_winvoker_gold_neutral (kesin eşleştirilmiş test)", ["karşılaştırma", "tohum", "yalnız ilk model buldu", "yalnız ikinci buldu", "p"], [[" / ".join(NAME[x] for x in k.split("__vs__")), s, z["a_only"], z["b_only"], z["p_exact"]] for k, v in NR["paired_on_winvoker_gold_neutral"].items() for s, z in enumerate(v)])
ws = sheet("Nötr - TRSAv1 öğeleri", "Nötr referans: denetlenen TRSAv1 öğeleri (69 altın-nötr, 254 pozitif/negatif)", "TRSAv1 ile eğitilen modellerde bu öğelerin hiçbiri eğitimde değil. A/R/H/E: örnekleme tabakaları.")
rows = []
for k, n in NAME.items():
    t = M[k]["trsav1_items"]
    rows.append([n, "/".join(map(str, M[k]["trsav1_neutral_found_per_seed"])), t["neutral_found"], t["neutral_recall"], t["polar_pred_neutral_share"], t["auc_pneutral"], *[f"{t['neutral_found_by_stratum'][s]:.1f} / {int(t['neutral_total_by_stratum'][s])}" for s in "ARHE"]])
for k, n in (("vitamin", "TF-IDF, Vitamins-Supplements ile"), ("musteri", "TF-IDF, MüşteriYorumları ile")):
    t = T3[k]["seed_mean"]; rows.append([n, "/".join(str(p["trsav1_gold_neutral_found"]) for p in T3[k]["per_seed"]), t["trsav1_gold_neutral_found"], t["trsav1_gold_neutral_found"] / 69, t["trsav1_gold_polar_pred_neutral_share"], None])
table(ws, "neutral_reference_gpu.models.<m>.trsav1_items; neutral_reference_third_corpus", ["model", "bulunan (tohum 0/1/2)", "ortalama (69'da)", "duyarlılık", "pozitif/negatifte nötr tahmin payı", "AUC", "A", "R", "H", "E"], rows)
ws = sheet("Üçüncü derlemler", "Üçüncü derlemler: temizlik ve kendi testinde başarım", "Eşleme: 1–2 yıldız negatif, 3 nötr, 4–5 pozitif (sonuçlar görülmeden sabitlendi).")
keys = list(NR["third_corpus"]["vitamin"]["cleaning"].keys())
table(ws, "neutral_reference_gpu.third_corpus.<d>.cleaning", ["adım", "Vitamins-Supplements", "MüşteriYorumları"], [[k, str(NR["third_corpus"]["vitamin"]["cleaning"][k]), str(NR["third_corpus"]["musteri"]["cleaning"][k])] for k in keys])
table(ws, "neutral_reference_gpu.third_corpus; neutral_reference_third_corpus", ["derlem", "model", "kendi testi makro-F1", "kendi testi nötr duyarlılığı", "TRSAv1 nötr etiketli satırlarda nötr tahmin"],
      [["Vitamins-Supplements", "BERTurk", NR["third_corpus"]["vitamin"]["own_test_macro_f1"], NR["third_corpus"]["vitamin"]["own_test_neutral_recall"], M["berturk_third_vitamin"]["trsav1_items"]["trsav1_all_neutral_labelled_pred_neutral"]],
       ["Vitamins-Supplements", "TF-IDF+LR", T3["vitamin"]["seed_mean"]["own_test_macro_f1"], T3["vitamin"]["seed_mean"]["own_test_neutral_recall"], T3["vitamin"]["seed_mean"]["trsav1_neutral_labelled_pred_neutral"]],
       ["MüşteriYorumları", "BERTurk", NR["third_corpus"]["musteri"]["own_test_macro_f1"], NR["third_corpus"]["musteri"]["own_test_neutral_recall"], M["berturk_third_musteri"]["trsav1_items"]["trsav1_all_neutral_labelled_pred_neutral"]],
       ["MüşteriYorumları", "TF-IDF+LR", T3["musteri"]["seed_mean"]["own_test_macro_f1"], T3["musteri"]["seed_mean"]["own_test_neutral_recall"], T3["musteri"]["seed_mean"]["trsav1_neutral_labelled_pred_neutral"]]])
for ws in wb.worksheets[1:]:
    ws.column_dimensions["A"].width = 44
    for i in range(2, ws.max_column + 1): ws.column_dimensions[get_column_letter(i)].width = 28 if i == 2 else 20
    ws.page_setup.orientation = "landscape"; ws.sheet_properties.pageSetUpPr.fitToPage = True; ws.page_setup.fitToHeight = 0
idx.append(["GPU koşularının analiz tabloları"]); idx["A1"].font = Font(name="Arial", bold=True, size=13)
for n, t in sheets: idx.append([n, t]); idx.cell(idx.max_row, 1).font = B; idx.cell(idx.max_row, 2).font = N
idx.column_dimensions["A"].width = 30; idx.column_dimensions["B"].width = 90
wb.save(sys.argv[4]); print("ok", len(sheets))
