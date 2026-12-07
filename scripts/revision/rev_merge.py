"""Merge the partial İş-1 outputs into one rev_is1.json and attach the released (v1.0.0) full-model contamination values.
Usage: python3 scripts/revision/rev_merge.py <out_json>"""
import json, sys
N = json.load(open("out/rev_is1.json"))
import os
for f in ("out/rev_is1_imdb.json", "out/rev_is1_repro.json", "out/rev_is1_third.json"):
    if os.path.exists(f): N.update(json.load(open(f)))
R = N["refit_reproducibility"]
for f, key in (("out/rev_is1_repro3.json", "iteration_cap_100"), ("out/rev_is1_repro3_1thread.json", "single_thread"), ("out/rev_is1_repro3_noavx512.json", "numpy_avx512_disabled")):
    if os.path.exists(f): R.setdefault("trsav1_s0_same_machine_variants", {})[key] = list(json.load(open(f))["iteration_cap_TRSAv1_s0"].values())[0]
if os.path.exists("out/rev_is1_repro4.json"): R.update(json.load(open("out/rev_is1_repro4.json")))
t = json.load(open("release_data/results/tfidf_results.json"))["winvoker_on_TMRD"]; c = json.load(open("release_data/results/cross_len.json"))
N["negative_control"]["released_full_model"] = {"source": "v1.0.0 release_data/results/tfidf_results.json (winvoker_on_TMRD), cross_len.json",
    "overlap": t["true"], "nonoverlap": t["false"], "length_controlled_odds_ratio": c["odds_ratio"], "length_controlled_p": c["logit_p_in_wv"]}
json.dump(N, open(sys.argv[1], "w"), indent=1, ensure_ascii=False); print(list(N))
