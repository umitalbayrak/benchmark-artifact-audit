#!/usr/bin/env bash
# Recompute the analyses added in the revision (release v1.1.0). Run from the repository root,
# after `bash tools/reproduce_tables.sh`.
#
#   bash tools/reproduce_revision.sh                     # from the shipped predictions, no retraining (about 15 min on a 2-core CPU)
#   bash tools/reproduce_revision.sh --refit             # also retrain every TF-IDF + LR model (2-core CPU: hours; >= 7 GB RAM)
#   bash tools/reproduce_revision.sh [--refit] --third faz4_r1_derlemler.zip
#                                                        # raw third-party corpora (not distributed); see tools/fetch_third_corpora.py
#
# GPU results (BERTurk, XLM-R) are always read from release_data/predictions/faz4_r1/.
set -euo pipefail
export PYTHONPATH=.
REFIT=0; THIRD=""
while [ $# -gt 0 ]; do
  case "$1" in
    --refit) REFIT=1 ;;
    --third) THIRD="$2"; shift ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done
if [ "$REFIT" = 1 ] && [ -z "$THIRD" ]; then echo "--refit needs --third <faz4_r1_derlemler.zip>" >&2; exit 2; fi
[ -f out/annotation_final.csv ] || { echo "run 'bash tools/reproduce_tables.sh' first" >&2; exit 2; }
if [ -n "$(ls -A out/r1pred 2>/dev/null)" ] || [ -e out/rev_is1.json ]; then
  echo "out/ already holds revision outputs; move out/r1pred and out/rev_* away and rerun" >&2; exit 2; fi
mkdir -p out/r1pred out/json out/revision_logs
S=scripts/revision; SHIPPED=release_data/results/revision
run() { local name="$1"; shift; local t0=$SECONDS; echo ">> $name"
  "$@" > "out/revision_logs/$name.log" 2>&1 || { echo "FAILED: $name (see out/revision_logs/$name.log)"; tail -20 "out/revision_logs/$name.log"; exit 1; }
  echo "   done in $((SECONDS - t0)) s"; }

if [ "$REFIT" = 0 ]; then
  cp release_data/predictions/tfidf_refit/*.parquet out/r1pred/
  # results that exist only through retraining are taken from the shipped files and reported as such by the verifier
  python - <<'PY'
import json
J = json.load(open("release_data/results/revision/rev_is1.json")); G = json.load(open("release_data/results/revision/rev_is2.json"))
json.dump({"refit_reproducibility": J["refit_reproducibility"]}, open("out/rev_is1_repro.json", "w"))
json.dump({"neutral_reference_third_corpus": G["neutral_reference_third_corpus"]}, open("out/rev_is1_third.json", "w"))
PY
fi

run gold_set_analyses      python $S/rev_analysis.py faz4_llm out/rev_results.json
run same_items             python $S/rev_extra.py
run contamination_neutral  python $S/rev_is1.py faz4_llm out/rev_is1.json
run imdb_leakage           python $S/rev_imdb_leak.py out/rev_is1_imdb.json
run neutral_auc            python $S/rev_neutral_auc.py out/rev_is1.json
if [ "$REFIT" = 1 ]; then
  run refit_check_trsav1    python $S/rev_repro_check.py out/rev_is1_repro.json
  run refit_check_others    python $S/rev_repro_check2.py out/rev_is1_repro.json
  run third_corpus_tfidf    python $S/rev_third_corpus.py "$THIRD" out/rev_is1_third.json
  run refit_cap100          python $S/rev_repro_check3.py TRSAv1 out/rev_is1_repro3.json 100
  run refit_one_thread      env OMP_NUM_THREADS=1 python $S/rev_repro_check3.py TRSAv1 out/rev_is1_repro3_1thread.json 300
  run refit_no_avx512       env "NPY_DISABLE_CPU_FEATURES=X86_V4 AVX512_ICL AVX512_SPR" python $S/rev_repro_check3.py TRSAv1 out/rev_is1_repro3_noavx512.json 300
  run refit_winvoker_float64 python $S/rev_repro_check4.py out/rev_is1_repro4.json
fi
run merge                  python $S/rev_merge.py out/json/rev_is1.json
run merge_addons           python $S/rev_is1_extra.py out/json/rev_is1.json
cp out/rev_results.json out/rev_extra.json out/json/
run annotation_items       python $S/make_faz4_r1_extra.py out          # contains benchmark texts: stays in out/
THIRDZIP="${THIRD:-out/no_third_corpora.zip}"
run gpu_runs               python $S/rev_is2.py release_data/predictions/faz4_r1 "$THIRDZIP" out/annotation_items.parquet faz4_llm out/rev_results.json out/rev_is2_sections.json
if [ -z "$THIRD" ]; then   # BERTurk check on the two review corpora needs their raw texts: take the shipped result (reported by the verifier)
  python - <<'PY'
import json
G = json.load(open("release_data/results/revision/rev_is2.json")); S = json.load(open("out/rev_is2_sections.json"))
S["neutral_reference_gpu"]["third_corpus"] = G["neutral_reference_gpu"]["third_corpus"]
json.dump(S, open("out/rev_is2_sections.json", "w"))
PY
fi
run gpu_runs_merge         python $S/rev_is2_merge.py out/rev_is2.json out/rev_is2_sections.json out/rev_is1_third.json
run epochs3_subsets        python $S/rev_is4.py faz4_llm out/rev_results.json out/rev_is2.json out/rev_is4.json
mkdir -p out/supp_json; cp out/rev_results.json out/rev_extra.json out/rev_is2.json out/rev_is4.json out/json/rev_is1.json out/supp_json/
cp release_data/results/revision/rev_is7c.json out/supp_json/   # external LLM relabels: derived counts only (the labels are not distributed; see scripts/revision/rev_extlabels.py)
run tables_cpu             python $S/rev_tables.py out/json release_data/annotation/threshold_inspection.csv out/revision_tables_cpu.xlsx
run tables_gpu             python $S/rev_is2_tables.py out/rev_is2.json out/rev_results.json out/json/rev_is1.json out/revision_tables_gpu.xlsx
run supplement_tables      python $S/make_supplement_tables.py out/supplement out/supp_json
run figures                python $S/make_figures.py out/figures out/supp_json
MODE=predictions; [ "$REFIT" = 1 ] && MODE=refit
python tools/verify_revision.py --mode "$MODE" ${THIRD:+--third}
