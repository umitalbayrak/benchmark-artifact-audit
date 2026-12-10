# Reproducing the analysis from raw data

Run every command from the repository root with `PYTHONPATH=.`. Outputs go to `out/` (and `share/` for files that are uploaded to Colab). Times are for a 4-core CPU with 7 GB RAM unless noted. Phases 2-5 are those of the first release (v1.0.0); the analyses added in the revision follow them.

## Phase 2: structural audit

| Step | Command | Output | Notes |
| --- | --- | --- | --- |
| Inventory, duplicates, leakage, cross-dataset overlap | `python scripts/run_inventory.py` | `out/inventory.csv`, `out/audit_prelim.csv`, `out/cross_overlap.csv` | minutes |
| MinHash near duplicates | `python scripts/run_neardup.py` | `out/neardup_*.json` | ~30 min (winvoker) |
| Source artifacts (H3) | `python scripts/run_artifact.py` | `out/artifact_h3.json` | |
| cleanlab label-issue candidates | `python scripts/run_cleanlab.py` | `out/cleanlab_*.json`, `out/cleanlab_candidates_*.csv` | ~1 h (winvoker) |
| Embedding near duplicates (GPU) | `python scripts/build_embed_bundle.py` → `python scripts/make_notebook.py` → run `notebooks/Faz2_2_Embedding_NearDup.ipynb` on Colab → put `embed_pairs.csv.gz` into `out/` → `python scripts/run_embed_neardup.py` | `out/embed_pairs.csv.gz`, `out/embed_neardup.json` | Shortcut: `tools/prepare_from_release.py` restores the shared pairs |

## Phase 3: human validation

`scripts/build_annotation.py` draws the stratified sample (seed 20261007) and `scripts/make_annotation_xlsx.py` writes the blind annotation sheets. `run_agreement.py`, `run_final_gold.py`, `run_h3_gold.py` and `run_h3_gold_final.py` compute agreement (Cohen's κ), adjudicated gold labels and weighted error prevalence. The filled spreadsheets are not distributed (they contain raw texts). Use `tools/prepare_from_release.py`, which rebuilds `out/annotation_final.csv` from `release_data/annotation/annotations.csv` and your raw data, then run `run_h3_gold_final.py` and the later phases.

## Phase 4: models and statistics

| Step | Command | Output |
| --- | --- | --- |
| Dirty / clean / gold test definitions | `python scripts/build_splits.py` | `out/splits/<d>_s<seed>.parquet`, `out/splits/gold_<d>.parquet` (~40 min) |
| TF-IDF + LR | `python scripts/run_tfidf.py`, `python scripts/run_tfidf_wv100k.py` | `out/splits/pred*_tfidf*`, `out/tfidf_results.json` |
| BERTurk, XLM-R (GPU) | `python scripts/make_faz4_notebook.py`, zip `out/splits/*.parquet` and run `notebooks/Faz4_Transformers.ipynb` on a Colab T4 (~3 h); unzip results into `faz4_in/` | `faz4_in/pred*_{berturk,xlmr}_*.parquet` |
| Qwen3-8B zero-shot (GPU) | `notebooks/Faz4_LLM.ipynb` (reads the same Drive folder; ~1 h); unzip into `faz4_llm/` | `faz4_llm/*.parquet` |
| Evaluation | `python scripts/run_eval_models.py` | `out/model_results.csv`, `out/model_rankings.json` |
| Statistics | `python scripts/run_stats.py`, `python scripts/run_cross_len.py` | `out/stats_4_5.json`, `out/cross_len.json` |

## Phase 5: IMDB English comparison

| Step | Command | Output |
| --- | --- | --- |
| Audit + classical models + Northcutt-corrected test | `python scripts/run_imdb.py` | `out/imdb_results.json`, `out/imdb_preds.parquet`, `share/imdb_colab_keys.parquet` (~5 min) |
| BERT-base, RoBERTa-base, Qwen3-8B (GPU) | `python scripts/make_faz5_notebook.py`, run `notebooks/Faz5_IMDB.ipynb` on Colab (~1.5 h; upload `share/imdb_colab_keys.parquet` when asked); unzip into `faz5_in/` | `faz5_in/*.parquet` |
| Joint analysis | `python scripts/run_imdb_tf.py` | `out/imdb_tf_results.json` |

## Revision analyses (release v1.1.0)

Order: `bash tools/reproduce_tables.sh`, then `bash tools/reproduce_revision.sh`. The second script runs the steps below, writes everything to `out/` (one log per step in `out/revision_logs/`) and ends with `tools/verify_revision.py`, which compares every regenerated number with `release_data/results/revision/`. It needs the raw datasets of `data/README.md` and about 7 GB of RAM. It refuses to start if `out/` still holds revision outputs of an earlier run.

| Step (script in `scripts/revision/`) | Content | Output in `out/` |
| --- | --- | --- |
| `rev_analysis.py` | gold-set scores, per-class results, cleaning, composition and label effects, pairwise verdicts and power, annotation agreement | `rev_results.json` |
| `rev_extra.py` | same items scored with original and gold labels | `rev_extra.json` |
| `rev_is1.py`, `rev_is1_extra.py` | benchmark-test pair differences, cross-dataset contamination and negative control (TF-IDF), neutral-class reference in the reverse direction and with the two further corpora, zero-shot LLM against gold | `json/rev_is1.json` |
| `rev_imdb_leak.py`, `rev_neutral_auc.py` | IMDB leakage count; threshold-free neutral comparison | merged into `rev_is1.json` |
| `rev_is2.py`, `rev_is2_merge.py` | GPU runs of the revision: one vs three epochs, verdicts, validation loss, contamination by model family, neutral-class reference with transformers | `rev_is2.json` |
| `rev_is4.py` | agreed-only, random-stratum-only and per-class results of the three-epoch models | `rev_is4.json` |
| `rev_tables.py`, `rev_is2_tables.py` | working spreadsheets of the same numbers (column headers in Turkish) | `revision_tables_{cpu,gpu}.xlsx` |
| `rev_extlabels.py` (not run by the script) | agreement of the ChatGPT-4o-mini relabels of Ezin et al. (2024) / Savran Kızıltepe et al. (2025) with the gold labels on the audited TRSAv1 and winvoker items (Supplementary Table S11 d-f). The labels were provided by their authors for this comparison and are not distributed, so this step cannot be rerun from the repository; its derived counts are shipped | `release_data/results/revision/rev_is7c.json` |
| `make_supplement_tables.py` | Supplementary Tables S1-S14 | `supplement/` |
| `make_figures.py` | Figures 3 and 4 | `figures/` |

Without `--refit` no model is trained: the item-level predictions of the retrained TF-IDF + LR models are read from `release_data/predictions/tfidf_refit/`, and two result sections that consist of the retraining itself (`refit_reproducibility`, and the TF-IDF part of the third-corpus reference) are copied from the shipped files; without `--third`, the check of the BERTurk runs on the two review corpora is copied too. The verifier lists whatever was copied.

### Retraining the TF-IDF + LR models (optional)

```bash
pip install datasets huggingface_hub                      # only for the download below
python tools/fetch_third_corpora.py faz4_r1_derlemler.zip  # two review corpora, pinned revisions (texts are not in this repository)
bash tools/reproduce_revision.sh --refit --third faz4_r1_derlemler.zip
```

This takes about 2.5 hours on a 2-core CPU; the double-precision winvoker fit needs about 5 GB of memory. In our end-to-end check in a clean environment on the same kind of machine, retraining reproduced the shipped revision results and the shipped predictions of the retrained models. The large training sets are sensitive to numerical details (see Determinism), so on other hardware differences are expected there, and in this mode `verify_revision.py` lists them instead of failing.

### Retraining the transformers of the revision (GPU)

`notebooks/Faz4_R1.ipynb` (generator: `scripts/revision/make_faz4_r1_notebook.py`) runs on a Colab T4 in about 20 hours over several sessions: one- and three-epoch runs on TRSAv1 and the winvoker subsample, one-epoch runs on the full winvoker training split, and BERTurk on the two review corpora. It reads the split files of Phase 4 and `faz4_r1_extra.zip`, which `python scripts/revision/make_faz4_r1_extra.py out` builds from your reconstructed annotation file (it contains benchmark texts and is therefore not distributed). The outputs of our runs, without any text, are in `release_data/predictions/faz4_r1/`.

## Determinism

All steps are scripted and run with fixed seeds (splits 0/1/2, bootstrap seed 0 unless a script states another, annotation sampling 20261007, threshold inspection 20261203). Every table and statistic is regenerated from the released prediction files. Retraining reproduces the released TF-IDF predictions exactly for the two small benchmarks; for the two large training sets, retrained models agree with the released predictions on 98–99.5% of items (Supplementary Table S9), and on the same machine a change of numerical precision alone alters 0.7% of predictions. GPU fine-tuning was not forced to be deterministic; across seeds, macro-F1 standard deviation was ≤ 0.025 (TMPR XLM-R gold) and ≤ 0.001 for IMDB accuracy. Software versions are pinned in `requirements.txt`.
