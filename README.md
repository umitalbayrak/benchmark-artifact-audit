# Benchmark Artifact Audit

Code, audit outputs and model predictions for the paper

> **Are We Benchmarking Models or Dataset Artifacts? A Reproducible Audit Framework for Sentiment Analysis Benchmarks — Evidence from Turkish Low-Resource Benchmarks with an English Comparison**
>
> Ümit Albayrak — Department of Computer Technologies, Ilgin Vocational School, Selcuk University, Konya 42600, Türkiye
>
> Manuscript under review. Citation details will be added on publication.

**Release v1.1.0** accompanies the revised manuscript. It adds the revision analyses (`scripts/revision/`), the item-level predictions of all retrained models, the Qwen3-8B predictions on the four Turkish benchmarks (missing from v1.0.0, so that the one-command reconstruction of v1.0.0 stops in a fresh copy) and one command that recomputes the revision results (`tools/reproduce_revision.sh`).

The framework audits a sentiment benchmark for five kinds of defects and measures how each one changes reported scores and model rankings:

| Defect | Tool in this repository |
| --- | --- |
| Exact and normalized duplicates, train–test leakage | `auditkit/core.py` (NFKC + Turkish-aware casing, punctuation removal; ASCII folding for cross-dataset matching) |
| Near duplicates | `auditkit/neardup.py` (MinHash LSH, character 5-grams, J ≥ 0.8) and multilingual sentence embeddings (cos ≥ 0.98, Colab notebook) |
| Cross-dataset contamination | `core.cross_overlap` (≥ 4-word texts) |
| Label errors | cleanlab on 5-fold out-of-fold probabilities, then stratified human validation (strata A = candidates, R = random non-candidates) with weighted prevalence |
| Source artifacts | per-source label composition and shortcut tests (`scripts/run_artifact.py`) |

Each model is evaluated on three test sets: **dirty** (the benchmark test split as is), **clean** (duplicates, leakage, near duplicates and label conflicts removed) and a **human-validated gold evaluation set** (weighted macro-F1).

## Datasets

Turkish: winvoker (TSAD), TRSAv1, TMRD, TMPR. English comparison: IMDB with the Northcutt et al. (2021) MTurk label corrections. The revision also uses two Turkish review corpora as additional references for the neutral class (Vitamins-Supplements Reviews and MüşteriYorumları). **No benchmark text is included in this repository.** See `DATA_SHARING.md` for what is shared and why, and `data/README.md` for where to download each dataset.

## Repository layout

```
auditkit/        reusable audit library (loaders, normalization, duplicate/leakage, MinHash, TF-IDF model)
scripts/         one script per analysis step (see REPRODUCE.md for the order); scripts/revision/ holds the revision analyses
notebooks/       Colab notebooks for GPU steps (embeddings, BERTurk/XLM-R, Qwen3-8B, BERT/RoBERTa on IMDB; Faz4_R1 = revision runs)
tools/           prepare_from_release.py (rebuild working files from shared hashes + your raw data), reproduce_tables.sh,
                 reproduce_revision.sh, verify_release.py, verify_revision.py, fetch_third_corpora.py
release_data/    hashed indices, human annotations (pseudonymous), model predictions, aggregate results
                 (predictions/faz4_r1 and predictions/tfidf_refit: retrained models of the revision; results/revision: revision results)
data/            put the raw datasets here (not distributed)
```

## Quick start: reproduce the paper tables without retraining

```bash
pip install -r requirements.txt
# 1. download the raw datasets into data/ as described in data/README.md
# 2. rebuild working files (texts verified against SHA-1 digests), recompute the tables of the first
#    submission from the shared predictions and check them against the shared results
bash tools/reproduce_tables.sh
# 3. recompute the revision results, supplementary tables and Figures 3-4, and compare them with
#    release_data/results/revision/ (no retraining)
bash tools/reproduce_revision.sh
```

Retraining the TF-IDF + LR models of the revision is optional (`bash tools/reproduce_revision.sh --refit --third <zip>`, see `REPRODUCE.md`).
The retrained models of the two large training sets do not reproduce the released predictions item by item (98-99.5% agreement; Supplementary Table S9).

To rerun everything from raw data (including training), follow `REPRODUCE.md`.

## Main results (macro-F1; mean of 3 seeds; transformers: three epochs)

| Dataset | Model | Dirty | Clean | Gold |
| --- | --- | --- | --- | --- |
| winvoker | BERTurk | 0.947 | 0.947 | 0.650 |
| winvoker | XLM-R | 0.938 | 0.937 | 0.649 |
| winvoker | TF-IDF + LR | 0.914 | 0.914 | 0.614 |
| TRSAv1 | BERTurk | 0.838 | 0.840 | 0.826 |
| TRSAv1 | XLM-R | 0.833 | 0.835 | 0.831 |
| TRSAv1 | TF-IDF + LR | 0.804 | 0.803 | 0.791 |
| TMRD | BERTurk | 0.939 | 0.939 | 0.976 |
| TMRD | XLM-R | 0.913 | 0.913 | 0.924 |
| TMRD | TF-IDF + LR | 0.922 | 0.921 | 0.929 |
| TMPR | BERTurk | 0.851 | 0.851 | 0.828 |
| TMPR | XLM-R | 0.814 | 0.814 | 0.837 |
| TMPR | TF-IDF + LR | 0.824 | 0.824 | 0.742 |

Structural cleaning changed the macro-F1 of the three main models by at most 0.002 and left their order unchanged in all four benchmarks, but removed enough to put rankings to a test only in TRSAv1. In TMPR, where an estimated 20% of rateable labels are wrong, all in one direction, the ranking changed on the gold set (dirty vs gold τ = −0.33), mainly because TF-IDF + LR fell clearly below XLM-R. In winvoker, no trained model recognized any of the 20 human-validated neutral reviews, while models trained on review-based neutral classes recognized more than half. Gold sets of this size cannot resolve most small benchmark differences. Full results are in `release_data/results/`.

## License

Code: MIT (see `LICENSE`). Project-generated data in `release_data/` (gold annotations, audit measurements, model predictions, aggregate results): CC BY 4.0. Third-party benchmark content (raw texts, original labels, source fields, MTurk votes) is outside this licence and is not redistributed; original labels are rebuilt from your own copy of each dataset. See `DATA_SHARING.md`.

## Citation

See `CITATION.cff`.
