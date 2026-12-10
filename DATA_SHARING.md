# Data sharing statement

This file states, item by item, what this repository shares and why (release v1.1.0).

## 1. Raw benchmark texts: not shared

| Dataset | Licence / terms found | Redistribution in this repository |
| --- | --- | --- |
| winvoker (TSAD) | Hugging Face card: CC-BY-SA-4.0, but compiled from heterogeneous third-party sources (Kaggle product reviews, a Twitter sentiment corpus without a verifiable licence, HUMIR, Turkish Wikipedia under CC BY-SA/GFDL) | **No texts, no original labels** |
| TRSAv1 | README: "can be used … by citing the related study"; no formal licence | **No texts, no original labels** |
| TMRD, TMPR | Publicly distributed, but no standard licence could be verified | **No texts, no original labels** |
| IMDB v1.0 | README asks for citation of Maas et al. (2011); no explicit licence | **No texts, no original labels** |
| Northcutt et al. label errors (`cleanlab/label-errors`) | Apache-2.0 | Not copied; users download it. We only use review IDs and vote counts |

Original benchmark labels and source fields are also withheld; `tools/prepare_from_release.py` rebuilds them from the user's own copy. All shared files reference texts by **row index in the original file** (`orig_idx`, after the loader in `auditkit/loaders.py`) and/or a **truncated SHA-1 digest** (first 16 hex characters) of the raw text or of its normalized form. A digest cannot be used to recover a text; it only verifies that a user's own copy matches ours.

## 2. Shared derived data

| Path | Content | Personal data? | Licence |
| --- | --- | --- | --- |
| `release_data/annotation/annotations.csv` | 994 human-validated items: item ID, dataset, row index, stratum (A/R/E/H), text digests, two independent annotator labels, adjudication verdict and final gold label (no original label) | Annotators are pseudonymous (`annotator_1`, `annotator_2`); no names, IDs or timestamps. Texts are not included, so reviewer-written personal information (names, usernames) in reviews is not shared | CC BY 4.0 |
| `release_data/annotation/annotation_population.json` | Population sizes per stratum (weights) | No | CC BY 4.0 |
| `release_data/splits/*.csv.gz` | For each dataset and seed: `orig_idx`, text digest, train/test part, clean-test drop reason (no benchmark label) | No | CC BY 4.0 (split assignment and audit decisions only) |
| `release_data/splits/gold_*.csv` | Gold evaluation sets: item ID, digest, project gold label, stratum, weight | No | CC BY 4.0 |
| `release_data/embeddings/` | Embedding near-duplicate pairs as integer IDs + cosine; digest per ID | No | CC BY 4.0 |
| `release_data/predictions/` | Model predictions, keyed by row position in the split's test part, by gold item order, or by IMDB review ID / text digest. IMDB files keep only the correction status (flipped / dropped / kept), not the original or corrected label | No | CC BY 4.0 |
| `release_data/results/` | Aggregate statistics (JSON/CSV); `results/revision/` holds those of the revision | No | CC BY 4.0 |
| `release_data/predictions/faz4_llm/` | Qwen3-8B zero-shot predictions on the four Turkish benchmarks (test sample and gold items), keyed by position | No | CC BY 4.0 |
| `release_data/results/revision/rev_is7c.json` | Counts and shares from the comparison of the ChatGPT-4o-mini relabels of Ezin et al. (2024) / Savran Kızıltepe et al. (2025) with the gold labels. The relabels themselves were provided by their authors for this comparison only and are **not** included | No | CC BY 4.0 |
| `release_data/predictions/tfidf_refit/` | Item-level predictions and class probabilities of the TF-IDF + LR models retrained for the revision, in the order of the test part, gold set or annotation list they were scored on | No | CC BY 4.0 |
| `release_data/predictions/faz4_r1/` | BERTurk and XLM-R runs of the revision: predictions and class probabilities per epoch in the same kind of order, row numbers of the training and validation rows, run settings, per-epoch summary scores, and cleaning counts of the two review corpora. No text. The per-epoch summary files use slightly different gold weights from the paper (differences about 0.001); the paper's values are recomputed from the predictions | No | CC BY 4.0 |
| `release_data/annotation/threshold_inspection.csv` | The 150 embedding neighbour pairs inspected for the revision: dataset, similarity band, cosine, the author's judgement (column `Karar`: Kopya = duplicate, Parafraz = paraphrase, Farkli = different), integer text IDs of `release_data/embeddings/` and number of candidate pairs in the band. No text | No | CC BY 4.0 |

Not shared: the annotation spreadsheets (`Etiketleme_A.xlsx`, `Etiketleme_B.xlsx`, `Uzlasma.xlsx`), the spreadsheet of the threshold inspection, example files with raw texts (`*_examples.csv`, `cleanlab_candidates_*.csv`, `disagreements.csv`) and the Colab input bundles (including `faz4_r1_extra.zip` with the 994 annotation items), because they contain raw texts.

The two review corpora used as additional neutral references (Vitamins-Supplements Reviews, `turkish-nlp-suite/vitamins-supplements-reviews`, and MüşteriYorumları, `turkish-nlp-suite/MusteriYorumlari`; both released under CC BY-SA 4.0 on Hugging Face) are not redistributed. `tools/fetch_third_corpora.py` downloads the revisions we used.

## 3. Licence scope

CC BY 4.0 covers only project-generated content (gold annotations, audit measurements, predictions, aggregate results). Third-party benchmark content (texts, original labels, source fields) and the Northcutt et al. MTurk votes (Apache-2.0, downloaded by the user) are explicitly outside it. Code is MIT.

## 4. Human annotation

Two annotators labelled each item blind to the original label and to each other (5 classes: positive / negative / neutral / ambiguous / off-topic); they adjudicated their disagreements themselves, without the author and without seeing the original labels or sampling strata. They were two adult volunteers, native Turkish speakers and academic staff in other departments of the author's university, not members of the research team, with no competing interest and no payment; no personal data about them was collected or is released. Both agreed to take part and confirmed their voluntary participation in signed written statements. They labelled pre-existing, publicly available benchmark texts.

The Scientific Ethics Evaluation Committee of the Faculty of Science, Selcuk University, assessed the study after the annotation had been completed and decided unanimously on 21 October 2026 (meeting 2026/9, decision no. 9) that it complies with scientific ethical rules.

## 5. Reproducibility levels

1. **Recompute paper tables from shared predictions** (no GPU, no training of the revision models): `bash tools/reproduce_tables.sh`, then `bash tools/reproduce_revision.sh`.
2. **Rerun the audit and classical models from raw data** (CPU, hours): `REPRODUCE.md` steps 1–4.
3. **Retrain transformers / rerun the LLM** (Colab T4 GPU): notebooks in `notebooks/`. Results will match up to GPU non-determinism (seed std ≤ 0.025 macro-F1 in our runs; retrained one-epoch models differed from the first runs by at most 0.0023 in benchmark macro-F1).
