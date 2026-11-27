# LogOrder: code, data splits and results of an event-order shuffling study in log-based anomaly detection

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24603872.svg)](https://doi.org/10.5281/zenodo.24603872)

Archived on Zenodo: https://doi.org/10.5281/zenodo.24603872 (this DOI covers all versions and resolves to the latest).

This repository holds the code, the exact data splits and every result file of a controlled study of event order in log-based anomaly detection. On three public log datasets (HDFS, BGL and Thunderbird), each detector is trained and tested three times on the same events: in their original order, after one fixed permutation applied to every session (`shuffled_fixed`), and after an independent random permutation of each session (`shuffled_session`). Only the order changes; the events, their counts and the session lengths stay the same.

The layout is flat: scripts, result files and documentation all sit in this one folder.

## Contents

| Files | What they are |
|---|---|
| `s00_fresh_start.py` | Helper for a new user: prepares the processed-data folder from the raw logs and the files in this release (see *Running from scratch*). |
| `s01_…py` to `s28_…py` | The 28 notebook cells that produced every result, exported verbatim in run order. Colab shell lines (`!pip …`) are kept as comments. |
| `JournalLogOrder_R2.ipynb` | The same 28 cells as a Colab notebook, outputs cleared. |
| `R2_*.csv`, `R2_09_gpu.json` | Result files written by the scripts: per-run metrics for every seed, epoch and test subset, per-epoch training losses, summaries and statistical tests. |
| `HDFS_splits.csv`, `BGL_splits.csv`, `TB_splits.csv` | The split of every HDFS session (block id) and every BGL and Thunderbird window (start line), for the main splits and the alternative splits of `s22`. |
| `*_template_dict_th0.4.csv`, `BGL_id_remapping.csv` | Drain3 template dictionaries (similarity threshold 0.4) and the BGL map from collapsed template ids to the dense ids used by the models. |
| `TB_meta.json`, `TB_parse_audit.csv` | Thunderbird parsing metadata and the parse audit of `s15`. |
| `EMBEDDINGS.json` | Model name, shape and template-string fingerprint of the frozen sentence embeddings used by `s24`–`s27`. |
| `ENVIRONMENT.json` | Library versions and GPUs. |
| `MANIFEST.csv` | Size, row count and SHA-256 of every result and split file. |
| `requirements.txt`, `CITATION.cff`, `LICENSE` | Environment, citation metadata and licence. |

The per-run validation and test scores (3,314 `.npz` files) and the three template-embedding arrays are too large for GitHub. They are archived separately on Zenodo as `LogOrder_predictions.zip`: https://doi.org/10.5281/zenodo.PREDICTIONS_DOI. They are needed only to re-run the bootstrap in `s23` or to re-score runs without training.

## Data

The raw logs are not included. All three datasets come from the Loghub collection, Zenodo record 10.5281/zenodo.3227177 (version 7), which the scripts download themselves:

- **HDFS**: `HDFS_1.tar.gz`; 11,175,629 lines, 575,061 sessions (block ids), 16,838 anomalous; chronological 70/15/15 split; sessions truncated to 100 events.
- **BGL**: `BGL.tar.gz`; 4,747,963 lines, 47,480 windows of 100 lines; main split by 10 chronological chunks (train 0, 2–6, 9; validation 1; test 7, 8).
- **Thunderbird**: `Thunderbird.tar.gz`, first 10,000,000 lines; 100,000 windows of 100 lines; same chunk split as BGL.

Parsing uses Drain3 0.9.11 with similarity threshold 0.4. The exact steps are in `s01`, `s02` and `s14`.

**Loghub notice.** The Loghub datasets are freely available for research or academic work. For any usage or distribution of the Loghub datasets, refer to the Loghub repository (https://github.com/logpai/loghub) and cite: Jieming Zhu, Shilin He, Pinjia He, Jinyang Liu and Michael R. Lyu, "Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics", IEEE International Symposium on Software Reliability Engineering (ISSRE), 2023. The template dictionaries and split files here are derived from those datasets.

## Environment

All scripts ran on Google Colab (Python 3.13) with the data on Google Drive. Versions are in `requirements.txt` and `ENVIRONMENT.json`:

- numpy 2.4.6, pandas 2.2.3, scipy 1.16.3, scikit-learn 1.6.1, torch 2.14.1 (CUDA 13.0 build), drain3 0.9.11, sentence-transformers 5.7.0.
- GPUs: NVIDIA L4 for `s09`–`s16` (notebook Cells 3–8B), Tesla T4 for `s17`–`s27` (Cells 9–16). The two GPUs give slightly different numbers for the same seed; `R2_09_gpu.json` and `s21`/`s23` record and test this.

Every script mounts Google Drive and reads and writes under

```
/content/drive/MyDrive/Research/LogOrderAblation/For Journal/
    data/processed/      data/thunderbird/      data/sensitivity/      data/embeddings/
    revision_R2/         (result files, per-run scores, checkpoints)
    export/              (the two zip files made by s28)
```

To use another location, change the `ROOT` line near the top of each script.

## Run order

Run the scripts in file-name order, in one Colab notebook or as notebook cells. Every training script is restart-safe: finished runs are skipped, so after a disconnect the same script is run again.

| Script | Notebook cell | Runtime | What it does |
|---|---|---|---|
| s00 | — | CPU | Fresh start only: supplies the reference files that s01 and the BGL rebuild need. |
| s01 | 0A | CPU | Downloads and parses HDFS, builds sessions, the split and the model inputs; saves only if every check passes. |
| s02 | 0B | CPU | Rebuilds BGL and checks it against files kept from the project's earlier phase. |
| s03 | 0B-CHECK | CPU | Shows that the one failing s02 check is a CSV read/write artefact, then saves. Must run in the same session as s02. |
| s04 | 1 | CPU | Exact-sequence and template-multiset overlap between training and test data. |
| s05 | — | CPU | Deletes partial output of an earlier version of s06 (harmless on a fresh run). |
| s06 | 2 | CPU | Order-free baselines: random forest, logistic regression, isolation forest, PCA residual. |
| s07 | 2-DIAG | CPU | Logistic-regression convergence diagnosis; writes nothing. |
| s08 | 2C | CPU | Finishes s06 and adds scaled logistic regression. |
| s09 | 3 | GPU | Next-event LSTM, HDFS and BGL, 3 orderings × 15 seeds. |
| s10 | 4 | GPU | Prefix and session-length analysis; LSTM with an end-of-session token. |
| s11 | 5 | GPU | Self-attention next-event model; false alarms by ordering novelty. |
| s12 | 6 | GPU | Positive control: order-only anomalies built from normal test sessions. |
| s13 | 7 | GPU | Likelihood probe; supervised BiLSTM and Transformer classifiers. |
| s14 | 8A | CPU | Downloads and parses the first 10 million Thunderbird lines. |
| s15 | 8A-CHECK | CPU | Thunderbird parse audit. |
| s16 | 8B | GPU | Every model on Thunderbird. |
| s17 | 9 | GPU | Five further fixed permutations on HDFS. |
| s18 | 11A | CPU | Sensitivity data: Drain3 thresholds 0.3/0.5, BGL windows of 20/50/200 lines. |
| s19 | 11B | GPU | Sequence models on the sensitivity data. |
| s20 | 11C | CPU | Random forest on the sensitivity data. |
| s21 | 10 | GPU | BGL next-event LSTM with 105 further seeds (120 in total). |
| s22 | 12 | GPU | Alternative splits: BGL chronological, HDFS random, Thunderbird chronological. |
| s23 | 13 | CPU | Statistics for the whole study (paired tests, TOST, Holm, bootstrap). Reads only saved files. |
| s24 | 15 | GPU | Supervised BiLSTM reading frozen all-MiniLM-L6-v2 template embeddings. |
| s25 | 15B | GPU | s24 on Thunderbird for 30 epochs. |
| s26 | 15C | GPU | s24 on HDFS for 30 epochs. |
| s27 | 16 | GPU | BGL supervised BiLSTM, ID and text input, 30 epochs. |
| s28 | 14 | CPU | Exports the result files, splits and MANIFEST.csv, and the prediction archive. |

Seeds: 15 per configuration for the main comparisons (42, 123, 2026, 5, 7, 11, 55, 77, 88, 100, 200, 300, 500, 700, 999); 5 for the sensitivity, permutation and split checks and for HDFS in s24–s26; seeds 1001–1105 added for the BGL LSTM in s21.

## Running from scratch

`s01` and `s02` check each rebuild against reference files kept from the project's earlier phase, and stop without saving if anything differs. A new user does not have those files. For a fresh run:

1. Copy the CSV files of this release to a Drive folder and set `RELEASE_DIR` in `s00` to it (default: `<ROOT>/release`).
2. Run `s00`. It copies the HDFS template dictionary that `s01` reads, and rebuilds BGL with the unchanged Cell 0B code. The BGL result is checked against `BGL_template_dict_th0.4.csv`, `BGL_template_dict_collapsed_th0.4.csv`, `BGL_splits.csv` and `BGL_id_remapping.csv`. Only if every check passes does it save every BGL file the later scripts read.
3. Run `s01`, skip `s02` and `s03`, and continue from `s04`.

`s00` was tested on synthetic BGL-format data: its saved files were identical to those of the Cell 0B code, and it saved nothing when a release file was altered.

## Gates that stop a script

Many scripts stop with a `STOP:` message when a check fails, before any result is written. Two of them stopped during the original run, and the next scripts resolved them:

- **`s02` (Cell 0B):** one of 1,823 BGL template strings differed from the saved dictionary. `s03` showed that the difference is a CSV read/write artefact (a trailing null character) and then saved the files. A fresh run uses `s00` instead.
- **`s06` (Cell 2):** the logistic-regression reproduction check expects the BGL F1 of an earlier run (0.811918) and stops at 0.813259. `s07` shows that the solver converges and gives 0.813259 also with ten times more iterations. The earlier run used numpy 2.0.2 (here 2.4.6) with the same scipy and scikit-learn versions. `s08` then completes the baselines. A fresh run of `s06` stops at the same check; the runs already finished are kept, and `s07` and `s08` complete the rest.

Some reproduction checks compare with numbers from earlier runs. The random-forest checks run on the CPU and are exact. The checks on GPU-trained models use ranges or tolerances, because near-tied scores can change slightly between GPUs (`s21` re-scores an L4 checkpoint on a T4 with a stated tolerance).

## Statistics

`s23` and `s24`–`s27` compare each shuffled ordering with the original order over paired seeds, using:

- 95% confidence intervals;
- the Wilcoxon signed-rank test (paired t-test when there are fewer than 6 seeds);
- TOST equivalence with margins of ±0.05 F1 and ±0.01 AUROC;
- Holm correction within each family.

`s23` also reports Vargha–Delaney A12 and a bootstrap over test sessions.

The AUROC margin was set after the first 15 BGL LSTM seeds had been seen. AUPRC has no equivalence margin. The test files give the raw and Holm-adjusted p-values for every comparison.

## Checking the files

```
python -c "import hashlib,csv;[print(r['file'], hashlib.sha256(open(r['file'],'rb').read()).hexdigest()==r['sha256']) for r in csv.DictReader(open('MANIFEST.csv'))]"
```

## Licence

Code (`*.py`, `*.ipynb`): MIT licence, see `LICENSE`. Result, split and dictionary files (`*.csv`, `*.json`): Creative Commons Attribution 4.0 International (CC BY 4.0). The Loghub notice above also applies to every file derived from the Loghub datasets.

## Citation

Hasib, A. (2026). *LogOrder: code, data splits and results of an event-order shuffling study in log-based anomaly detection* (Version 1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24603872

The same entry is in `CITATION.cff` and behind the "Cite this repository" button on GitHub. The prediction archive has its own record: https://doi.org/10.5281/zenodo.PREDICTIONS_DOI.
