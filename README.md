# Deep Learning-Based Anomaly Detection in Cloud-Native Applications

An end-to-end implementation comparing an unsupervised **Deep Learning approach (LSTM Autoencoder)** against **Classical and Log-Specific Baselines** for detecting anomalies in cloud application system logs under temporal distribution shift using the BGL dataset.

## 📌 Problem Statement

Cloud-native applications generate vast volumes of unstructured log data. Traditional threshold-based monitoring relies on static keyword matching or rigid heuristics, which struggle to detect complex sequential anomaly patterns and frequently suffer under temporal vocabulary drift. This project implements unsupervised **LSTM Autoencoder** architectures designed to learn normal log sequence patterns and flag reconstruction errors as anomalies, benchmarking performance across **Drain** template mining, OOV-aware scoring mechanisms, tie-safe 99th-percentile calibration, and classical/deep baselines.

## 📊 Dataset & Preprocessing Pipeline

* **Dataset**: 

  $$
  BGL (BlueGene/L Supercomputer Log)
  $$

* **Scale & Class Distribution**: 4,713,493 parsed log lines with a highly imbalanced log-level distribution (92.61% normal logs vs. 7.39% anomalous logs).

* **Data Pipeline**:

  1. **Deterministic Parsing & Drain Template Extraction**: Custom regular expression parsing extracts structured headers and raw content, enforcing strict deterministic ordering via timestamps and original physical line numbers (`_source_order`) verified by SHA-256 fingerprinting. **Drain (`drain3`)** template mining (`depth=4`, `sim_th=0.5`, `max_children=100`) is fitted strictly on the 70% training partition (`240,720` unique messages clustered into `414` templates) to prevent test leakage, and cached as `.parquet` files (`parsed_bgl_drain_base.parquet` and `parsed_bgl_drain_base_drain.parquet`).
  2. **Vocabulary Mapping**: The Drain-mined training vocabulary encompasses **415** entries (`414` unique event templates plus a dedicated `<UNK>` token at Index 0 for unseen/unmatched events, compared to 30,050 in earlier regex-based runs).
  3. **Chronological Splitting**: Data is split chronologically prior to windowing into 70% Training (3,299,445 logs), 10% Validation (471,349 logs), and 20% Testing (942,699 logs) sets to prevent lookahead bias.
  4. **Sliding Windows**: Sequence generation uses a sliding window size of 20. Overlapping sequences utilize a step size of 5 for training (659,886 total; 601,507 normal), validation (94,266 total; 83,625 normal), and primary full-test evaluation (188,536 windows), while non-overlapping strict test evaluation utilizes a step size of 20 (47,134 windows, partitioned into 7,500 OOV-free substrate windows and 39,634 disjoint real-test windows).

## 🏗️ Methodology & Models

This pipeline evaluates nine anomaly detection strategies across primary single-run benchmarks and multi-seed robustness analyses (`S1`–`S8`):

1. **Standard LSTM Autoencoder (with OOV-Aware Scoring)**: A PyTorch-based sequence autoencoder utilizing an embedding dimension of 16 and a hidden dimension of 32 (**23,295 parameters** under the compact 415-token Drain vocabulary), trained solely on normal log windows. Inference uses **OOV-aware scoring**, computing standard cross-entropy on known tokens ($ID > 0$) while scoring `<UNK>` tokens ($ID = 0$) by the negative log probability of the most confident known-vocabulary prediction (excluding class 0).

2. **OOV-Robust Denoising LSTM Autoencoder (with OOV-Aware Scoring)**: Shares the exact architecture of the standard LSTM (23,295 parameters), but is trained on normal sequences artificially corrupted with a random `<UNK>` masking probability (`0.15`) to force contextual reconstruction and mitigate Out-Of-Vocabulary concept drift, evaluated via the same OOV-aware scoring function.

3. **Event Rarity (Classical Baseline)**: Scores sequence windows based on the negative log frequency of constituent events derived from training distributions.

4. **Bigram Transition (Classical Baseline)**: Evaluates sequences based on bigram transition probabilities, applying a default penalty probability ($1/V$) to unseen OOV transitions.

5. **Count Z-Score (Classical Baseline)**: Calculates anomaly scores based on maximum absolute standard deviations from mean event counts within window blocks.

6. **Count Z-Score (OOV-neutral)**: An optimized variant that excludes `<UNK>` (token 0) from the maximum Z-score calculation, preventing severe OOV drift from saturating the anomaly score ceiling.

7. **PCA (SPE) (Extra Baseline, `S6`)**: Fits Principal Component Analysis (`n_components=0.95`) on normal window count vectors (excluding `<UNK>`) and scores test windows via Squared Prediction Error (SPE).

8. **Isolation Forest (Extra Baseline, `S6`)**: Fits an unsupervised Isolation Forest (`n_estimators=100`, `max_samples=256`) on normal window count vectors, using negated `decision_function` scores.

9. **DeepLog-Style Next-Event LSTM (Extra Baseline, `S6`)**: Trains a causal next-event LSTM predictor (`emb=16`, `hid=32`) on normal sequences and flags windows based on top-$9$ prediction misses across known target tokens.

### Robustness, Sensitivity & Ablation Studies (`S1`–`S8` & Sections `F`–`H`)
* **Tie-Safe Threshold Calibration (`S1`)**: Implements randomized tie-breaking (`score > t` plus probability `p_tie` for `score == t`) so every detector maintains an exact 1% nominal false-positive rate on validation data even when scores tie at upper bounds.
* **Block-Bootstrap Confidence Intervals (`S2`) & Paired Testing (`S7`)**: Computes 95% block-bootstrap confidence intervals ($B=300$, block size 100 for stride-5 and 50 for stride-20) to account for window overlap, alongside paired block-bootstrap differences and OOV-stratified evaluations (achieving **0.999** ROC-AUC / **0.981** AP on OOV-free primary test windows).
* **Multi-Seed Stability (`S3`) & 5-Seed OOV-Mask Ablation (Section `G`)**: Trains Standard and OOV-Robust LSTM autoencoders across **five random seeds** (`42`–`46`), and evaluates 25 total runs across `<UNK>` masking probabilities (`0.00`, `0.05`, `0.10`, `0.15`, `0.20`) using **Kruskal-Wallis** and **Seed-Blocked Friedman** tests with **Holm step-down p-value correction**.
* **Random vs. Chronological Split & Stride Sensitivity (`S4`–`S5`)**: Demonstrates how leaky random window splits (`block=1`, F1 `0.8319`) and block-random splits (`block=2000`, F1 `0.8321`) artificially inflate metrics compared to chronological evaluation (5-seed mean F1 `0.2897`), and verifies stability across test strides (`20`, `10`, `5`).
* **OOV Prevalence, Chronological Slices & Optional Sensitivity Audits (Sections `F` & `H`)**: Evaluates four-way OOV quadrants, consecutive test quarters (`Q1`–`Q4`), OOV-weight multipliers (`0.0`–`2.0`), Count Z-Score near-zero-variance dimensions (44 dims with $\sigma \le 10^{-3}$), and threshold percentiles (`95`, `97.5`, `99`).

### Synthetic Anomaly Injection
The framework includes a balanced 50/50 synthetic stress-testing substrate built from 7,500 verified OOV-free, non-overlapping normal test windows (strictly index-disjoint from the secondary real-test set). Controlled permutations at fractions `0.1`, `0.2`, and `0.4` across 3 seeds measure model sensitivity to specific failure modes:
* `substitute`, `rare`, `oov`, `repeat`, and guaranteed-mutation `shuffle` mechanisms.

## 📈 Benchmark Performance

All models utilize a 99th-percentile threshold calibrated on the normal validation set (`83,625` windows).

### Primary Full BGL Test Evaluation (Original Rule `score > threshold`, Single Run)

| Model | AUC | AP | Accuracy | Precision | Recall | F1-Score | FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standard LSTM AE** | **0.8058** | **0.3155** | **94.51%** | **0.7798** | 0.1946 | 0.3115 | 0.0037 |
| **OOV-Robust LSTM AE** | 0.7744 | 0.2948 | 94.13% | 0.6405 | 0.1819 | 0.2833 | 0.0070 |
| **Count Z-Score (OOV-neutral)** | 0.4157 | 0.2743 | 94.31% | 0.6659 | **0.2162** | **0.3265** | 0.0074 |
| **Event Rarity** | 0.7668 | 0.1274 | 93.62% | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| **Bigram Transition** | 0.7658 | 0.1268 | 93.52% | 0.0000 | 0.0000 | 0.0000 | 0.0011 |
| **Count Z-Score** | 0.7617 | 0.1248 | 93.62% | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

### Secondary Disjoint Real Test (Non-Overlapping, Original Rule)

| Model | AUC | AP | Accuracy | Precision | Recall | F1-Score | FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standard LSTM AE** | **0.7750** | **0.3199** | **93.54%** | **0.8027** | 0.1963 | 0.3155 | 0.0040 |
| **OOV-Robust LSTM AE** | 0.7495 | 0.3061 | 93.21% | 0.6975 | 0.1834 | 0.2904 | 0.0065 |
| **Count Z-Score (OOV-neutral)** | 0.4484 | 0.2864 | 93.50% | 0.7423 | **0.2176** | **0.3366** | 0.0062 |
| **Event Rarity** | 0.7199 | 0.1276 | 92.42% | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| **Bigram Transition** | 0.7188 | 0.1270 | 92.33% | 0.0000 | 0.0000 | 0.0000 | 0.0010 |
| **Count Z-Score** | 0.7137 | 0.1251 | 92.42% | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

### Extra Baselines & Multi-Seed Summary (Tie-Safe 99th-Percentile Rule)

| Model | Split / Evaluation | AUC | AP | Precision | Recall | F1-Score | FPR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standard LSTM AE (5-seed mean)** | Primary Full Test | **0.8035** | **0.3091** | **0.8201** | 0.1762 | 0.2897 | — |
| **OOV-Robust LSTM AE (5-seed mean)** | Primary Full Test | 0.7933 | 0.2950 | 0.7957 | 0.1742 | 0.2850 | — |
| **PCA (SPE)** | Primary Full Test | 0.7871 | 0.2582 | 0.7927 | 0.1415 | 0.2401 | 0.0025 |
| **DeepLog-style (top-9)** | Primary Full Test | 0.7675 | 0.1277 | 0.1282 | **0.2536** | 0.1703 | 0.1175 |
| **Isolation Forest** | Primary Full Test | 0.2570 | 0.0582 | 0.0154 | 0.0002 | 0.0005 | 0.0011 |
| **Standard LSTM AE (5-seed mean)** | Disjoint Real Test | **0.7708** | **0.3145** | **0.8539** | 0.1766 | 0.2923 | — |
| **OOV-Robust LSTM AE (5-seed mean)** | Disjoint Real Test | 0.7632 | 0.3020 | 0.8432 | 0.1742 | 0.2880 | — |
| **PCA (SPE)** | Disjoint Real Test | 0.7580 | 0.2679 | 0.8409 | 0.1424 | 0.2436 | 0.0022 |
| **DeepLog-style (top-9)** | Disjoint Real Test | 0.7196 | 0.1275 | 0.1253 | **0.2453** | 0.1659 | 0.1404 |
| **Isolation Forest** | Disjoint Real Test | 0.3005 | 0.0694 | 0.0000 | 0.0000 | 0.0000 | 0.0009 |

*Note: Combining **Drain template extraction** with **OOV-aware scoring** reduces vocabulary cardinality by over $70\times$ (from 30,050 to 415) and boosts **Standard LSTM AE** to **0.8058 AUC** / **0.3155 AP** on the primary test set and **0.7750 AUC** / **0.3199 AP** on the strict disjoint real test, outperforming all baselines in AUC, AP, Accuracy, and Precision. Under the original rule (`score > threshold`), standard **Count Z-Score** saturates at its `20000.0` maximum validation score due to zero-variance `<UNK>` counts ($\mu_0 = 0, \sigma_0 = 0.001$), tying the 99th-percentile threshold and yielding zero positive predictions; applying the **tie-safe rule** (`S1`) restores its F1 to `0.1632` (primary) and `0.1608` (disjoint).*

## ⚙️ Training, Checkpoints & Calibration

* **Environment**: Built for Google Colab with GPU acceleration (Tesla T4 GPU) and Google Drive integration for artifact persistence (`drain3` installed via pip).
* **Optimization**: Models are trained using the Adam optimizer (LR: `0.001`, Batch Size: `512`).
* **Checkpoints & Exports**:
  * Model weights and multi-seed logs are saved under `checkpoints_drain/` (`best_ae_model.pth`, `best_ae_oov_aware_model.pth`, `multiseed_results.csv`).
  * Paper robustness tables are exported to `checkpoints_drain/results_tables/` (`tie_safe_primary.csv`, `tie_safe_disjoint.csv`, `bootstrap_ci_primary.csv`, `bootstrap_ci_disjoint.csv`, `random_vs_chronological.csv`, `random_vs_chronological_3seeds.csv`, `stride_sensitivity.csv`, `extra_baselines.csv`, `multiseed_summary.csv`, `paired_lstm_minus_countz.csv`, `drain_ablation_partial.csv`, `drain_ablation_per_seed.csv`, `drain_ablation_summary.csv`, and `drain_ablation_tests.csv`).
  * Single-run reports and optional sensitivity analyses are exported to the working directory and `results/` (`primary_full_bgl_results.csv`, `real_test_results.csv`, `stress_test_results.csv`, `detector_thresholds.csv`, `chronological_slice_analysis.csv`, `oov_weight_sensitivity.csv`, `countz_near_zero_variance_audit.csv`, and `threshold_sensitivity.csv`).
* **Early Stopping**: Validation loss is monitored with a patience of 3 epochs (`MIN_DELTA = 1e-4`, `MAX_EPOCHS = 30`).
* **Thresholding**: Decision thresholds for all models are dynamically calibrated at the **99th-percentile** of their normal validation set scores (`3.557956` for Standard LSTM AE, `4.348856` for OOV-Robust LSTM AE, `16.302960` for Event Rarity, `11.102078` for Bigram Transition, `20000.000000` for Count Z-Score, and `141.343124` for Count Z-Score OOV-neutral).

## 📂 Repository Structure

```text
deep-learning-log-anomaly-detection/
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
├── notebooks/
│   └── Log_Anomaly_Detection.ipynb # Complete execution, robustness & ablation pipeline
```

## 🚀 How to Run

### 1. Clone the Repository

```bash
git clone https://github.com/AkashKumar2292/deep-learning-log-anomaly-detection.git
cd deep-learning-log-anomaly-detection
```

### 2. Set Up Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
pip install -r requirements.txt
pip install drain3
```

### 3. Run the Jupyter Notebook

```bash
jupyter notebook notebooks/Log_Anomaly_Detection.ipynb
```

*(Note: For the initial run, ensure `FORCE_REBUILD = True` is set in Cell 1 to parse the raw `BGL.log` and build the Parquet cache, and execute Cell 1b to mine Drain templates. On subsequent runs, set `FORCE_REBUILD = False` for faster startup).*

### 4. Running on Google Colab

1. Upload `notebooks/Log_Anomaly_Detection.ipynb` to Google Colab.
2. Mount your Google Drive containing `BGL.log.zip` in `MyDrive/BGL Log/` or upload the dataset directly.
3. Enable GPU Hardware Acceleration (Runtime > Change runtime type > T4 GPU).
4. Execute cells top to bottom (run `S1` before `S2`–`S7` so calibration helpers are initialized).

## 📜 License

Distributed under the MIT License.