# Deep Learning-Based Anomaly Detection in Cloud-Native Applications

An end-to-end implementation comparing an unsupervised **Deep Learning approach (LSTM Autoencoder)** against a **Rule-Based Severity Baseline** for detecting anomalies in cloud application system logs using the BGL dataset.

## 📌 Problem Statement

Cloud-native applications generate vast volumes of unstructured log data. Traditional threshold-based monitoring relies on static keyword matching (e.g., searching for `ERROR` or `FATAL`), which struggles to detect complex sequential anomaly patterns and frequently triggers high false-positive rates. This project implements unsupervised **LSTM Autoencoder** architectures designed to learn normal log sequence patterns and flag reconstruction errors as anomalies, benchmarking performance against specialized OOV-robust variants, OOV-aware scoring mechanisms, Drain log template parsing, and classical baselines.

## 📊 Dataset & Preprocessing Pipeline (Version 14.0)

* **Dataset**: 

  $$
  BGL (BlueGene/L Supercomputer Log)
  $$

* **Scale & Class Distribution**: 4,713,493 parsed log lines with a highly imbalanced log-level distribution (92.61% normal logs vs. 7.39% anomalous logs).

* **Data Pipeline**:

  1. **Deterministic Parsing & Drain Template Extraction**: Custom regular expression parsing extracts structured headers and raw content, enforcing strict deterministic ordering via timestamps and original physical line numbers (`_source_order`) verified by SHA-256 fingerprinting. In Version 14.0, **Drain (`drain3`)** template mining (`depth=4`, `sim_th=0.5`, `max_children=100`) is fitted strictly on the 70% training partition (`240,720` unique messages clustered into `414` templates) to prevent test leakage, and cached as `.parquet` files (`parsed_bgl_drain_base.parquet` and `parsed_bgl_drain_base_drain.parquet`).
  2. **Vocabulary Mapping**: The Drain-mined training vocabulary encompasses **415** entries (`414` unique event templates plus a dedicated `<UNK>` token at Index 0 for unseen/unmatched events, compared to 30,050 in earlier regex-based versions).
  3. **Chronological Splitting**: Data is split chronologically prior to windowing into 70% Training (3,299,445 logs), 10% Validation (471,349 logs), and 20% Testing (942,699 logs) sets to prevent lookahead bias.
  4. **Sliding Windows**: Sequence generation uses a sliding window size of 20. Overlapping sequences utilize a step size of 5 for training (659,886 total; 601,507 normal) and primary full-test evaluation (188,536 windows), while non-overlapping strict test evaluation utilizes a step size of 20 (47,134 windows, partitioned into 7,500 clean substrate windows and 39,634 disjoint real-test windows).

## 🏗️ Methodology & Models (Version 14.0)

This pipeline evaluates six distinct anomaly detection strategies, alongside OOV-aware scoring, numerical diagnostics, and sensitivity/ablation studies:

1. **Standard LSTM Autoencoder (with OOV-Aware Scoring)**: A PyTorch-based sequence autoencoder utilizing an embedding dimension of 16 and a hidden dimension of 32 (**23,295 parameters** under the compact 415-token Drain vocabulary), trained solely on normal log windows. Inference uses **OOV-aware scoring**, computing standard cross-entropy on known tokens ($ID > 0$) while scoring `<UNK>` tokens ($ID = 0$) by the negative log probability of the most confident known-vocabulary prediction (excluding class 0).

2. **OOV-Robust Denoising LSTM Autoencoder (with OOV-Aware Scoring)**: Shares the exact architecture of the standard LSTM (23,295 parameters), but is trained on normal sequences artificially corrupted with a random `<UNK>` masking probability (`0.15`) to force contextual reconstruction and mitigate Out-Of-Vocabulary concept drift, evaluated via the same OOV-aware scoring function.

3. **Event Rarity (Classical Baseline)**: Scores sequence windows based on the negative log frequency of constituent events derived from training distributions.

4. **Bigram Transition (Classical Baseline)**: Evaluates sequences based on bigram transition probabilities, applying a default penalty probability ($1/V$) to unseen OOV transitions.

5. **Count Z-Score (Classical Baseline)**: Calculates anomaly scores based on maximum absolute standard deviations from mean event counts within window blocks.

6. **Count Z-Score (OOV-neutral)**: An optimized variant that excludes `<UNK>` (token 0) from the maximum Z-score calculation, preventing severe OOV drift from saturating the anomaly score ceiling.

### Sensitivity Audits, Chronological Slices & Statistical Tests (Version 14.0)
* **OOV-Weight Sensitivity Analysis**: Evaluates OOV-aware scoring across weighting multipliers (`0.0`, `0.25`, `0.5`, `1.0`, `2.0`) on the disjoint real test without retraining, showing stable discrimination across weights (`0.6339`–`0.6362` AUC for OOV-Robust LSTM AE for $w \ge 0.25$).
* **Count Z-Score Near-Zero-Variance Audit**: Audits all 44 near-zero-variance dimensions ($\sigma \le 10^{-3}$; 1 OOV and 43 rare non-OOV tokens), demonstrating that excluding only `<UNK>` preserves high precision/F1 (`0.3366` F1), whereas excluding all 44 degenerate dimensions collapses F1 to `0.0323`.
* **Threshold-Sensitivity Analysis**: Benchmarks validation-calibrated thresholds at the **95th**, **97.5th**, and **99th** percentiles, confirming optimal precision/F1 trade-offs at the pre-registered 99th percentile (`0.3155` F1 and `0.8027` precision for Standard LSTM AE).
* **OOV Prevalence & Chronological Slice Analysis**: Evaluates four-way OOV quadrants (achieving **0.9988** ROC-AUC on clean windows) and partitions the disjoint real test set into four consecutive segments (`Q1`–`Q4`).
* **OOV Mask-Probability Ablation & Non-Parametric Tests**: Evaluates 15 ablation checkpoints across `<UNK>` masking probabilities (`0.00`, `0.05`, `0.10`, `0.15`, `0.20`) and **three random seeds** (`42`, `43`, `44`) using **Kruskal-Wallis** and **Seed-Blocked Friedman** tests with **Holm step-down p-value correction**.

### Synthetic Anomaly Injection
The framework includes a balanced 50/50 synthetic stress-testing substrate built from 7,500 verified OOV-free, non-overlapping normal test windows (strictly index-disjoint from the secondary real-test set). Controlled permutations at fractions `0.1`, `0.2`, and `0.4` across 3 seeds measure model sensitivity to specific failure modes:
* `substitute`, `rare`, `oov`, `repeat`, and guaranteed-mutation `shuffle` mechanisms.

## 📈 Benchmark Performance (Version 14.0 Evaluation)

All models utilize a 99th-percentile threshold calibrated on the normal validation set (`83,625` windows).

### Primary Full BGL Test Evaluation

| Model | AUC | AP | Accuracy | Precision | Recall | F1-Score | FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standard LSTM AE** | **0.8058** | **0.3155** | **94.51%** | **0.7798** | 0.1946 | 0.3115 | 0.0037 |
| **OOV-Robust LSTM AE** | 0.7744 | 0.2948 | 94.13% | 0.6405 | 0.1819 | 0.2833 | 0.0070 |
| **Count Z-Score (OOV-neutral)** | 0.4157 | 0.2743 | 94.31% | 0.6659 | **0.2162** | **0.3265** | 0.0074 |
| **Event Rarity** | 0.7668 | 0.1274 | 93.62% | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| **Bigram Transition** | 0.7658 | 0.1268 | 93.52% | 0.0000 | 0.0000 | 0.0000 | 0.0011 |
| **Count Z-Score** | 0.7617 | 0.1248 | 93.62% | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

### Secondary Disjoint Real Test (Non-Overlapping)

| Model | AUC | AP | Accuracy | Precision | Recall | F1-Score | FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standard LSTM AE** | **0.7750** | **0.3199** | **93.54%** | **0.8027** | 0.1963 | 0.3155 | 0.0040 |
| **OOV-Robust LSTM AE** | 0.7495 | 0.3061 | 93.21% | 0.6975 | 0.1834 | 0.2904 | 0.0065 |
| **Count Z-Score (OOV-neutral)** | 0.4484 | 0.2864 | 93.50% | 0.7423 | **0.2176** | **0.3366** | 0.0062 |
| **Event Rarity** | 0.7199 | 0.1276 | 92.42% | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| **Bigram Transition** | 0.7188 | 0.1270 | 92.33% | 0.0000 | 0.0000 | 0.0000 | 0.0010 |
| **Count Z-Score** | 0.7137 | 0.1251 | 92.42% | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

*Note: Combining **Drain template extraction** with **OOV-aware scoring** in Version 14.0 reduces vocabulary cardinality by over $70\times$ (from 30,050 to 415) and boosts **Standard LSTM AE** to **0.8058 AUC** / **0.3155 AP** on the primary test set and **0.7750 AUC** / **0.3199 AP** on the strict disjoint real test, outperforming all baselines in AUC, AP, Accuracy, and Precision. Meanwhile, **Count Z-Score (OOV-neutral)** achieves the highest F1-score (**0.3366** / **0.3265**), whereas standard **Count Z-Score** saturates at its `20000.0` maximum validation score due to zero-variance `<UNK>` counts ($\mu_0 = 0, \sigma_0 = 0.001$), tying the 99th-percentile threshold and yielding zero positive predictions.*

## ⚙️ Training, Checkpoints & Calibration

* **Environment**: Built for Google Colab with GPU acceleration (Tesla T4 GPU) and Google Drive integration for artifact persistence (`drain3` installed via pip).
* **Optimization**: Models are trained using the Adam optimizer (LR: `0.001`, Batch Size: `512`).
* **Checkpoints & Exports**: Weights are automatically saved to `checkpoints_drain/best_ae_model.pth` and `checkpoints_drain/best_ae_oov_aware_model.pth`. Evaluation tables and sensitivity reports are exported to CSV (`primary_full_bgl_results.csv`, `real_test_results.csv`, `stress_test_results.csv`, `detector_thresholds.csv`, `chronological_slice_analysis.csv`, `oov_weight_sensitivity.csv`, `countz_near_zero_variance_audit.csv`, `threshold_sensitivity.csv`, `ablation_oov_aware_per_seed.csv`, `ablation_oov_aware_summary.csv`, `ablation_kruskal_wallis_corrected.csv`, and `ablation_friedman_corrected.csv`).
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
│   └── Log_Anomaly_Detection.ipynb # Complete prototype (smoke) & full (4.7M) execution pipeline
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

*(Note: For the initial run, ensure `FORCE_REBUILD = True` is set in the notebook to parse the raw BGL.log and build the Parquet cache. On subsequent runs, set it to `False` for faster startup).*

### 4. Running on Google Colab

1. Upload `notebooks/Log_Anomaly_Detection.ipynb` to Google Colab.
2. Mount your Google Drive containing `BGL.log.zip` or upload the dataset directly.
3. Enable GPU Hardware Acceleration (Runtime > Change runtime type > T4 GPU).
4. Execute cells sequentially.

## 📜 License

Distributed under the MIT License.
