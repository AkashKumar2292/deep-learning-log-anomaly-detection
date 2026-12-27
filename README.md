# Log Anomaly Detection on BGL using LSTM Autoencoders

Unsupervised log anomaly detection on the BGL (BlueGene/L supercomputer) dataset. The project compares LSTM autoencoders with statistical baselines under Regex and Drain log parsing, and tests a message-text representation and a severity-only score.

## Data

- **Dataset:** BGL, from LogHub (not included in this repository)
- **Records:** 4,713,493 (92.61% normal, 7.39% anomalous)
- **Split:** chronological, 70% train / 10% validation / 20% test
- **Windows:** 20 events; stride 5 for training, validation and the full test (188,536 test windows)
- **Disjoint real test:** 40,440 non-overlapping windows (37,435 normal, 3,005 anomalous), the same for both parsers

## Models

- **LSTM autoencoder:** embedding 16, hidden 32, trained on normal windows, with OOV-aware scoring
- **OOV-robust LSTM autoencoder:** same architecture, trained with 0.15 `<UNK>` masking
- **Baselines:** Event Rarity, Bigram Transition, Count Z-Score (standard and OOV-neutral), PCA, Isolation Forest, DeepLog-style next-event model
- **Message-text models:** LSTM autoencoder and PCA on TF-IDF/SVD message embeddings
- **Severity-only score**

## Results

Values are from the saved notebook outputs. Full test unless stated.

### Regex parser (99th-percentile threshold)

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Standard LSTM AE | 0.6806 | 0.2676 | 0.9302 | 0.1385 | 0.2411 |
| OOV-Robust LSTM AE | 0.6728 | 0.2450 | 0.8558 | 0.1263 | 0.2201 |
| Count Z-Score (OOV-neutral) | 0.5517 | 0.2836 | 0.9604 | 0.2196 | 0.3574 |
| Bigram Transition | 0.5774 | 0.0765 | 0.5844 | 0.0037 | 0.0074 |
| Event Rarity | 0.5684 | 0.0729 | 0.0000 | 0.0000 | 0.0000 |
| Count Z-Score | 0.5413 | 0.0686 | 0.0000 | 0.0000 | 0.0000 |

### Drain parser (99th-percentile threshold)

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Standard LSTM AE | 0.7967 | 0.3117 | 0.7765 | 0.1842 | 0.2978 |
| OOV-Robust LSTM AE | 0.7872 | 0.3075 | 0.8276 | 0.1832 | 0.3000 |
| Count Z-Score (OOV-neutral) | 0.4157 | 0.2743 | 0.6659 | 0.2162 | 0.3265 |
| Event Rarity | 0.7668 | 0.1274 | 0.0000 | 0.0000 | 0.0000 |
| Bigram Transition | 0.7658 | 0.1268 | 0.0000 | 0.0000 | 0.0000 |
| Count Z-Score | 0.7617 | 0.1248 | 0.0000 | 0.0000 | 0.0000 |

> **Note:** the two Drain LSTM rows come from the current checkpoints. Some values differ from those in the accompanying paper, which were produced with earlier checkpoints.

Event Rarity, Bigram Transition and Count Z-Score have near-zero F1 partly because of score ties at the threshold.

### Additional Drain baselines (tie-safe threshold)

| Model | ROC-AUC | PR-AUC | F1 |
|---|---|---|---|
| PCA (SPE) | 0.7874 | 0.2628 | 0.2401 |
| Isolation Forest | 0.2570 | 0.0582 | 0.0005 |
| DeepLog-style (top-9, not thresholded by percentile) | 0.7674 | 0.1276 | 0.1677 |

### Message text and severity (tie-safe threshold, five seeds where applicable)

| Model | ROC-AUC | PR-AUC | F1 |
|---|---|---|---|
| Message-text LSTM AE | 0.955 ± 0.005 | 0.847 ± 0.025 | 0.726 ± 0.120 |
| Message-text PCA | 0.856 ± 0.004 | 0.698 ± 0.009 | 0.745 ± 0.006 |
| Severity only | 0.966 | 0.489 | 0.035 |

Severity alone gives a higher ROC-AUC than the text model, so read ROC-AUC on BGL with care.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

For an NVIDIA GPU, install the CUDA build of PyTorch from https://pytorch.org/get-started/locally. The reported runs used an RTX 4060 Laptop GPU with PyTorch 2.14.0+cu126. Results can differ slightly across hardware and versions.

Put `BGL.log.zip` in `./bgl_data/`. In both notebooks, set **every** line that assigns `project_dir` to your project folder, or to `Path(".")`.

## Run order

The notebooks share one test set, so on a fresh start:

1. Run `Log_Anomaly_Detection_Regex.ipynb` up to the cell that saves `candidates_regex.npz`.
2. Restart the kernel, then run all of `Log_Anomaly_Detection_Drain.ipynb` up to the cell that saves `candidates_drain.npz`.
3. Restart the kernel and run the whole Drain notebook. This also saves the message-text scores.
4. Restart the kernel and run the whole Regex notebook. Its final cell needs those scores.

Existing checkpoints are loaded instead of retrained.

## Structure

```text
├── Log_Anomaly_Detection_Regex.ipynb
├── Log_Anomaly_Detection_Drain.ipynb
├── requirements.txt
├── README.md
├── LICENSE.txt
└── bgl_data/
    ├── checkpoints/          # Regex checkpoints
    ├── checkpoints_drain/    # Drain checkpoints and results_tables/
    ├── results/
    ├── results_drain/
    └── results_regex/
```

## License

MIT License.
