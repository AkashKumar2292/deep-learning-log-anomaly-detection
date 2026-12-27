# Run the notebooks locally

1. Create a folder, e.g. `bgl_project/`, and copy into it:
   - `Log_Anomaly_Detection_Regex_1_local.ipynb`
   - `Log_Anomaly_Detection_Drain_1_local.ipynb`
   - `requirements.txt`
2. Inside it make a folder `bgl_data/` and put in it everything you need from
   Google Drive ("BGL Log" folder):
   - `BGL.log.zip`  (required)
   - `parsed_bgl.parquet`, `parsed_bgl_drain_base.parquet`  (optional: skips re-parsing)
   - `candidates_regex.npz`, `candidates_drain.npz`  (only if you already made them)
   - `checkpoints/`, `checkpoints_drain/`  (optional: skips re-training files the regex ablation cell needs)
   - `results/`
3. Environment (Python 3.10-3.12):
   ```
   python -m venv .venv
   .venv\Scripts\activate          # Windows   (Mac/Linux: source .venv/bin/activate)
   pip install -r requirements.txt
   ```
   NVIDIA GPU: install the CUDA build of torch from https://pytorch.org/get-started/locally
   instead of the plain `pip install torch`.
4. `jupyter lab`, open a notebook, **Run All** from the top. The first cell unzips BGL.log.

Always run the two notebooks in separate sessions. Kernel > Restart before switching.
