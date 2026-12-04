# NeuroFusion-LEAD

**Research prototype:** An explainable three-branch EEG model for binary Healthy / Alzheimer's disease (AD) classification.

> **Scope and attribution:** This is a proposed standalone *NeuroFusion-LEAD* implementation, **not** an official or exact implementation of the published LEAD architecture. The temporal branch is LEAD-inspired; this repository adds separate frequency and electrode-neighborhood branches and learns a fusion gate. It is not a medical device or clinically validated diagnostic system.

![Stage 2 multi-branch architecture](docs/images/stage2_multibranch_architecture.png)

## What is included?

| Path | Description |
| --- | --- |
| `notebooks/NeuroFusion_LEAD_Step_by_Step_Kaggle_XAI.ipynb` | **Recommended:** 28 short, numbered Kaggle code cells with explanations, train/validation/testing, visual diagnostics and optional XAI. |
| `scripts/neurofusion_lead_pipeline.py` | The same end-to-end workflow as a single Python script. |
| `docs/images/stage2_multibranch_architecture.png` | Diagram of temporal, spectral and spatial feature learning. |
| `requirements.txt` | Python package dependencies. |
| `.gitignore` | Prevents accidental commits of EEG data, checkpoints and generated outputs. |

## Model overview

Input is a 19-channel EEG segment with **100 samples per channel**. Each segment is labeled with a sampling rate of **50 Hz or 100 Hz**.

1. **Temporal branch (Stage 2a):** Non-overlapping patches (length 50; stride 50), position/electrode/sampling-rate embeddings, 12-layer Transformer encoder and learned attention pooling. Output: 128 features.
2. **Spectral branch (Stage 2b):** Sample-rate-aware real FFT; per-channel summary of delta (0.5–4 Hz), theta (4–8 Hz), alpha (8–13 Hz) and beta (13–25 Hz) bins; MLP. Output: 128 features.
3. **Spatial branch (Stage 2c):** Scalp electrode coordinates from an MNE standard montage, symmetric nearest-neighbor adjacency, masked multi-head attention and attention pooling. Output: 128 features.
4. **Gated fusion (Stage 3):** A learned three-way softmax mixes the three representations.
5. **Classification (Stage 4):** A linear head produces **two logits**, corresponding to Healthy (0) and AD (1).
6. **Optional explainability:** Input Integrated Gradients and fusion gate weights **after final evaluation**. Explanations are not evidence of clinical biomarkers by themselves.

## Dataset format

**The EEG dataset is NOT included in this repository.** You must attach or provide it yourself, with appropriate permissions and privacy protection.

```text
split-dataset/
├── Train/
│   ├── X.dat
│   ├── y.dat
│   └── meta.json
├── Validation/
│   ├── X.dat
│   ├── y.dat
│   └── meta.json
└── Test/
    ├── X.dat
    ├── y.dat
    └── meta.json
```

- `X.dat`: flat `float32` binary file, mapped to `(N, 100, 19)`.
- `y.dat`: flat `float32` binary file, mapped to `(N, 3)` with columns `[class_label, subject_id, sampling_rate_hz]`.
- `meta.json`: contains integer `N`, `T`, `C`, `CHANNELS` in acquisition order, and `MONTAGE` (used to locate electrodes).
- Classes: `0 = Healthy`, `1 = AD`.
- Provided split counts: Train **640 segments / 28 subjects**, Validation **250 / 10**, Test **238 / 10**. **48** unique subjects and **1,128** total segments.

Keep the existing subject-independent Train, Validation and Test splits. **Do not resplit individual EEG segments across sets.** Confirm the subject IDs are disjoint, and inspect source recordings for preprocessing and artifact confounds.

## Run in Kaggle (recommended)

1. Create a Kaggle notebook and attach your EEG dataset.
2. Import `notebooks/NeuroFusion_LEAD_Step_by_Step_Kaggle_XAI.ipynb`.
3. Enable a GPU in Kaggle notebook settings (recommended).
4. Confirm the first code cell uses the correct Kaggle input path:

   ```python
   DATA_ROOT = Path('/kaggle/input/datasets/amjadali2018/split-dataset')
   OUT_DIR = Path('/kaggle/working/neurofusion_lead')
   ```

5. Run cells **in order**. Model selection uses **validation loss**, not test performance. Test is read only after checkpoint selection.
6. Review training curves and validation metrics before final testing. Run the **optional XAI cells only after evaluation**.
7. Save/download `/kaggle/working/neurofusion_lead/` for checkpoints, plots and CSV files.

## Run as a Python script

```bash
pip install -r requirements.txt
python scripts/neurofusion_lead_pipeline.py
```

The script currently uses Kaggle-specific default paths. Edit `DATA_ROOT` and `OUT_DIR` near its beginning to run somewhere else. The Python script runs the end-to-end workflow, including testing and XAI, and can be compute intensive. The notebook is more suitable for incremental experiments.

## Reproducibility and evaluation

- Training-only mean and standard deviation are used for channel-wise normalization of Train, Validation and Test.
- Before validation, verify subject-ID separation; use participant-grouped evaluation for future replicates.
- Training uses AdamW, cross-entropy and a weak within-batch subject-consistency penalty, with early stopping on validation loss.
- Validation metrics include confusion matrix, ROC/PR curves, and subject-level evaluation.
- Test results include segment-level and subject-level metrics, and performance by sampling rate.
- **Do not repeatedly tune on Test.** For defensible generalization claims, perform additional participant-level validation and use an independent external cohort if available.
- Power features from 1–2 second segments have limited low-frequency resolution. The 50 Hz and 100 Hz segments also represent **different durations**; examine sampling-rate/source confounds.
- `standard_1020` may trigger an MNE deprecation warning in newer versions. Before changing montage names, verify electrode/channel alignment and coordinate equivalence.

## Original LEAD reference

The proposed architecture is distinct from the original LEAD work. Refer to the original authors and repository when discussing its inspiration:

- Original LEAD project: https://github.com/DL4mHealth/LEAD
- Original LEAD preprint: https://arxiv.org/abs/2502.01678

## Responsible research use

This repository contains only code and illustrative architecture documentation. **Do not commit identifiable EEG recordings or confidential participant information.** Model accuracy alone cannot establish clinical validity, and XAI scores are not clinical explanations without further experiments.

## License

No license has been selected for this repository. Add a license of your choice before inviting others to reuse or redistribute this code.
