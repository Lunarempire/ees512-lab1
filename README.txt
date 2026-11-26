# EES 512 Lab 1 — Reinforcement-Learning-based Adaptive Channel Selection for EEG Motor-Imagery Decoding

Murang'a University of Technology · EES 512 Biomedical Instrumentation · Lab Assignment 1


## What this project does

This project implements and evaluates a **closed-loop EEG motor-imagery decoding system**
in which a reinforcement-learning agent decides **which EEG channels (electrodes) to use**
for classification, balancing **decoding accuracy** against **instrumentation cost**
(number of electrodes, wall-clock latency, and a power proxy of `channels × sample_rate`).

Three selection strategies are compared against classical baselines:

1. **ContextQ (one-shot bundle policy)** — a contextual Q-network selects, per epoch,
   one of several pre-defined electrode bundles.
2. **SeqQ (sequential policy)** — a fitted-Q-iteration agent builds a channel mask
   step by step with **add-channel / remove-channel / stop** actions (up to `MAX_K`
   channels per episode). Training episodes are augmented with simulated sensor
   noise and electrode dropouts, so the policy learns to avoid degraded channels.
3. **Baselines** — fixed electrode bundles, mutual-information selection,
   L1-regularised selection, Sequential Forward Selection (SFS), a shallow
   ConvNet, and the full-channel CSP+LDA upper bound.

Robustness is evaluated with **noise-injection and channel-dropout ablations**;
computational cost is evaluated with **per-epoch latency and power-proxy logging**.

**Dataset:** PhysioNet EEG Motor Movement/Imagery (EEGBCI), subjects 1–5,
runs 4, 8, 12 (imagined left/right fist), 64 EEG channels, filtered 8–30 Hz,
average-referenced, epoched 0–4 s per trial. Evaluation is leave-one-subject-out (LOSO)
across all five subjects — the held-out subject is never used for training.

## Repository layout

```
.
├── README.md                     <- this file
├── requirements.txt              <- exact package versions
├── notebooks/
│   ├── EES512_Lab1_Full_Analysis.ipynb   <- main code, sections 1-14
│   └── EES512_Lab1_Demo.ipynb            <- short demo: one subject, 3 required plots
├── results/                      <- CSV outputs produced by the notebooks
│   ├── milestone5_loso_subject_results.csv
│   ├── milestone5_loso_aggregate_results.csv
│   ├── milestone5_ablation_results.csv
│   ├── milestone5_ablation_summary.csv
│   ├── milestone5_sequential_results.csv
│   ├── milestone5_latency_power.csv
│   ├── milestone5_latency_power_summary.csv
│   ├── milestone5_extra_baselines.csv
│   ├── milestone5_consolidated_comparison.csv
│   └── milestone5_tradeoff_points.csv
└── report/
    └── EES512_Lab1_Report.pdf    <- final report (8-12 pages)
```

## How to run

### Option A — run locally (Linux/macOS/Windows)

```bash
git clone https://github.com/<YOUR-USERNAME>/ees512-lab1.git
cd ees512-lab1
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

Then open `notebooks/EES512_Lab1_Demo.ipynb` and run all cells
(**Kernel → Restart Kernel and Run All Cells**). The demo trains on one subject
and produces the three required plots:

- learning curve (policy training loss),
- accuracy vs. number of channels,
- channel-usage heatmap.

The first run downloads the PhysioNet EEGBCI dataset automatically
(≈1 GB, cached in `~/mne_data/`). Subsequent runs reuse the cache.

### Option B — run in Google Colab (nothing to install)

[![Run in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<YOUR-USERNAME>/ees512-lab1/blob/main/notebooks/EES512_Lab1_Demo.ipynb)

Open the badge above (or paste the same URL manually), then
**Runtime → Run all**. Results appear inline; the PhysioNet download happens
automatically.

**Approximate runtimes:** demo ≈ 5–10 min (one subject, CPU is fine);
full analysis ≈ 45–75 min on CPU for all five LOSO folds including ablations,
latency logging and the CNN baseline.

## Notebook section map (main analysis)

| Section | Content |
|---------|---------|
| 1–3 | Imports, PhysioNet download, preprocessing (8–30 Hz filter, average reference, epoching) |
| 4 | Candidate electrode bundles, label-free state features, reward construction |
| 5–7 | ContextQ one-shot bundle policy, 5-fold LOSO evaluation, 5 policy seeds |
| 8 | Aggregate metrics and baseline comparison plots |
| 11 | Noise-injection and channel-dropout ablations (frozen vs. adaptive policy) |
| 12 | Sequential policy (fitted-Q iteration: add/remove/stop actions, per-episode masks) |
| 13 | Inference-latency and power-proxy logging (per-method, with SeqQ breakdown) |
| 14 | Remaining baselines: mutual information, L1 logistic, SFS, shallow ConvNet; consolidated comparison |

## Key results

_See `results/milestone5_consolidated_comparison.csv` and
`milestone5_tradeoff_points.csv` for the full numbers._

- _[Summarise here in 3–5 bullet points once your final run is done, e.g.:_
  _"Mean LOSO accuracy of SeqQ (X.XX ± X.XX) matched full-channel CSP+LDA (X.XX)
  while using N.N of 64 channels — a XX% reduction in sampled-data volume."_]
- _[Robustness headline, e.g.: under 2-channel dropout, adaptive selection retains
  X.XX accuracy vs X.XX for the fixed montage.]_
- _[Latency headline, e.g.: mean per-epoch latency of the sequential policy is
  X.X ms, of which X.X ms is CSP+LDA and X.X ms policy inference.]_

## Limitations

- Only five subjects (the practical minimum for LOSO evaluation).
- The one-shot policy uses pre-defined bundles rather than individual electrodes;
  the sequential policy addresses this but uses candidate-limited action offers.
- Classification rewards are measured on development data; the held-out subject
  is used only for final testing (no label leakage into selection).
- Wall-clock latency on a laptop CPU is a proxy for embedded cost, and the power
  metric (`channels × sample_rate`) is a relative proxy, not a physical measurement.
- Simulated noise/dropout models electrode faults abstractly; real failures
  (impedance drift, sweat artefacts) may behave differently.

## Requirements / environment

Developed and tested with Python 3.14, CPU-only PyTorch. Exact versions in
`requirements.txt`. Core dependencies: `mne`, `numpy`, `scipy`, `scikit-learn`,
`matplotlib`, `pandas`, `torch`.

## Licence / attribution

- Dataset: [PhysioNet EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/)
  (Goldberger et al., 2000; Schalk et al., 2004).
- CSP implementation via [MNE-Python](https://mne.tools/).
- Prepared for EES 512, Murang'a University of Technology, Nov 2026.