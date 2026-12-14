# Assignment 1 — Leakage-free Intrusion Detection on CIC-IDS2017

**Course:** DLC — Deep Learning in Cybersecurity, Astana IT University (2026–2027)
**Team:** `<Student 1 full name, ID>`, `<Student 2 full name, ID>`

Binary network-flow classification (BENIGN vs. attack) on CIC-IDS2017 with
Logistic Regression, HistGradientBoosting and a residual PyTorch MLP, using a
leakage-free time-window split, a held-out capture day for the regime-shift
test, multi-seed evaluation and an error analysis.

## Repository structure

```
notebooks/assignment1.ipynb   main notebook (all parts A–D, executed, with outputs)
src/data.py                   loading, cleaning, data-quality audit
src/split.py                  5-minute window (group) split, overlap & shift reports
src/preprocess.py             train-only imputation + scaling
src/baselines.py              Logistic Regression / HistGradientBoosting + tuning
src/mlp.py                    ResidualMLP, focal loss, training with early stopping
src/metrics.py                PR-AUC, threshold selection, latency measurement
figures/                      all figures used in the report
results/                      all tables (CSV/JSON) used in the report
report/                       Assignment1_Report.pdf + LaTeX source (main.tex)
```

## How to reproduce

1. **Dataset.** Download `GeneratedLabelledFlows.zip` from
   <https://www.unb.ca/cic/datasets/ids-2017.html> (folder `CSVs`), unzip it and
   copy the 8 CSV files from `TrafficLabelling/` into `data/raw/`.
   The dataset is not stored in this repository (≈1.2 GB).
2. **Environment** (Python 3.10+):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
   On macOS, XGBoost/LightGBM are not needed; scikit-learn's HistGradientBoosting is used.
3. **Run** `jupyter notebook notebooks/assignment1.ipynb` → *Run All*.
   Runtime ≈ 30–40 min on a 2-core CPU, peak RAM ≈ 4 GB. On Apple Silicon the
   MLP trains on the GPU (MPS) automatically.

## Method in one paragraph

Identifiers (Flow ID, IPs, ports, timestamp), a duplicated column, constant and
identical columns, and the TCP initial-window features (a fingerprint of the
single attacker machine in the testbed) are removed. Friday is held out entirely
as an unseen regime (Bot, PortScan, DDoS never appear in training). Monday–Thursday
flows are deduplicated and grouped into 5-minute capture windows; whole windows
are assigned to Train/Validation/Test (70/15/15 by rows) with zero window overlap.
All preprocessing is fitted on Train only. Hyper-parameters and decision
thresholds are selected on Validation only and frozen for Test and Friday.

## Use of generative AI

`<Describe here, as required by the course policy, which parts were produced
with the help of an AI assistant and what you verified yourselves.>`
