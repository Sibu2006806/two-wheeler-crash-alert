# Two-Wheeler Crash Alert: Control Room

Prototype developed by **Team Voltvibe** for the **Road Safety Hackathon 2027** (Indian Institute of Technology, Madras) under the topic **Protecting Two-Wheeler Riders and Pedestrians**.

> **Note:** This is a prototype that replays recorded simulated-fall sensor windows (`demo_windows.npz`), uses a simulated GPS location (`20.2961, 85.8245`), and does not transmit real emergency alerts.

---

## Overview

The application provides a **Streamlit** control-room interface that replays 6-channel motion sensor windows, extracts kinematic features in NumPy, runs a 40-tree Random Forest fall-detection classifier without heavyweight runtime ML dependencies, and manages a **15-second false-alarm cancellation countdown** before raising a simulated emergency alert.

## Repository Structure

- `app.py` — Streamlit control-room app, SVG waveform plotter, feature extractor, pure-NumPy Random Forest scorer, and live 15-second alert countdown fragment.
- `train_full.py` — Google Colab training script for the SisFall Enhanced (`Three Classes`) dataset: extracts the 24 kinematic features, trains a balanced 40-tree `RandomForestClassifier` (`max_depth=12`), tunes the F1-optimal alert threshold on the validation split, compares against a peak-impact baseline on the test split, and exports `fall_model.joblib` and `demo_windows.npz`.
- `export_model.py` — Google Colab export utility that converts `fall_model.joblib` into compressed NumPy tree arrays (`fall_model_np.npz`) so `app.py` runs without `scikit-learn` or `joblib` at runtime.
- `fall_model_np.npz` — Pre-trained 40-tree Random Forest model arrays (`n_trees = 40`, `threshold = 0.75`).
- `demo_windows.npz` — Recorded 6-channel sample windows (`x` shape `(10, 256, 6)`, `y` shape `(10,)`).
- `requirements.txt` — Runtime Python dependencies for the Streamlit app (`streamlit`, `numpy`).
- `RiderGuard idea document.pdf` — 3-page hackathon idea submission document covering problem, solution, evaluation results, limitations, and next steps.
- `RiderGuard pitch deck.pptx` — 10-slide presentation deck for **RiderGuard**.

## How It Works

1. **Offline Training & Export (`train_full.py`, `export_model.py`)**  
   Trains the 40-tree Random Forest on SisFall Enhanced in Google Colab (requiring `scikit-learn` and `joblib`) and exports the decision tree structure (`left{i}`, `right{i}`, `feat{i}`, `thr{i}`, `prob{i}`) and tuned threshold (`0.75`) into `fall_model_np.npz`.
2. **Sensor Replay & Visualization (`draw`)**  
   Computes acceleration magnitude across the first 3 channels and progressively plots an inline SVG waveform of the selected 256-sample window.
3. **Feature Extraction (`features`)**  
   Computes 24 summary features per window:
   - Acceleration magnitude (`max`, `min`, `mean`, `std`)
   - Jerk (`max`, `mean`)
   - Per-channel (`6` channels) `mean`, `std`, and peak-to-peak (`ptp`)
4. **Pure-NumPy Tree Inference (`score`)**  
   Evaluates all 40 exported decision trees from `fall_model_np.npz` and averages leaf probabilities against the `0.75` alert threshold.
5. **Alert & Rider Override (`alert_panel`)**  
   - Score `< 0.75`: Displays **Normal. No alert.**
   - Score `>= 0.75`: Starts a **15-second** countdown with an **I am OK (cancel)** button; if not cancelled in time, displays a simulated emergency alert (`112`) and an OpenStreetMap location link.

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```
