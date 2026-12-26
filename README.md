# RiderGuard — Two-Wheeler Crash Alert Control Room

Prototype developed by **Team Voltvibe** (Centurion University of Technology and Management) for **Road Safety Hackathon 2027** (IIT Madras) under **Protecting Two-Wheeler Riders and Pedestrians** (**Theme 03: Emergency care that saves crash victims**).

> **Prototype Disclaimer:** This PoC replays recorded simulated-fall sensor windows (`demo_windows.npz`), displays a simulated GPS location (`20.2961, 85.8245`), and simulates emergency alert dispatch. It does not yet read live phone sensors or transmit real SMS/emergency calls.

---

## 1. Theme and Problem

- **Theme:** Theme 03 — *Emergency care that saves crash victims*
- **Problem Definition:** Two-wheeler riders account for a large share of severe road injuries, especially when riding alone at night or on quiet rural roads. When a lone rider crashes and becomes incapacitated or unconscious, no bystander may witness the event and the rider cannot dial for help—delaying medical treatment during the critical post-crash window.

## 2. Solution Overview

**RiderGuard** is a software prototype that detects likely two-wheeler falls from 6-axis motion sensor windows using a trained Random Forest classifier and enforces a **15-second false-alarm cancellation window** before raising an emergency alert with GPS location coordinates.

- **Who uses it:**
  - **Solo & night two-wheeler riders:** Automatic crash detection with an **I am OK (cancel)** override for non-emergency drops or bumps.
  - **Family & emergency contacts:** Target recipients of timely crash alerts with map coordinates.
  - **Emergency responders (e.g., 112):** Actionable location coordinates to shorten time-to-care.
- **What is new:** Instead of triggering on a naive single-peak acceleration threshold (which fires hundreds of false alarms on bumps), RiderGuard scores 24 multi-axis kinematic features via a compact 40-tree Random Forest compiled into dependency-free NumPy arrays (`fall_model_np.npz`, ~239 KB), paired with a 15-second rider override countdown.

## 3. How It Works

```text
[SisFall Enhanced Dataset]
           │
           ▼
   train_full.py (Colab)
   ├─ Extracts 24 kinematic features per 256-sample (6-axis) window
   ├─ Trains 40-tree RandomForestClassifier (max_depth=12, balanced)
   └─ Tunes F1 threshold (0.75) on validation split ──► fall_model.joblib + demo_windows.npz
           │
           ▼
   export_model.py (Colab)
   └─ Converts sklearn trees into compressed NumPy arrays ──► fall_model_np.npz
           │
           ▼
   app.py (Streamlit Control Room)
   ├─ Replays 6-axis window & plots live SVG acceleration waveform (draw)
   ├─ Computes 24 features (features) & evaluates 40 NumPy trees (score)
   └─ Score >= 0.75 ─► 15s "I am OK (cancel)" countdown ─► Simulated 112 alert + OSM map link
```

### Repository Structure

- `app.py` — Streamlit control-room prototype (`draw`, `features`, `score`, and `alert_panel` fragment with 15-second countdown).
- `train_full.py` — Google Colab training & evaluation script on SisFall Enhanced (`Three Classes`), exporting `fall_model.joblib` and `demo_windows.npz`.
- `export_model.py` — Google Colab script converting `fall_model.joblib` into pure-NumPy decision-tree arrays (`fall_model_np.npz`).
- `fall_model_np.npz` — Exported 40-tree Random Forest model (`n_trees = 40`, `threshold = 0.75`).
- `demo_windows.npz` — 10 recorded sample test windows (`x`: `(10, 256, 6)` `float32`; `y`: `(10,)` `int64`, 5 fall / 5 non-fall).
- `requirements.txt` — Runtime dependencies for the dashboard (`streamlit`, `numpy`).
- `RiderGuard idea document.pdf` — Idea submission covering all 8 hackathon brief points.
- `RiderGuard pitch deck.pptx` — 10-slide hackathon pitch deck.

## 4. Setup and Run

### Run the Interactive Control-Room Dashboard Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

1. Select any sample window (`Sample 1`–`Sample 10`) from the dropdown.
2. Click **Replay sensor data** to animate the acceleration waveform and compute the fall probability score.
3. For windows scoring `>= 0.75`, test either **I am OK (cancel)** during the 15-second countdown or let the countdown expire to inspect the simulated `112` alert and OpenStreetMap location link.

### Reproduce Training & Model Export (Google Colab)

1. Place `SISFALL DATASET.zip` (with the `Three Classes` memmap split) in Google Drive at `/content/drive/MyDrive/SISFALL DATASET.zip`.
2. Run `train_full.py` in a Colab cell (`scikit-learn` and `joblib` required) to train the model, print test-window metrics, and download `fall_model.joblib` and `demo_windows.npz`.
3. Run `export_model.py` in a follow-up Colab cell to generate `fall_model_np.npz`.

## 5. Data and Components

| Component / Dataset | Details | Estimated Cost |
|---|---|---|
| **Training Dataset** | SisFall (Sucerquia et al., 2017) with SisFall Enhanced annotations (Musci et al., 2018) | ₹0 (Public research dataset) |
| **Sample Data (`demo_windows.npz`)** | 10 test windows of shape `(256, 6)` (3-axis accelerometer + 3-axis gyroscope) | ₹0 |
| **Runtime Software Stack** | Python 3.11+, `streamlit`, `numpy` (no `scikit-learn` needed at inference) | ₹0 (Open-source) |
| **Target Deployment Hardware** | Rider's existing Android smartphone (built-in 6-axis IMU + GPS) | ₹0 extra hardware; SMS/data carrier charges only |

## 6. Results

Evaluated on **short test windows** (`547` fall windows in the SisFall Enhanced test split; *counted per window, not per separate fall event*):

| Method | Falls Detected | Falls Missed | False Alarms | Recall | Precision |
|---|---:|---:|---:|---:|---:|
| **RiderGuard (40-tree Random Forest, threshold 0.75)** | **446** | **101** | **83** | **81.5%** | **84.3%** |
| Simple impact threshold baseline | 252 | 295 | 519 | 46.1% | 32.7% |

### Where It Fails & Current Limitations

- **Simulated waist-worn data:** SisFall Enhanced captures simulated falls from a waist-worn sensor, not real on-road two-wheeler crashes or phone-in-pocket/handlebar orientations.
- **Untested road disturbances:** Potholes, speed breakers, sharp cornering, and hard braking have not yet been tested and could cause false alarms in real riding.
- **Window-level vs. subject-level split:** Subject independence between training and test splits has not yet been verified, and the model still misses `101 / 547` (`18.5%`) fall test windows.
- **Offline replay only:** Live smartphone IMU reading, GPS acquisition, SMS dispatch, and Odia/Hindi alerts are planned next steps and not yet implemented.

## 7. Demo and Pitch Links

- **GitHub Repository:** https://github.com/Sibu2006806/two-wheeler-crash-alert
- **Idea Submission:** [`RiderGuard idea document.pdf`](./RiderGuard%20idea%20document.pdf)
- **Pitch Deck:** [`RiderGuard pitch deck.pptx`](./RiderGuard%20pitch%20deck.pptx)
- **Demo Video (<= 2 min, Google Drive):** _Add public view link after uploading screen recording_
- **Submission Folder (Google Drive):** _Add shared folder link after uploading ZIP, idea PDF, video, and pitch deck_

## 8. Team — Voltvibe

Centurion University of Technology and Management (CUTM):

| Member | Registration ID | GitHub | Contributions |
|---|---|---|---|
| **Taha Shamim** | `250301130033` | [@shamimtaha5-droid](https://github.com/shamimtaha5-droid) | Problem research, idea framing & hackathon presentation |
| **Akash Mahakul** | `250301130043` | [@akashmahakul117](https://github.com/akashmahakul117) | SisFall Enhanced training pipeline (`train_full.py`) & pure-NumPy export (`export_model.py`) |
| **Sibu Kalyan Mohanty** | `250301130046` | [@Sibu2006806](https://github.com/Sibu2006806) | Control-room dashboard integration (`app.py`), verification, documentation & repository packaging |
| **Ankita Patra** | `250301120302` | [@anku282007](https://github.com/anku282007) | Solution testing, impact analysis & submission preparation |
