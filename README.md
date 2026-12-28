# batAI — Bioacoustic Bat Behavior Monitor

A deep learning system that classifies fruit bat vocalizations and predicts next-day food consumption — deployed live at the **Oregon Zoo**.

---

## Overview

Oregon Zoo zookeepers must order food for their Rodrigues flying foxes and straw-colored fruit bats one day in advance, without knowing how much the bats ate overnight. This leads to food waste or shortages.

**batAI** solves this by recording overnight vocalizations, classifying each call by behavior type, and automatically emailing zookeepers a food consumption prediction each morning.

In data from January–March 2026, the rate of straw bat "want food" calls had a moderate positive correlation (**r ≈ 0.5**, 16 days after removing one outlier) with next-day food consumption.

---

## Results

| Metric               | Goal   | Achieved   |
|-----------------------|--------|------------|
| Test Accuracy         | ≥ 98%  | **98%** ✅ |
| Macro F1 Score        | ≥ 0.90 | **0.97** ✅ |
| Embedded System Cost  | ≤ $60  | **$35** ✅ |

---

## Model

**Deployed model** (`Embedded System/bat_model.tflite`, retrained October 2026): an
average of five small 1D CNNs over mel-spectrogram features (16 kHz audio, 451 frames ×
120 mel bands plus their deltas). It is trained with balanced class weights so the
rare calls are learned, and it ignores overall loudness (recording level/distance). A small
per-class count correction (`bat_model.calibration.json`) brings total call counts closer
to the true numbers. Its results on recording nights it never trained on are in
`AI Model/bat_model_report.md` and `AI Model/bat_model_calibration_report.md`.

The original CNN-LSTM is kept as a fallback for the Pi (`Embedded System/12_29_both_species.tflite`).

**Behavior classes:** Rods fighting, Straws fighting, Straws talking, and Straws "want food",
labeled from overnight recordings.

---

## Repository Structure

```
batAI/
├── AI Model/            # Trained models (.keras) and their evaluation reports
├── Embedded System/     # Everything the Raspberry Pi needs (code, model, installer, README)
├── Preprocessing/       # Voice removal, clip extraction, spectrogram features
├── Results/             # Call counts, food data and correlations (.xlsx), plus the Apps Script
├── Training/            # Labeled clips, labels, and the training scripts
├── behavior_timeline_gui.py   # Desktop app for classifying a recording
└── README.md
```

---

## Components

**GUI** (`behavior_timeline_gui.py`) — A Tkinter app that loads a recording, splits it into vocalizations and classifies them with the original model, plots call frequency over time, and saves the counts to an Excel spreadsheet.

**Embedded System** — A self-contained Raspberry Pi Zero 2W unit installed in the bat exhibit. Listens at scheduled times, classifies calls on the device, and emails zookeepers a report with activity graphs and a food prediction. Audio is never saved. Only sounds louder than an adjustable threshold are classified, and only results with at least 60% confidence (adjustable) are counted. If there's no internet, the report is kept and sent later. Settings can be changed on the device's screen and knob, or in a terminal control panel (`batmon`) that opens when you SSH in.

Hardware: INMP441 microphone, DS3231 real-time clock, TFT LCD + EC11 rotary encoder, 3D-printed case (Onshape / Prusa MK4S).

---

## Getting Started

### Requirements

- **Raspberry Pi:** `Embedded System/install.sh` installs everything (see below).
- **Training (desktop, NVIDIA GPU recommended):** `pip install -r Training/requirements-gpu.txt`
  (or `Training/requirements.txt` without a GPU). Python 3.10–3.12.
- **Desktop GUI:** `pip install -r Training/requirements.txt matplotlib`, plus Tkinter
  (`sudo apt install python3-tk` on Ubuntu).

### Usage

There are four main ways to use this repo, depending on what you're trying to do.

#### 1. Retrain the AI model

Use this if you want to reproduce training, fine-tune on new data, or retrain from scratch.

1. The labeled clips are in `Training/Audio files/`, and the labels in `Training/Labels`.
2. Train (on a desktop; about 1–3 hours with an NVIDIA GPU):
   ```bash
   cd Training
   python train_bat_model.py --data .
   ```
3. Every candidate model is tested on recording nights it never trained on. The best one is
   exported for the Pi with its count correction. Outputs in `Training/output/`:
   - `bat_model.tflite`, `bat_model.calibration.json`, `label_encoder.pkl` — copy to the Pi
   - `report.md` — per-call-type results compared with the current model
4. Full guide, options and tips: [`Training/README.md`](Training/README.md).
   The original training script (`Training/train_audio_model.py`) is kept for reference.

#### 2. Deploy straight to the embedded system

Use this if you just want to run the trained model on hardware. `Embedded System/` already
contains the trained model, so there is nothing to copy in.

1. Set up the hardware:
   - Raspberry Pi Zero 2W
   - INMP441 I2S microphone
   - DS3231 real-time clock module
   - TFT LCD + EC11 rotary encoder for on-device controls
   - 3D-printed enclosure (`Embedded System/Part Studio 1 - Box.3mf`)
2. On the Pi, get the code and run the installer (it installs the dependencies, enables I2C/SPI/I2S, and sets up the service), then reboot:
   ```bash
   git clone https://github.com/Gandalf3244/batAI.git
   cd "batAI/Embedded System"
   sudo bash install.sh
   sudo reboot
   ```
   After the reboot, check the wiring (from the same folder):
   ```bash
   venv/bin/python test_hardware.py
   ```
3. Set the schedule, email account and recipients either on the device (turn = move, click = select, hold = back) or over SSH — the `batmon` control panel opens automatically when you log in.
4. Start the service (it records on schedule, classifies overnight, and emails zookeepers a report each morning):
   ```bash
   sudo systemctl enable --now bat-monitor
   ```

Details, wiring and troubleshooting: [`Embedded System/README.md`](Embedded%20System/README.md).

#### 3. Preprocess or review recordings on a desktop

**Preprocessing** (`Preprocessing/`) turns a raw recording into clips ready for labeling. You only
need it when adding new recordings to the dataset:

```bash
cd Preprocessing
python voice_remover.py recording.wav cleaned.wav    # removes 80–4000 Hz (human speech)
python extract_bat_clips.py cleaned.wav bat_clips    # cuts out clips of 1–10 seconds
```

Then label the clips by behavior and add them to the training labels
(see [`Training/README.md`](Training/README.md)).

**GUI** (`behavior_timeline_gui.py`) classifies a recording, plots call frequency over time, and
saves the counts to an `.xlsx` file:

```bash
python behavior_timeline_gui.py
```

> **Note:** the GUI needs the original model, `12_29_both_species.keras`, and its
> `label_encoder.pkl` in the folder you run it from. The copy of that model in `AI Model/` is
> currently an empty file, so the GUI won't start until it is restored. The retrained
> `bat_model.keras` can't be swapped in, because it takes a different input.

#### 4. Analyze the data

- **Spreadsheet** (`Results/behavior_timeline_summary.xlsx`) — call counts from recordings made
  January 29 to April 4, 2026, and food data for most of those days, with the correlations and the trendline used for the food prediction.
  The counts were made before the October 2026 retraining, so the trendline hasn't been re-checked
  with the current model.
- **Apps Script** (`Results/AppsScript.gs`) — combines the raw counts by date, then builds the correlations and scatter plots. It only works in Google Sheets.

---

## Awards

- 🥇 WSSEF — 1st Place, Animals & Behaviors
- 🥇 SWWSEF — 1st Place, Animals

---

## Authors

**Daniel Liu**
**Emily Liu**

---

## Acknowledgments

Thanks to **Hannah Molony** (bat keeper, Oregon Zoo) for providing recordings, behavioral labels, and exhibit access, and to **Danica Person** for adult sponsorship throughout the project.
