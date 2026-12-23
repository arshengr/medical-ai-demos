# Small medical AI demos

Short projects on public or simulated data. Each script prints its results and makes a video.

| Script | What it shows | Main result |
|---|---|---|
| `ecg_heartbeats.py` | Finds heartbeats with filters and a threshold, then adds noise | 2,272 of 2,273 beats on one clean recording; at -10 dB noise only 71% of detections are correct |
| `federated_learning.py` | FedAvg from scratch, 5 clients with 2 digits each | 94% federated, 20% for a client alone, 97% with all data pooled |
| `threshold_shift.py` | A fixed cancer threshold at a changed (simulated) site | Missed cancers go from about 6% to about 21% when nuclei measure 20% smaller |
| `data_leakage.py` | Feature selection before the cross-validation split, on pure noise | 86% accuracy from 5,000 random features; 50% when done correctly |
| `prevalence.py` | A 90% sensitive and 90% specific test at different disease rates | A positive test means 90% chance of disease at 50 in 100, and 8% at 1 in 100 |
| `lucky_split.py` | 500 random splits with a small and a large test set | 80% to 100% with 20 test patients, 93% to 98.5% with 400 |
| `powerline_noise.py` | Notch filter for 60 Hz noise added to a real ECG | Error falls by 98% |
| `image_resolution.py` | Digit images reduced from 64 pixels to 1 | 99%, 95%, 64% and 15% at 64, 16, 4 and 1 pixels |
| `federated_bits.py` | Federated learning with small weight updates | 94% with 4 bits per weight, the same as with 32 bits |
| `qam_noise.py` | 16-QAM symbols in noise | Simulated error rate matches theory from 24 to 6 dB |
| `label_budget.py` | Accuracy against the number of labeled patients | 90% with 10 labels, 95% with 40, 97% with 320 |

## Run

    pip install -r requirements.txt
    python federated_learning.py
    python threshold_shift.py          # and the other scripts in the same way
    python powerline_noise.py <folder with 100.dat, 100.hea and 100.atr>
    python ecg_heartbeats.py <folder with 100.dat, 100.hea and 100.atr>

`ffmpeg` must be installed for the videos. Get ECG record 100 from the MIT-BIH Arrhythmia Database on PhysioNet.

The finished videos are in `videos/`. Notebook versions of two demos are in `notebooks/`.

## Limits

- The ECG demos use one easy recording, so the score will be lower on harder ones.
- The federated and image size demos use handwritten digits, not hospital data.
- The site change in the threshold demo is simulated, and so are the leakage and 16-QAM data.
- Nothing here is for medical use.
