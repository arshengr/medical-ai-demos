# Small medical AI demos

Three short projects on public data. Each script prints its results and makes a video.

| Script | What it shows | Main result |
|---|---|---|
| `ecg_heartbeats.py` | Finds heartbeats with filters and a threshold, then adds noise | 2,272 of 2,273 beats on one clean recording; at -10 dB noise only 71% of detections are correct |
| `federated_learning.py` | FedAvg from scratch, 5 clients with 2 digits each | 94% federated, 20% for a client alone, 97% with all data pooled |
| `threshold_shift.py` | A fixed cancer threshold at a changed (simulated) site | Missed cancers go from about 6% to about 21% when nuclei measure 20% smaller |

## Run

    pip install -r requirements.txt
    python federated_learning.py
    python threshold_shift.py
    python ecg_heartbeats.py <folder with 100.dat, 100.hea and 100.atr>

`ffmpeg` must be installed for the videos. Get ECG record 100 from the MIT-BIH Arrhythmia Database on PhysioNet.

The finished videos are in `videos/`. Notebook versions of two demos are in `notebooks/`.

## Limits

- The ECG test uses one easy recording, so the score will be lower on harder ones.
- The federated demo uses handwritten digits, not hospital data.
- The site change in the threshold demo is simulated.
- Nothing here is for medical use.
