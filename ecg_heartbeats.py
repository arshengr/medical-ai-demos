"""Find heartbeats in a real ECG with simple signal processing, then add noise until it fails.

Data: MIT-BIH Arrhythmia Database, record 100 (PhysioNet), which comes with expert beat labels.
Run:  pip install wfdb scipy numpy matplotlib ; python ecg_heartbeats.py <folder with 100.dat/.hea/.atr>
"""
import sys, warnings
import numpy as np, wfdb
from scipy.signal import butter, filtfilt, find_peaks
from video_helper import *
warnings.filterwarnings("ignore")

path = (sys.argv[1] if len(sys.argv) > 1 else ".") + "/100"
rec, ann = wfdb.rdrecord(path), wfdb.rdann(path, "atr")
fs, ecg = rec.fs, rec.p_signal[:, 0]
BEATS = set("NLRBAaJSVrFejnE/fQ?")
labels = np.array([s for s, c in zip(ann.sample, ann.symbol) if c in BEATS])

def detect(x):
    b, a = butter(2, [5 / (fs / 2), 15 / (fs / 2)], "band")      # 1. keep the QRS frequencies
    f = filtfilt(b, a, x)
    w = int(.12 * fs)
    energy = np.convolve(np.gradient(f) ** 2, np.ones(w) / w, "same")  # 2. slope, squared, smoothed
    n = 5 * fs                                                     # 3. threshold for each 5 s block
    thr = np.concatenate([np.full(len(energy[i:i+n]), .3 * np.percentile(energy[i:i+n], 98))
                          for i in range(0, len(energy), n)])
    p, _ = find_peaks(energy, distance=int(.25 * fs))
    p = p[energy[p] > thr[p]]
    r = []
    for q in p:                                                    # 4. move to the R peak
        lo = max(0, q - int(.1 * fs)); r.append(lo + np.argmax(np.abs(f[lo:q + int(.1 * fs)])))
    return np.unique(r)

def score(found, truth, tol=int(.1 * fs)):
    used, tp = np.zeros(len(found), bool), 0
    for r in truth:
        i = np.argmin(np.abs(found - r))
        if abs(found[i] - r) <= tol and not used[i]: used[i] = True; tp += 1
    return tp, len(truth) - tp, len(found) - tp                    # correct, missed, false alarms

def add_noise(x, snr_db, rng): return x + rng.normal(0, np.sqrt(np.var(x) / 10 ** (snr_db / 10)), len(x))

found = detect(ecg); tp, fn, fp = score(found, labels)
print(f"clean: {tp} of {len(labels)} beats found, {fn} missed, {fp} false alarms")
SNRS = [20, 10, 5, 0, -5, -10]; rng = np.random.default_rng(0); sens, ppv = [], []
for s in SNRS:
    rows = np.array([(t / (t + m), t / (t + f)) for t, m, f in (score(detect(add_noise(ecg, s, rng)), labels) for _ in range(5))])
    sens.append(rows[:, 0].mean() * 100); ppv.append(rows[:, 1].mean() * 100)
    print(f"SNR {s:>3} dB: found {sens[-1]:.1f}%  of detections correct {ppv[-1]:.1f}%")

# ---------- video ----------
W, START = 8, 30                                                   # window length and start, seconds
i0, i1 = START * fs, (START + W) * fs; tt = np.arange(i1 - i0) / fs
noisy = add_noise(ecg, -10, np.random.default_rng(1)); nf = detect(noisy)
near = np.array([np.min(np.abs(labels - q)) <= int(.1 * fs) for q in nf])
fig = new_figure("Finding heartbeats without deep learning", "Data: MIT-BIH Arrhythmia Database, record 100 (one 30-minute recording).\nNoise is simulated. Mean of 5 noise runs. Not for medical use.")
sub = fig.text(.07, .895, "", fontsize=22, color=GREY, va="top")
ax = fig.add_axes([.12, .55, .82, .25]); ax.set_xlim(0, W); ax.set_ylabel("ECG (mV)"); ax.set_xlabel("Time (s)")
line, = ax.plot([], [], color=INK, lw=1.8)
ok, = ax.plot([], [], "o", color=BLUE, ms=11, ls="", label="Correct beat")
bad, = ax.plot([], [], "X", color=ORANGE, ms=13, ls="", label="False alarm")
ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncols=2, fontsize=17, handletextpad=.2)
big = fig.text(.12, .39, "", fontsize=64, fontweight="bold", color=BLUE, va="center")
small = fig.text(.12, .30, "", fontsize=22, va="center")
bx = fig.add_axes([.12, .17, .82, .27]); bx.set_visible(False)
bx.set_xlim(-.3, 5.3); bx.set_ylim(60, 103); bx.set_xticks(range(6), [str(s) for s in SNRS])
bx.set_xlabel("Signal-to-noise ratio (dB), more noise to the right"); bx.set_ylabel("Percent"); bx.grid(axis="y", color=LIGHT); bx.set_axisbelow(True)
l1, = bx.plot([], [], "-o", color=BLUE, lw=3, ms=9, label="Real beats found"); l2, = bx.plot([], [], "--s", color=ORANGE, lw=3, ms=9, label="Detections that are correct")
bx.legend(loc="lower left", fontsize=17)

def update(t):
    second = t >= 8
    x, d = (noisy, nf) if second else (ecg, found)
    p = min(1, (t - 8) / 5 if second else t / 7); k = max(2, int(p * (i1 - i0)))
    line.set_data(tt[:k], x[i0:i0 + k]); line.set_linewidth(1 if second else 1.8)
    seg = x[i0:i1]; ax.set_ylim(seg.min() - .15 * np.ptp(seg), seg.max() + .15 * np.ptp(seg))
    m = (d >= i0) & (d < i0 + k); g = near[m] if second else np.ones(m.sum(), bool); q = d[m]
    ok.set_data((q[g] - i0) / fs, x[q[g]]); bad.set_data((q[~g] - i0) / fs, x[q[~g]])
    sub.set_text("Test 2: the same heart, buried in heavy noise (-10 dB)" if second else "Test 1: a clean recording")
    big.set_visible(not second); small.set_visible(not second); bx.set_visible(second)
    c = int(np.interp(t, [0, 6.5], [0, tp])); big.set_text(f"{c:,} / {len(labels):,}")
    small.set_text("beats found in 30 minutes, checked against expert labels")
    if second:
        n = np.clip((t - 8.5) / 4.5 * 5, 0, 5); xs = np.append(np.arange(int(n) + 1), n)
        l1.set_data(xs, np.interp(xs, range(6), sens)); l2.set_data(xs, np.interp(xs, range(6), ppv))
if __name__ == "__main__": render(fig, update, 13.5, "ecg_heartbeats.mp4", hold=4)
