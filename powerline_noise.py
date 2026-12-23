"""Remove 60 Hz power line noise from a real ECG with one notch filter.

Data: MIT-BIH Arrhythmia Database, record 100. The 60 Hz noise is added on purpose, so the clean answer is known.
Run:  python powerline_noise.py <folder with 100.dat/.hea/.atr>
"""
import sys, warnings
import numpy as np, wfdb
from scipy.signal import iirnotch, filtfilt, welch
from video_helper import *
warnings.filterwarnings("ignore")

rec = wfdb.rdrecord((sys.argv[1] if len(sys.argv) > 1 else ".") + "/100"); fs = rec.fs; clean = rec.p_signal[:, 0]
t_all = np.arange(len(clean)) / fs; noisy = clean + .4 * np.sin(2 * np.pi * 60 * t_all)
b, a = iirnotch(60, 30, fs); out = filtfilt(b, a, noisy)
rms = lambda e: np.sqrt(np.mean(e[fs:-fs] ** 2))
print(f"error before the filter {rms(noisy-clean):.3f} mV, after {rms(out-clean):.4f} mV, {100*(1-rms(out-clean)/rms(noisy-clean)):.1f}% lower")
print(f"change made to a clean signal by the same filter {rms(filtfilt(b,a,clean)-clean):.4f} mV")

i0 = 60 * fs; n = 4 * fs; tt = np.arange(n) / fs; seg = [clean[i0:i0+n], noisy[i0:i0+n], out[i0:i0+n]]
F, P = zip(*[welch(s, fs, nperseg=2048) for s in (clean, noisy, out)]); P = [10 * np.log10(p) for p in P]; F = F[0]
fig = new_figure("One filter against\npower line noise", "Data: MIT-BIH Arrhythmia Database, record 100. 60 Hz noise added on purpose.\nNotch filter at 60 Hz, quality factor 30. Not for medical use.")
sub = fig.text(.07, .845, "", fontsize=23, va="top")
ax = fig.add_axes([.13, .50, .81, .28]); ax.set_xlim(0, 4); ax.set_ylim(-1.3, 1.6); ax.set_xlabel("Time (s)"); ax.set_ylabel("ECG (mV)"); l1, = ax.plot([], [], lw=2)
bx = fig.add_axes([.13, .17, .81, .23]); bx.set_xlim(0, 100); bx.set_ylim(-75, 5); bx.set_xlabel("Frequency (Hz)"); bx.set_ylabel("Power (dB)"); bx.axvspan(58, 62, color="#FCEBE3", lw=0); bx.text(63, -4, "60 Hz", color=ORANGE, fontsize=19, fontweight="bold", va="center"); l2, = bx.plot([], [], lw=2.5)
T = ["1. The clean heartbeat signal", "2. Power line noise covers the small waves", "3. The notch filter removes 60 Hz only"]; C = [INK, ORANGE, BLUE]
def update(t):
    if t < 3: s, p, i = seg[0], P[0], 0
    elif t < 6.5: u = min(1, (t - 3) / 1.2); s, p, i = seg[0] + (seg[1] - seg[0]) * u, P[0] + (P[1] - P[0]) * u, 1
    else: u = min(1, (t - 6.5) / 3); k = int(u * n); s, p, i = np.r_[seg[2][:k], seg[1][k:]], P[1] + (P[2] - P[1]) * u, 2
    l1.set_data(tt, s); l2.set_data(F, p); l1.set_color(C[i]); l2.set_color(C[i]); sub.set_text(T[i])
if __name__ == "__main__": render(fig, update, 10.5, "powerline_noise.mp4", hold=4)
