"""16-QAM over a noisy channel: watch the symbols blur and the errors grow. Simulated, checked against theory."""
import numpy as np
from math import erfc, sqrt
from video_helper import *

LV = np.array([-3, -1, 1, 3]) / np.sqrt(10); rng = np.random.default_rng(0); N = 400_000
def link(snr_db, n, rng):
    i, q = rng.integers(0, 4, n), rng.integers(0, 4, n); s = 10 ** (-snr_db / 20) / np.sqrt(2)
    r = np.c_[LV[i], LV[q]] + s * rng.normal(size=(n, 2)); d = np.abs(r[:, :, None] - LV).argmin(2); return r, (d[:, 0] != i) | (d[:, 1] != q)
def theory(snr_db): p = .75 * erfc(sqrt(10 ** (snr_db / 10) / 10)); return 1 - (1 - p) ** 2
DB = np.arange(24, 5, -2); sim = np.array([100 * link(d, N, rng)[1].mean() for d in DB]); th = np.array([100 * theory(d) for d in DB])
for d, a, b in zip(DB, sim, th): print(f"SNR {d} dB: {a:.3f}% symbol errors simulated, {b:.3f}% in theory")

unit = np.random.default_rng(1); n = 1200; i, q = unit.integers(0, 4, n), unit.integers(0, 4, n); z = unit.normal(size=(n, 2)); base = np.c_[LV[i], LV[q]]
fig = new_figure("What noise does to\na wireless signal", "16-QAM signal with simulated Gaussian noise. Error rate from theory, checked by simulation.\nEach dot is one received symbol. Dashed lines are the decision borders.")
ax = fig.add_axes([.07, .30, .53, .53]); ax.set_xlim(-1.7, 1.7); ax.set_ylim(-1.7, 1.7); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel("In-phase"); ax.set_ylabel("Quadrature")
for v in (-2 / np.sqrt(10), 0, 2 / np.sqrt(10)): ax.axvline(v, color=LIGHT, ls="--", lw=1.8, zorder=0); ax.axhline(v, color=LIGHT, ls="--", lw=1.8, zorder=0)
g = ax.scatter([], [], s=22, color=BLUE, alpha=.55, lw=0); e = ax.scatter([], [], s=60, color=ORANGE, marker="x", lw=2.2)
fig.text(.66, .79, "Signal-to-noise ratio", fontsize=20, color=GREY); s1 = fig.text(.66, .735, "", fontsize=46, fontweight="bold", va="center")
fig.text(.66, .61, "Wrong symbols", fontsize=20, color=GREY); s2 = fig.text(.66, .555, "", fontsize=46, fontweight="bold", color=ORANGE, va="center"); word = fig.text(.66, .43, "", fontsize=22, va="center", linespacing=1.35)
fig.text(.10, .235, "●  read correctly", fontsize=21, color=BLUE, fontweight="bold", family=["Inter", "DejaVu Sans"]); fig.text(.10, .185, "×  read wrong", fontsize=21, color=ORANGE, fontweight="bold")
def update(t):
    db = np.interp(t, [1.5, 10], [24, 6]); r = base + 10 ** (-db / 20) / np.sqrt(2) * z; d = np.abs(r[:, :, None] - LV).argmin(2); bad = (d[:, 0] != i) | (d[:, 1] != q)
    g.set_offsets(r[~bad]); e.set_offsets(r[bad] if bad.any() else np.empty((0, 2))); p = 100 * theory(db); s1.set_text(f"{db:.0f} dB"); s2.set_text("under 0.1%" if p < .1 else f"{p:.1f}%"); s2.set_fontsize(34 if p < .1 else 46)
    word.set_text("Clear signal.\nEvery point is easy\nto read." if p < 1 else "The clouds start\nto touch." if p < 20 else "The clouds overlap.\nThe receiver guesses\nwrong often.")
if __name__ == "__main__": render(fig, update, 10.5, "qam_noise.mp4", hold=4)
