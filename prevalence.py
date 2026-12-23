"""The same 90% accurate test means very different things when the disease is common or rare."""
import numpy as np
from video_helper import *

SENS, SPEC, N = .90, .90, 1000
def counts(prev):
    sick = round(N * prev); tp = round(sick * SENS); fp = round((N - sick) * (1 - SPEC)); return sick, tp, fp
for p in (.5, .2, .1, .05, .01):
    s, tp, fp = counts(p); print(f"prevalence {100*p:.0f}%: {s} sick, {tp} true alarms, {fp} false alarms, chance of disease after a positive test {100*tp/(tp+fp):.0f}%")

fig = new_figure("A 90% accurate test says \"positive\".\nHow likely is the disease?", "Calculated for 1,000 people. The test finds 90% of sick people\nand is right for 90% of healthy people. Not for medical use.")
ax = fig.add_axes([.07, .30, .56, .53]); ax.set_xlim(-1, 40); ax.set_ylim(-1, 25); ax.axis("off")
gx, gy = np.meshgrid(np.arange(40), np.arange(25)); P = np.c_[gx.ravel(), gy.ravel()]
order = np.random.default_rng(4).permutation(N); dots = ax.scatter(P[:, 0], P[:, 1], s=60, c=LIGHT, lw=0)
big = fig.text(.67, .62, "", fontsize=62, fontweight="bold", color=BLUE, va="center"); fig.text(.67, .535, "chance of disease\nafter a positive test", fontsize=20, va="center", linespacing=1.3)
fig.text(.67, .79, "Sick people", fontsize=20, color=GREY); pr = fig.text(.67, .735, "", fontsize=36, fontweight="bold")
k1 = fig.text(.10, .235, "", fontsize=22, color=BLUE, fontweight="bold"); k2 = fig.text(.10, .185, "", fontsize=22, color=ORANGE, fontweight="bold"); k3 = fig.text(.10, .135, "", fontsize=22, color=GREY)
STOPS = [.5, .2, .1, .05, .01]
def update(t):
    i = min(4, int(t / 2.4)); u = min(1, max(0, (t - i * 2.4) / .8)); prev = STOPS[i] if i == 0 else STOPS[i - 1] + (STOPS[i] - STOPS[i - 1]) * u
    s, tp, fp = counts(prev); c = np.array([LIGHT] * N, dtype=object); c[order[:tp]] = BLUE; c[order[tp:s]] = INK; c[order[N - fp:]] = ORANGE
    dots.set_color(list(c)); big.set_text(f"{100*tp/(tp+fp):.0f}%"); big.set_color(BLUE if tp >= fp else ORANGE); pr.set_text(f"{100*prev:.0f} in 100")
    k1.set_text(f"●  {tp} sick, test positive"); k2.set_text(f"●  {fp} healthy, test positive (false alarm)"); k3.set_text(f"●  {s-tp} sick, missed (dark dots)")
for q in (k1, k2, k3): q.set_fontfamily(["Inter", "DejaVu Sans"])
if __name__ == "__main__": render(fig, update, 12, "prevalence.mp4", hold=4)
