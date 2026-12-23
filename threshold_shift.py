"""A cancer model with a "safe" threshold meets a new site where cell nuclei measure a little smaller.

Data: Wisconsin Diagnostic Breast Cancer (scikit-learn). The site change is simulated.
Run:  pip install scikit-learn numpy matplotlib ; python threshold_shift.py
"""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from video_helper import *

B = load_breast_cancer(); X, y = B.data, (B.target == 0).astype(int)      # 1 = malignant
SCALE = np.linspace(1, .8, 11)
def new_site(X, g):
    """Every length reads g times its old value, so every area reads g*g."""
    Z = X.copy()
    for j, n in enumerate(B.feature_names):
        if "area" in n: Z[:, j] *= g * g
        elif "radius" in n or "perimeter" in n: Z[:, j] *= g
    return Z

def experiment(seed):
    Xa, Xr, ya, yr = train_test_split(X, y, test_size=.6, stratify=y, random_state=seed)
    Xv, Xe, yv, ye = train_test_split(Xr, yr, test_size=.5, stratify=yr, random_state=seed)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xa, ya)
    s = np.sort(model.decision_function(Xv)[yv == 1]); thr = s[int(.05 * len(s))]   # miss at most 5% on validation
    scores = np.array([model.decision_function(new_site(Xe, g)) for g in SCALE])
    return 100 * (scores[:, ye == 1] < thr).mean(1), scores, ye, thr

runs = [experiment(s) for s in range(200)]; miss = np.array([r[0] for r in runs]); mean = miss.mean(0); lo, hi = np.percentile(miss, [5, 95], 0)
for g, m, a, b in zip(SCALE, mean, lo, hi): print(f"measured {100*(1-g):.0f}% smaller: {m:.1f}% of cancers missed (5th to 95th percentile {a:.1f} to {b:.1f})")

# ---------- video ----------
ex = int(np.argmin(((miss - mean) ** 2).sum(1))); _, sc, ye, thr = runs[ex]    # the split closest to the average
print("example split", ex, "malignant", ye.sum(), "missed", (sc[:, ye == 1] < thr).sum(1))
fig = new_figure("Same model. Same threshold.\nNew hospital.", "Data: Wisconsin Diagnostic Breast Cancer. The new-site change is simulated.\nLine: mean of 200 random splits. Band: middle 90% of splits. Not for medical use.")
sub = fig.text(.07, .85, "", fontsize=22, color=GREY, va="top")
ax = fig.add_axes([.07, .54, .87, .22]); mal = sc[:, ye == 1] - thr; n = mal.shape[1]; xr = 14
order = np.argsort(np.argsort(mal[0])); yy = ((order * 7) % 11 - 5) / 6.5
ax.axvspan(-xr, 0, color="#FCEBE3", lw=0); ax.axvline(0, color=INK, lw=2.5); ax.set_xlim(-xr, xr); ax.set_ylim(-1.05, 1.05); ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.set_xticks([]); ax.set_xlabel("Model score for each real cancer (one example split)")
ax.text(-xr + .3, 1.12, "Missed", color=ORANGE, fontsize=20, fontweight="bold", va="bottom"); ax.text(xr, 1.12, "Sent to a doctor", color=BLUE, fontsize=20, fontweight="bold", ha="right", va="bottom"); ax.text(0, 1.12, "Threshold", fontsize=18, ha="center", va="bottom")
a1, = ax.plot([], [], "o", color=BLUE, ms=12, alpha=.75, mec="white"); a2, = ax.plot([], [], "X", color=ORANGE, ms=14, mec="white")
bx = fig.add_axes([.12, .17, .56, .28]); px = 100 * (1 - SCALE); bx.set_xlim(0, 20.5); bx.set_ylim(0, 36); bx.set_xticks([0, 5, 10, 15, 20]); bx.set_xlabel("Cell nuclei measure smaller by (%)"); bx.set_ylabel("Cancers missed (%)"); bx.grid(axis="y", color=LIGHT); bx.set_axisbelow(True)
bx.axhline(5, color=GREY, ls="--", lw=2); bx.text(20.3, 1.2, "Target: 5%", ha="right", color=GREY, fontsize=17)
ln, = bx.plot([], [], color=ORANGE, lw=4); band = [None]
big = fig.text(.72, .35, "", fontsize=56, fontweight="bold", color=ORANGE, va="center"); fig.text(.72, .285, "of cancers missed\non average", fontsize=20, va="center", linespacing=1.3)
def update(t):
    s = np.interp(t, [1.5, 6, 7.5, 11.5], [0, 10, 10, 20]); g = s / 2; i = min(int(g), 9); m = mal[i] + (mal[i + 1] - mal[i]) * (g - i)
    m_ = np.clip(m, -xr + .5, xr - .5); b = m < 0; a1.set_data(m_[~b], yy[~b]); a2.set_data(m_[b], yy[b])
    sub.set_text("First hospital: misses are close to the 5% target" if s == 0 else f"New hospital: cell nuclei measure {s:.0f}% smaller")
    xs = np.append(px[px < s], s); v = np.interp(xs, px, mean); ln.set_data(xs, v); big.set_text(f"{v[-1]:.0f}%")
    if band[0]: band[0].remove()
    band[0] = bx.fill_between(xs, np.interp(xs, px, lo), np.interp(xs, px, hi), color=ORANGE, alpha=.15, lw=0)
if __name__ == "__main__": render(fig, update, 12, "threshold_shift.mp4", hold=4)
