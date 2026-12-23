"""Pure noise can look like a good medical AI model if features are picked before cross-validation.

Data: random numbers and random labels, so the honest accuracy is 50%.
"""
import warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from video_helper import *
warnings.filterwarnings("ignore")

N, KEEP, SIZES, REPEATS = 100, 20, [20, 50, 100, 200, 500, 1000, 2000, 5000], 30

def top(X, y): return np.argsort(-np.abs(X[y == 1].mean(0) - X[y == 0].mean(0)))[:KEEP]
def cv(X, y, leak, seed):
    all_data = top(X, y); hit = []                                   # the mistake: the test patients helped to pick these
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        f = all_data if leak else top(X[a], y[a])                      # the right way: pick inside the training part
        hit.append((LogisticRegression().fit(X[a][:, f], y[a]).predict(X[b][:, f]) == y[b]).mean())
    return 100 * np.mean(hit)

res = np.zeros((2, len(SIZES), REPEATS))
for r in range(REPEATS):
    rng = np.random.default_rng(r); X = rng.normal(size=(N, max(SIZES))); y = rng.permutation(np.repeat([0, 1], N // 2))
    for i, p in enumerate(SIZES):
        for k in (0, 1): res[k, i, r] = cv(X[:, :p], y, k == 0, r)
wrong, right = res.mean(2)
for p, a, b in zip(SIZES, wrong, right): print(f"{p} features: picked before the split {a:.1f}%  picked inside {b:.1f}%")

fig = new_figure("This model learned from pure noise.\nIt still scored high.", f"Simulated: 100 patients, random features, random labels. Mean of {REPEATS} runs.\n5-fold cross-validation, logistic regression, best 20 features kept.")
ax = fig.add_axes([.12, .24, .82, .50]); ax.set_xscale("log"); ax.set_xlim(18, 6000); ax.set_ylim(35, 103)
ax.set_xticks([20, 100, 1000, 5000], ["20", "100", "1,000", "5,000"]); ax.minorticks_off(); ax.set_xlabel("Number of random features to choose from"); ax.set_ylabel("Cross-validated accuracy (%)")
ax.grid(axis="y", color=LIGHT); ax.set_axisbelow(True); ax.axhline(50, color=GREY, ls="--", lw=2); ax.text(5800, 51, "Coin flip: 50%", ha="right", va="bottom", color=GREY, fontsize=18)
l1, = ax.plot([], [], "-o", color=ORANGE, lw=4, ms=10); l2, = ax.plot([], [], "-s", color=BLUE, lw=4, ms=10)
t1 = ax.text(20, 97, "", color=ORANGE, fontsize=22, fontweight="bold", va="center"); t2 = ax.text(20, 41, "", color=BLUE, fontsize=22, fontweight="bold", va="center")
def update(t):
    n = np.interp(t, [.5, 11], [0, len(SIZES) - 1]); xs = np.append(np.arange(int(n) + 1), n); px = np.interp(xs, range(8), np.log10(SIZES))
    a, b = np.interp(xs, range(8), wrong), np.interp(xs, range(8), right); l1.set_data(10 ** px, a); l2.set_data(10 ** px, b)
    t1.set_text(f"Features picked before the split: {a[-1]:.0f}%"); t2.set_text(f"Features picked inside the split: {b[-1]:.0f}%")
if __name__ == "__main__": render(fig, update, 11.5, "data_leakage.mp4", hold=4)
