"""One small test set can make the same model look great or poor.

Data: Wisconsin Diagnostic Breast Cancer (scikit-learn), 500 random splits.
"""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from video_helper import *

X, y = load_breast_cancer(return_X_y=True); RUNS = 500
def run(n_test, seed):
    a, b, c, d = train_test_split(X, y, test_size=n_test, stratify=y, random_state=seed)
    a, _, c, _ = train_test_split(a, c, train_size=100, stratify=c, random_state=seed)      # same training size for both
    return 100 * (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(a, c).predict(b) == d).mean()
SETS = [(20, ORANGE), (400, BLUE)]; acc = {n: np.array([run(n, s) for s in range(RUNS)]) for n, _ in SETS}
for n in acc: print(f"{n} test patients: mean {acc[n].mean():.1f}%  lowest {acc[n].min():.1f}%  highest {acc[n].max():.1f}%  middle 95% {np.percentile(acc[n],2.5):.1f} to {np.percentile(acc[n],97.5):.1f}")

fig = new_figure("Same method. Same training size.\nOnly the test set changed.", "Data: Wisconsin Diagnostic Breast Cancer, 500 random splits, 100 patients for training.\nLogistic regression. Each dot is the accuracy of one split.")
ax = fig.add_axes([.08, .22, .86, .56]); ax.set_xlim(68, 101.5); ax.set_ylim(-.62, 1.75); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlabel("Test accuracy (%)"); ax.grid(axis="x", color=LIGHT); ax.set_axisbelow(True)
rng = np.random.default_rng(0); sc, tx, xy = [], [], []
for j, (n, c) in enumerate(SETS):
    base = 1 - j; yy = base + rng.uniform(-.28, .28, RUNS); xx = acc[n] + (rng.uniform(-.8, .8, RUNS) if n == 20 else 0); xy.append(np.c_[xx, yy])
    sc.append(ax.scatter([], [], s=55, color=c, alpha=.4, lw=0)); ax.text(68.3, base + .52, f"{n} test patients", color=c, fontsize=24, fontweight="bold", va="center"); tx.append(ax.text(68.3, base + .37, "", fontsize=20, va="center"))
def update(t):
    k = int(np.interp(t, [.5, 4, 11], [1, 30, RUNS]))
    for s, q, p, (n, _) in zip(sc, tx, xy, SETS): s.set_offsets(p[:k]); a = acc[n][:k]; q.set_text(f"From {a.min():.0f}% to {a.max():.0f}% in {k} splits")
if __name__ == "__main__": render(fig, update, 11.5, "lucky_split.mp4", hold=4)
