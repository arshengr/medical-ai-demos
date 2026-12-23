"""How many labeled patients does a simple model need?

Data: Wisconsin Diagnostic Breast Cancer (scikit-learn), 200 random draws for each training size.
"""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from video_helper import *

X, y = load_breast_cancer(return_X_y=True); SIZES = [10, 20, 40, 80, 160, 320]
def run(n, seed):
    a, b, c, d = train_test_split(X, y, test_size=200, stratify=y, random_state=seed); a, _, c, _ = train_test_split(a, c, train_size=n, stratify=c, random_state=seed)
    return 100 * (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(a, c).predict(b) == d).mean()
acc = np.array([[run(n, s) for s in range(200)] for n in SIZES]); mean = acc.mean(1); lo, hi = np.percentile(acc, [5, 95], 1)
for n, m, a, b in zip(SIZES, mean, lo, hi): print(f"{n} labels: {m:.1f}% (middle 90%: {a:.1f} to {b:.1f})")

fig = new_figure("How many labels does\na simple model need?", "Data: Wisconsin Diagnostic Breast Cancer, tested on 200 other patients.\nLine: mean of 200 random draws. Band: middle 90% of draws. Logistic regression.")
ax = fig.add_axes([.12, .22, .82, .47]); ax.set_xlim(-.2, 5.2); ax.set_ylim(74, 101); ax.set_xticks(range(6), SIZES); ax.set_xlabel("Labeled patients used for training (doubles each step)"); ax.set_ylabel("Test accuracy (%)"); ax.grid(axis="y", color=LIGHT); ax.set_axisbelow(True)
l, = ax.plot([], [], "-o", color=BLUE, lw=4, ms=10); band = [None]; big = fig.text(.07, .765, "", fontsize=40, fontweight="bold", color=BLUE, va="center"); sm = fig.text(.40, .765, "", fontsize=22, va="center", linespacing=1.3)
def update(t):
    n = np.interp(t, [.8, 10.5], [0, 5]); k = np.arange(6); xs = np.append(np.arange(int(n) + 1), n); f = lambda v: np.interp(xs, k, v); l.set_data(xs, f(mean))
    if band[0]: band[0].remove()
    band[0] = ax.fill_between(xs, f(lo), f(hi), color=BLUE, alpha=.15, lw=0); i = int(n); big.set_text(f"{SIZES[i]} labels"); sm.set_text(f"{mean[i]:.0f}% on average,\nbut {lo[i]:.0f}% to {hi[i]:.0f}% depending on luck")
if __name__ == "__main__": render(fig, update, 11, "label_budget.mp4", hold=4)
