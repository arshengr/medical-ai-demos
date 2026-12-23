"""How small can an image get before a classifier fails?

Data: scikit-learn handwritten digits (8 x 8 pixels), averaged down to 4 x 4, 2 x 2 and 1 x 1.
"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from video_helper import *

D = load_digits(); IM = D.images / 16; y = D.target; RES = [8, 4, 2, 1]
def shrink(a, r): k = 8 // r; return a.reshape(len(a), r, k, r, k).mean((2, 4))
def score(r, seed):
    X = shrink(IM, r).reshape(len(y), -1); a, b, c, d = train_test_split(X, y, test_size=.3, stratify=y, random_state=seed)
    return 100 * (SVC(C=10).fit(a, c).predict(b) == d).mean()
acc = np.array([[score(r, s) for s in range(10)] for r in RES]); m = acc.mean(1)
for r, a in zip(RES, acc): print(f"{r} x {r} = {r*r} pixels: {a.mean():.1f}% (from {a.min():.1f} to {a.max():.1f})")

pick = [np.where(y == k)[0][3] for k in range(10)]
fig = new_figure("How few pixels does\na model need?", "Data: scikit-learn handwritten digits. Support vector machine, retrained at each size.\nMean test accuracy of 10 random splits. Random guessing gives 10%.")
ims = []
for k in range(10):
    a = fig.add_axes([.07 + (k % 5) * .178, .665 - (k // 5) * .165, .15, .15]); ims.append(a.imshow(IM[pick[k]], cmap="gray_r", vmin=0, vmax=1)); a.set_xticks([]); a.set_yticks([])
head = fig.text(.07, .832, "", fontsize=24, va="center")
bx = fig.add_axes([.10, .19, .84, .23]); bx.set_xlim(-.6, 3.6); bx.set_ylim(0, 118); bx.set_xticks(range(4), [f"{r*r} pixel{'s' if r > 1 else ''}" for r in RES]); bx.tick_params(axis="x", labelsize=20, length=0); bx.set_ylabel("Accuracy (%)"); bx.set_yticks([0, 50, 100])
bars = bx.bar(range(4), [0] * 4, width=.62, color=BLUE); lab = [bx.text(i, 0, "", ha="center", va="bottom", fontsize=24, fontweight="bold") for i in range(4)]
def update(t):
    i = min(3, int(t / 2.8)); r = RES[i]; head.set_text(f"Each image is {r} x {r} = {r*r} pixel{'s' if r > 1 else ''}")
    S = shrink(IM[pick], r)
    for q, s in zip(ims, S): q.set_data(np.kron(s, np.ones((8 // r, 8 // r))))
    for j, b in enumerate(bars):
        u = 0 if j > i else 1 if j < i else min(1, (t - i * 2.8) / 1); b.set_height(m[j] * u); b.set_color(BLUE if m[j] > 80 else ORANGE); lab[j].set_y(m[j] * u + 2); lab[j].set_text(f"{m[j]*u:.0f}%" if u else "")
if __name__ == "__main__": render(fig, update, 11.2, "image_resolution.mp4", hold=4)
