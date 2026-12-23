"""Federated averaging (FedAvg) from scratch: 5 clients train together without sharing images.

Data: scikit-learn handwritten digits. Each client only has 2 of the 10 digits.
Run:  pip install scikit-learn numpy matplotlib ; python federated_learning.py
"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from video_helper import *

D = load_digits(); X = np.c_[D.data / 16, np.ones(len(D.data))]; y = D.target
PAIRS, ROUNDS = np.arange(10).reshape(5, 2), 40

def softmax(z): e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
def train(W, X, y, rng, epochs=2, lr=.5, batch=16):
    W = W.copy()
    for _ in range(epochs):
        order = rng.permutation(len(X))
        for i in range(0, len(order), batch):
            j = order[i:i + batch]; W -= lr * X[j].T @ (softmax(X[j] @ W) - np.eye(10)[y[j]]) / len(j)
    return W
accuracy = lambda W, X, y: 100 * (np.argmax(X @ W, 1) == y).mean()

def experiment(seed):
    rng = np.random.default_rng(seed)
    Xt, Xe, yt, ye = train_test_split(X, y, test_size=.3, stratify=y, random_state=seed)
    clients = [np.where(np.isin(yt, p))[0] for p in PAIRS]; size = np.array([len(c) for c in clients])
    W = np.zeros((65, 10)); alone = [W] * 5; pooled = W; out, models = [], []
    for _ in range(ROUNDS + 1):
        out.append((accuracy(W, Xe, ye), np.mean([accuracy(a, Xe, ye) for a in alone]), accuracy(pooled, Xe, ye))); models.append(W)
        updates = [train(W, Xt[c], yt[c], rng) for c in clients]           # each client trains on its own data
        W = sum(u * n for u, n in zip(updates, size)) / size.sum()          # the server averages the weights only
        alone = [train(a, Xt[c], yt[c], rng) for a, c in zip(alone, clients)]
        pooled = train(pooled, Xt, yt, rng)
    return np.array(out), models, Xe, ye

runs = [experiment(s) for s in range(5)]; curves = np.mean([r[0] for r in runs], 0)
for r in (1, 5, 10, 20, 40): print(f"round {r}: federated {curves[r,0]:.1f}%  alone {curves[r,1]:.1f}%  pooled {curves[r,2]:.1f}%")

# ---------- video ----------
_, models, Xe, ye = runs[0]; pick = np.random.default_rng(3).choice(len(ye), 10, replace=False)
fig = new_figure("5 clients, 1 shared model,\n0 images shared", "Data: scikit-learn handwritten digits. Mean test accuracy of 5 random splits.\nA small teaching demo, not hospital data.")
for i, p in enumerate(PAIRS):
    a = fig.add_axes([.07 + i * .175, .765, .16, .075]); a.set_xticks([]); a.set_yticks([]); a.set_facecolor("#EEF3FA")
    for s in a.spines.values(): s.set_visible(False)
    a.text(.5, .5, f"Client {i+1}\nonly {p[0]} and {p[1]}", ha="center", va="center", fontsize=17, transform=a.transAxes, linespacing=1.3)
ax = fig.add_axes([.12, .41, .60, .31]); ax.set_xlim(0, 40); ax.set_ylim(0, 103); ax.set_xlabel("Training round"); ax.set_ylabel("Test accuracy (%)")
ax.grid(axis="y", color=LIGHT); ax.set_axisbelow(True)
S = [(0, BLUE, "-", "Federated", 5), (2, GREY, "--", "All data pooled", 3), (1, ORANGE, ":", "Each one alone", 4)]
L = [ax.plot([], [], color=c, ls=s, lw=w)[0] for _, c, s, _, w in S]
T = [fig.text(.74, .41 + .31 * v / 103, "", color=c, fontsize=18, fontweight="bold", va="center", linespacing=1.15) for v, (_, c, _, _, _) in zip((82, 101, 20), S)]
head = fig.text(.07, .30, "", fontsize=20, va="center")
ims, tx = [], []
for k, i in enumerate(pick):
    a = fig.add_axes([.07 + k * .087, .185, .078, .078]); a.imshow(Xe[i, :64].reshape(8, 8), cmap="gray_r"); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_visible(True); s.set_linewidth(3)
    ims.append(a); tx.append(fig.text(.109 + k * .087, .155, "", ha="center", va="center", fontsize=20, fontweight="bold"))
def update(t):
    r = np.interp(t, [.5, 5, 12], [0, 8, 40]); n = int(r); xs = np.append(np.arange(n + 1), r)
    for l, tt, (c, _, _, name, _) in zip(L, T, S):
        v = np.interp(xs, range(41), curves[:, c]); l.set_data(xs, v); tt.set_text(f"{name}\n{v[-1]:.0f}%")
    pred = np.argmax(Xe[pick] @ models[n], 1) if n else [None] * 10
    head.set_text(f"What the shared model reads at round {n}:" )
    for a, q, p, i in zip(ims, tx, pred, pick):
        good = p == ye[i]; col = LIGHT if p is None else BLUE if good else ORANGE
        for s in a.spines.values(): s.set_color(col)
        q.set_text("?" if p is None else f"{p}" if good else f"{p} ✗"); q.set_color(GREY if p is None else col)
for q in tx: q.set_fontfamily(["DejaVu Sans"])
if __name__ == "__main__": render(fig, update, 12.5, "federated_learning.mp4", hold=4)
