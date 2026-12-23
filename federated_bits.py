"""Federated learning with small messages: how many bits does each weight update need?

Data: scikit-learn handwritten digits. 5 clients, each with 2 of the 10 digits.
"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from video_helper import *

D = load_digits(); X = np.c_[D.data / 16, np.ones(len(D.data))]; y = D.target; BITS, ROUNDS, SEEDS = [32, 8, 4, 3, 2, 1], 40, 5
def softmax(z): e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
def train(W, X, y, rng):
    W = W.copy()
    for _ in range(2):
        o = rng.permutation(len(X))
        for i in range(0, len(o), 16): j = o[i:i+16]; W -= .5 * X[j].T @ (softmax(X[j] @ W) - np.eye(10)[y[j]]) / len(j)
    return W
def quantize(U, bits, rng):
    """Round every value to one of 2**bits levels, up or down at random so the average stays right."""
    if bits == 32: return U
    lo, hi = U.min(), U.max(); step = (hi - lo) / (2 ** bits - 1); q = (U - lo) / step
    return lo + step * np.floor(q + rng.random(U.shape))
def experiment(bits, seed):
    rng = np.random.default_rng(seed); Xt, Xe, yt, ye = train_test_split(X, y, test_size=.3, stratify=y, random_state=seed)
    C = [np.where(np.isin(yt, [2*k, 2*k+1]))[0] for k in range(5)]; n = np.array([len(c) for c in C]); W = np.zeros((65, 10)); out = []
    for _ in range(ROUNDS + 1):
        out.append(100 * (np.argmax(Xe @ W, 1) == ye).mean())
        W = W + sum(quantize(train(W, Xt[c], yt[c], rng) - W, bits, rng) * k for c, k in zip(C, n)) / n.sum()
    return out
curves = {b: np.mean([experiment(b, s) for s in range(SEEDS)], 0) for b in BITS}
kb = {b: 650 * b / 8 / 1000 for b in BITS}
for b in BITS: print(f"{b} bits: {curves[b][-1]:.1f}% after 40 rounds, mean of last 10 rounds {curves[b][-10:].mean():.1f}%, {kb[b]:.2f} kB per message")

fig = new_figure("Send less data.\nKeep the accuracy?", "Data: scikit-learn handwritten digits, 5 clients with 2 digits each. Mean of 5 random splits.\nSize counts the 650 weights that one client sends in one round.")
ax = fig.add_axes([.12, .455, .82, .365]); ax.set_xlim(0, 40); ax.set_ylim(0, 103); ax.set_xlabel("Training round"); ax.set_ylabel("Test accuracy (%)"); ax.grid(axis="y", color=LIGHT); ax.set_axisbelow(True)
SHOW = [(32, GREY, "--"), (8, BLUE, "-"), (4, "#0F766E", "-."), (2, "#B45309", ":"), (1, ORANGE, "-")]; L = [ax.plot([], [], color=c, ls=s, lw=4)[0] for _, c, s in SHOW]
for x, h in zip((.10, .40, .70), ("Bits per weight", "Message size", "Accuracy")): fig.text(x, .345, h, fontsize=18, color=GREY)
rows = [[fig.text(x, .308 - i * .042, "", fontsize=22, color=c, fontweight="bold", va="center") for x in (.10, .40, .70)] for i, (_, c, _) in enumerate(SHOW)]
def update(t):
    for i, ((b, _, _), l, r) in enumerate(zip(SHOW, L, rows)):
        u = np.clip((t - .3 - i * 2.1) / 1.9, 0, 1)
        if u > 0:
            n = u * 40; xs = np.append(np.arange(int(n) + 1), n); l.set_data(xs, np.interp(xs, range(41), curves[b])); r[0].set_text(f"{b}"); r[1].set_text(f"{kb[b]*1000:,.0f} bytes"); r[2].set_text(f"{np.interp(n, range(41), curves[b]):.0f}%")
        else: l.set_data([], []); [q.set_text("") for q in r]
if __name__ == "__main__": render(fig, update, 11, "federated_bits.mp4", hold=4)
