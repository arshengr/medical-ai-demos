"""Shared plot style and a small MP4 writer (needs ffmpeg)."""
import subprocess, sys, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, GREY, BLUE, ORANGE, LIGHT = "#1B2430", "#5F6B7A", "#1F5FBF", "#C2410C", "#D5DBE3"
FPS = 30
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 18, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": GREY, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": GREY, "ytick.color": GREY, "xtick.labelsize": 16, "ytick.labelsize": 16,
    "axes.labelsize": 18, "legend.frameon": False})

def new_figure(title, footer):
    fig = plt.figure(figsize=(10.8, 10.8), dpi=100, facecolor="white")
    fig.text(.07, .955, title, fontsize=30, fontweight="bold", va="top", linespacing=1.15)
    fig.text(.07, .03, footer, fontsize=16, color=GREY, va="bottom", linespacing=1.3)
    return fig

def frame(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[:, :, :3].tobytes()

def render(fig, update, seconds, out, hold=3.0):
    """update(t) changes the figure for time t. STILLS=1,5,9 saves test frames instead."""
    if os.environ.get("STILLS"):
        for t in map(float, os.environ["STILLS"].split(",")):
            update(t); fig.savefig(f"{os.environ.get('STILL_DIR','.')}/{out[:-4]}_{t:g}.png")
        return
    tmp = out[:-4] + ".tmp.mp4"
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1080x1080",
        "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", tmp], stdin=subprocess.PIPE)
    for k in range(int(seconds * FPS)):
        update(k / FPS); last = frame(fig); p.stdin.write(last)
    for _ in range(int(hold * FPS)): p.stdin.write(last)
    p.stdin.close()
    if p.wait() == 0: os.replace(tmp, out); print("saved", out)
    else: sys.exit("ffmpeg failed")
