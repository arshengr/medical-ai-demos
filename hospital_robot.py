"""Animated illustration of the delivery robot described in our IEEE INMIC 2020 paper.

Haider, Khan, Haider, Saeed, Nisar. "Automated Robotic System for Assistance of Isolated
Patients of Coronavirus (COVID-19)". DOI: 10.1109/INMIC50486.2020.9318124
Run:  pip install numpy matplotlib ; python hospital_robot.py
"""
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle
from video_helper import *

fig = new_figure("How our hospital robot delivers\nwithout human contact", "Illustration, not real footage. The floor plan is simplified.\nBased on Haider, Khan, Haider, Saeed and Nisar, IEEE INMIC 2020.")
ax = fig.add_axes([.05, .30, .90, .54]); ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.set_aspect("equal"); ax.axis("off")
def box(x, y, w, h, fc, text, ty=.5, size=19):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.12", fc=fc, ec=GREY, lw=2, zorder=1); ax.add_patch(p)
    ax.text(x + w / 2, y + h * ty, text, ha="center", va="center", fontsize=size, zorder=2, linespacing=1.2); return p
ROOMS = {1: (4.1, 4.4), 2: (7.1, 4.4), 3: (4.1, .1), 4: (7.1, .1)}
rooms = {k: box(x, y, 2.3, 1.5, "#EEF3FA", f"Room {k}", .7 if y > 2 else .3) for k, (x, y) in ROOMS.items()}
box(.05, 3.55, 1.5, .9, "#F3F4F6", "Base", .5)
box(1.55, .1, 2.0, 1.1, "#F3F4F6", "Pharmacy\nand kitchen", .5, 18)
belt = ax.add_patch(Rectangle((1.75, 1.25), 1.6, .28, fc=GREY, zorder=1))
for a, b in [((.8, 3), (8.25, 3)), ((2.55, 3), (2.55, 1.6)), ((5.25, 4.35), (5.25, 1.65)), ((8.25, 4.35), (8.25, 1.65)), ((.8, 3), (.8, 3.5))]:
    ax.plot(*zip(a, b), color=INK, lw=7, solid_capstyle="round", zorder=1.5)
ob = [ax.add_patch(Rectangle((6.6, 2.7), .55, .6, fc=ORANGE, ec="white", lw=2, zorder=4)), ax.text(6.88, 2.42, "Obstacle", ha="center", va="top", color=ORANGE, fontsize=18, fontweight="bold")]
cart = ax.add_patch(FancyBboxPatch((0, 0), .8, .62, boxstyle="round,pad=0,rounding_size=.12", fc=BLUE, ec="white", lw=2.5, zorder=5))
load = ax.add_patch(Rectangle((0, 0), .36, .3, fc="white", zorder=6))
call = ax.text(8.25, 4.78, "", ha="center", va="center", fontsize=18, color=BLUE, fontweight="bold", zorder=3)
waves = [ax.add_patch(Circle((0, 0), 1, fill=False, ec=ORANGE, lw=3, zorder=4)) for _ in range(2)]
num = fig.text(.07, .225, "", fontsize=46, fontweight="bold", color=BLUE, va="center"); step = fig.text(.15, .225, "", fontsize=25, va="center", linespacing=1.35)

KEY = [(0, .8, 3), (2.2, .8, 3), (3.4, 2.55, 3), (4.2, 2.55, 2.0), (5.6, 2.55, 2.0), (6.4, 2.55, 3), (8.6, 5.85, 3), (11.4, 5.85, 3), (13, 8.25, 3), (13.8, 8.25, 4.1), (15.6, 8.25, 4.1), (16.3, 8.25, 3), (18.6, .8, 3)]
T, PX, PY = np.array(KEY).T
STEPS = [(0, "The patient asks for medicine or food\non a screen or a mobile app."), (2.2, "The cart goes to the conveyor belt\nand picks up the item."),
         (5.6, "Line sensors under the cart\nkeep it on the path."), (8.6, "The ultrasonic sensor sees an obstacle.\nThe cart stops and sounds an alarm."),
         (11.4, "The path is clear.\nThe cart delivers to the room."), (15.6, "The cart returns to base\nand waits for the next call.")]
def update(t):
    x, y = np.interp(t, T, PX), np.interp(t, T, PY); cart.set_x(x - .4); cart.set_y(y - .31)
    on = 5.0 <= t < 14.6; belt_item = 4.2 <= t < 5.0; load.set_visible(on or belt_item or t < 4.2)
    if on: load.set_xy((x - .18, y - .15)); load.set_facecolor("white")
    else: load.set_xy((1.8 + min(1, max(0, (t - 3.2) / 1.6)) * .57, 1.55 + (max(0, t - 4.7) / .3 * .3 if t < 5 else 0))); load.set_facecolor(BLUE)
    rooms[2].set_facecolor("#CFE0F7" if t < 2.2 and int(t * 3) % 2 == 0 or t >= 13.8 else "#EEF3FA")
    call.set_text("Request" if t < 13.8 else "Delivered")
    for o in ob: o.set_visible(6.4 <= t < 11)
    for k, w in enumerate(waves):
        w.set_visible(8.6 <= t < 11); w.center = (x, y); w.set_radius(.45 + ((t * 1.2 + k / 2) % 1) * .6); w.set_alpha(1 - ((t * 1.2 + k / 2) % 1))
    i = max(j for j, s in enumerate(STEPS) if t >= s[0]); num.set_text(str(i + 1)); step.set_text(STEPS[i][1])
    num.set_color(ORANGE if i == 3 else BLUE)
if __name__ == "__main__": render(fig, update, 18.7, "hospital_robot.mp4", hold=2)
