"""Light-background (print) figures for the final report.

All data comes from the same loaders as the presentation (presentation/build_final_deck.py),
so the report and the slides always show the same numbers.
"""
from __future__ import annotations

import runpy
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
D = runpy.run_path(str(HERE.parent / "presentation" / "build_final_deck.py"), run_name="report_data")

INK, INK2, INK3 = "#1B1B1F", "#55565E", "#8A8C93"
GRID, RED, GRAY, LIGHT = "#E7E7EA", "#C8102E", "#9A9CA4", "#F3F3F5"
plt.rcParams.update({
    "font.family": "Aptos", "font.size": 10.5, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": "#C9C9CE", "xtick.color": INK2, "ytick.color": INK2, "axes.facecolor": "white",
    "figure.facecolor": "white", "savefig.facecolor": "white", "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.titlesize": 11, "axes.titleweight": "semibold", "axes.titlelocation": "left",
})
SPEED = LinearSegmentedColormap.from_list("speed", ["#F4C3C8", "#E5707C", RED, "#7A0A16", "#3A0509"])
ag, hl, tr, base_tr = D["ag"], D["hl"], D["tr"], D["base_tr"]
center, race = D["center"], D["race"]
mmss = D["mmss"]


def save(fig, name):
    p = FIG / name
    fig.savefig(p, dpi=250, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    return p


def fig_track():
    x, y, v = ag.track_x_m.values, ag.track_y_m.values, ag.speed_kmh.values
    seg = np.concatenate([np.c_[x, y][:-1, None], np.c_[x, y][1:, None]], axis=1)
    fig, ax = plt.subplots(figsize=(6.3, 3.9))
    ax.grid(False)
    lc = LineCollection(seg, cmap=SPEED, norm=plt.Normalize(50, 270), linewidth=3.2, capstyle="round")
    lc.set_array(v[:-1])
    ax.add_collection(lc)
    for km, _, name in D["CORNERS"]:
        i = int(np.argmin(np.abs(ag.progress_m.values / 1000 - km)))
        ax.annotate(name, (x[i], y[i]), xytext=(10, 6), textcoords="offset points", fontsize=8.5, color=INK2)
    ax.plot(x[0], y[0], marker="s", color=INK, ms=5)
    ax.annotate("start / finish", (x[0], y[0]), xytext=(8, -12), textcoords="offset points", fontsize=8.5, color=INK)
    ax.set_xlim(x.min() - 60, x.max() + 220)
    ax.set_ylim(y.min() - 60, y.max() + 60)
    ax.set_aspect("equal")
    ax.axis("off")
    cax = fig.add_axes([0.62, 0.86, 0.25, 0.025])
    cb = fig.colorbar(lc, cax=cax, orientation="horizontal", ticks=[60, 160, 260])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8.5, colors=INK2, length=0)
    cb.ax.set_title("speed, km/h", fontsize=8.5, color=INK2, loc="left")
    return save(fig, "fig_track.png")


def fig_system():
    fig, ax = plt.subplots(figsize=(7.4, 2.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    boxes = [(0.1, "Assetto\nCorsa", "vehicle\nphysics", False),
             (1.75, "Telemetry\nplugin", "car state\nat 25 Hz", False),
             (3.4, "Gym\nenvironment", "125-value\nobservation", False),
             (5.05, "Reward\nwrapper", "reward and\nsteering filter", True),
             (6.7, "SAC\nagent", "actor, critics,\nreplay memory", True),
             (8.35, "Virtual\njoystick", "steering, throttle,\nbrake", False)]
    w = 1.5
    for x, h, b, ours in boxes:
        ax.add_patch(FancyBboxPatch((x, 1.55), w, 1.5, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="#FBE9EB" if ours else LIGHT, ec=RED if ours else "#C9C9CE", lw=1.1))
        ax.text(x + w / 2, 2.6, h, ha="center", va="center", fontsize=8.3, fontweight="semibold", color=INK,
                linespacing=1.05)
        ax.text(x + w / 2, 1.93, b, ha="center", va="center", fontsize=7.2, color=INK2, linespacing=1.1)
    for i in range(len(boxes) - 1):
        x0 = boxes[i][0] + w
        ax.add_patch(FancyArrowPatch((x0 + 0.01, 2.3), (boxes[i + 1][0] - 0.01, 2.3), arrowstyle="-|>",
                                     mutation_scale=9, color=INK3, lw=1))
    ax.add_patch(FancyArrowPatch((9.1, 1.5), (0.85, 1.5), connectionstyle="arc3,rad=-0.18", arrowstyle="-|>",
                                 mutation_scale=10, color=INK3, lw=1))
    ax.text(5, 0.55, "actions are applied in real time, 25 times a second, closing the loop", ha="center",
            fontsize=8.3, color=INK2)
    ax.add_patch(plt.Rectangle((0.1, 0.02), 0.3, 0.16, fc="#FBE9EB", ec=RED, lw=1))
    ax.text(0.5, 0.1, "written or substantially modified by our team", va="center", fontsize=7.8, color=INK2)
    ax.add_patch(plt.Rectangle((4.6, 0.02), 0.3, 0.16, fc=LIGHT, ec="#C9C9CE", lw=1))
    ax.text(5.0, 0.1, "existing software (simulator, assetto_corsa_gym, vJoy)", va="center", fontsize=7.8,
            color=INK2)
    return save(fig, "fig_system.png")


def fig_learning():
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), sharex=True)
    W = 100
    for ax, (title, col, yt) in zip(axes, [("Attempts that finish a lap", "lap_completed", [0, 20, 40, 60]),
                                           ("Mean distance per attempt", None, [0, 25, 50, 75, 100])]):
        for d, color, length, lab in [(center, GRAY, 5786.6, "centreline phase"), (race, RED, D["LAP_M"], "racing-line phase")]:
            s = d[col] * 100 if col else d.progress_m.clip(lower=0) / length * 100
            ax.plot(d.h, s.rolling(W, min_periods=W // 2).mean(), color=color, lw=1.5, label=lab)
        ax.axvspan(0, D["SWITCH_H"], color=LIGHT, lw=0, zorder=0)
        ax.set_xlim(0, 37.5)
        ax.set_ylim(0, yt[-1] * 1.08)
        ax.set_yticks(yt)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
        ax.set_xlabel("hours of driving experience")
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", visible=False)
    axes[1].set_title("Mean distance per attempt (share of a lap)", fontsize=10)
    axes[0].legend(loc="upper left", frameon=False, fontsize=8, handlelength=1.2)
    fig.tight_layout(w_pad=2.5)
    return save(fig, "fig_learning.png")


def fig_laptimes():
    cl, rl = center[center.lap_completed == 1], race[race.lap_completed == 1]
    fig, ax = plt.subplots(figsize=(6.6, 2.8))
    ax.scatter(cl.h, cl.lap_s, s=14, color=GRAY, lw=0, label="centreline phase")
    ax.scatter(rl.h, rl.lap_s, s=8, color=RED, alpha=.5, lw=0, label="racing-line phase")
    med = rl.set_index("h").lap_s.rolling(60, min_periods=20).median()
    ax.plot(med.index, med.values, color=INK, lw=1.3, label="rolling median (60 laps)")
    ax.set_xlim(0, 37.5)
    ax.set_ylim(110, 195)
    ax.set_yticks([120, 140, 160, 180])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: mmss(v, 0)))
    ax.set_xlabel("hours of driving experience")
    ax.set_ylabel("estimated lap time")
    ax.grid(axis="x", visible=False)
    leg = ax.legend(loc="upper right", frameon=False, fontsize=8, markerscale=1.5)
    for h in leg.legend_handles:
        h.set_alpha(1)
    return save(fig, "fig_laptimes.png")


def fig_telemetry():
    fig, (a, b) = plt.subplots(2, 1, figsize=(6.6, 3.3), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    km = ag.progress_m / 1000
    a.plot(base_tr.progress_m / 1000, base_tr.speed_kmh, color=GRAY, lw=1.1, label="classical baseline (60 km/h target)")
    a.plot(km, ag.speed_kmh, color=RED, lw=1.5, label="RL agent, flying lap")
    for x, v, n in D["CORNERS"]:
        a.text(x, v - 8, n, ha="center", va="top", fontsize=7.2, color=INK2)
    a.set_ylim(0, 290)
    a.set_yticks([0, 100, 200])
    a.set_ylabel("speed, km/h")
    a.legend(loc="upper right", frameon=False, fontsize=8, ncol=2, bbox_to_anchor=(1, 1.13))
    a.grid(axis="x", visible=False)
    b.fill_between(km, 0, ag.throttle_pct / 100, color="#C9CACF", lw=0, step="mid", label="throttle")
    b.fill_between(km, 0, ag.brake_pct / 100, color=RED, lw=0, step="mid", label="brake")
    b.set_ylim(0, 1.05)
    b.set_yticks([0, 1])
    b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    b.set_ylabel("pedals")
    b.legend(loc="lower right", frameon=False, fontsize=7.6, ncol=2, bbox_to_anchor=(1, 0.98))
    b.set_xlim(0, D["TRACK_M"] / 1000)
    b.set_xlabel("distance from start/finish line, km")
    b.grid(False)
    fig.tight_layout(h_pad=0.4)
    return save(fig, "fig_telemetry.png")


def fig_lateral():
    fig, ax = plt.subplots(figsize=(6.6, 2.3))
    ax.axhspan(-1, 1, color=LIGHT, lw=0)
    for lim in (-3, 3):
        ax.axhline(lim, color=INK3, lw=0.9, ls=(0, (4, 3)))
    ax.plot(ag.progress_m / 1000, ag.lateral_error_m, color=RED, lw=1)
    ax.set_ylim(-3.6, 3.6)
    ax.set_yticks([-3, -1, 0, 1, 3])
    ax.set_xlim(0, D["TRACK_M"] / 1000)
    ax.set_ylabel("offset from line, m")
    ax.set_xlabel("distance from start/finish line, km")
    ax.grid(axis="x", visible=False)
    return save(fig, "fig_lateral.png")


def fig_vs_human():
    fig, (a, b) = plt.subplots(2, 1, figsize=(6.6, 3.6), sharex=True, gridspec_kw={"height_ratios": [1.2, 1]})
    km = D["GRID"] / 1000
    a.axhline(0, color=INK3, lw=0.9)
    a.plot(km, D["DELTA"], color=RED, lw=1.4)
    a.set_ylim(-0.5, 1.1)
    a.set_yticks([0, 0.5, 1.0])
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"+{v:.1f} s" if v > 0 else "0"))
    a.set_ylabel("agent behind by")
    a.text(1.45, 0.62, "losing on the straights", ha="center", fontsize=8.3, color=INK2)
    a.text(2.86, 0.98, "Lesmo 2", fontsize=8.3, color=INK2, va="center")
    a.text(4.02, -0.4, "Ascari", fontsize=8.3, color=INK2, va="center")
    a.text(km[-1], D["DELTA"][-1] + 0.12, f"+{D['GAP']:.2f} s", ha="right", fontsize=9, fontweight="semibold")
    a.grid(axis="x", visible=False)
    b.plot(km, D["H_V"], color=GRAY, lw=1.1, label="human")
    b.plot(km, D["A_V"], color=RED, lw=1.2, label="RL agent")
    b.set_ylim(0, 300)
    b.set_yticks([0, 100, 200])
    b.set_ylabel("speed, km/h")
    b.legend(loc="lower left", frameon=False, fontsize=8, ncol=2)
    b.set_xlim(0, D["TRACK_M"] / 1000)
    b.set_xlabel("distance from start/finish line, km")
    b.grid(axis="x", visible=False)
    fig.tight_layout(h_pad=0.6)
    return save(fig, "fig_vs_human.png")


def fig_sectors():
    rows = [(n, D["sector_gap"](s, e)) for s, e, n in D["SECTORS"]]
    fig, ax = plt.subplots(figsize=(6.0, 2.9))
    for i, (n, g) in enumerate(rows):
        ax.barh(i, g, color=RED if g > 0 else GRAY, height=0.6)
        ax.text(g + (0.012 if g > 0 else -0.012), i, f"{g:+.2f} s", va="center", ha="left" if g > 0 else "right",
                fontsize=8.3, color=INK)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([n for n, _ in rows], fontsize=8.8)
    ax.invert_yaxis()
    ax.axvline(0, color=INK3, lw=0.9)
    ax.set_xlim(-0.68, 0.6)
    ax.set_xlabel("time lost by the agent (+) or gained (−) in each section, s")
    ax.grid(axis="y", visible=False)
    return save(fig, "fig_sectors.png")


def fig_steering():
    def norm(x):
        x = np.asarray(x, float)
        lo, hi = np.percentile(x, [0.5, 99.5])
        return (x - np.median(x)) / (hi - lo) * 100
    fig, ax = plt.subplots(figsize=(6.6, 2.3))
    for df, col, color, lab, lw in [(hl, "steer_angle_raw", GRAY, "human", 1.3), (ag, "steering_feedback_raw", RED, "RL agent", 1.1)]:
        n = norm(df[col])
        m = (df.d > 100) & (df.d < 750)
        ax.plot(df.d[m] / 1000, n[m.values], color=color, lw=lw, label=lab)
    ax.axhline(0, color=INK3, lw=0.8)
    ax.set_ylim(-9.5, 9.5)
    ax.set_yticks([-8, -4, 0, 4, 8])
    ax.set_ylabel("steering, % of range")
    ax.set_xlabel("distance from start/finish line, km (main straight, 230 to 265 km/h)")
    ax.legend(loc="upper right", frameon=False, fontsize=8, ncol=2)
    ax.grid(axis="x", visible=False)
    return save(fig, "fig_steering.png")


ALL = [fig_track, fig_system, fig_learning, fig_laptimes, fig_telemetry, fig_lateral, fig_vs_human, fig_sectors,
       fig_steering]

if __name__ == "__main__":
    for f in ALL:
        print(f())
