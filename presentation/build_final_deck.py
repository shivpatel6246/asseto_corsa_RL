"""Build the ME597 final presentation: "Learning to Race Monza".

Reads the saved training runs in ../runs, plus the agent flying lap and the human laps recorded
on 2026-12-07 (presentation/data), and writes an editable PPTX (with speaker notes), the chart
PNGs, and a standalone speaker-notes file. No figure is typed in by hand.

    python presentation/build_final_deck.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
RUNS = REPO / "runs"
ASSETS = HERE / "assets_final"
ASSETS.mkdir(exist_ok=True)
OUT_PPTX = HERE / "Learning_to_Race_Monza_Final_Presentation.pptx"
OUT_NOTES = HERE / "Learning_to_Race_Monza_Speaker_Notes.md"

# ═══════════════════════════════════════════════════════════════ data
HZ = 25
CENTER_RUNS = ["20261007_204634_756768_sac", "20261007_211544_677044_sac", "20261007_213914_660844_sac"]
RACE_RUNS = ["20261130_210419_590035_sac", "20261130_210602_599351_sac", "20261202_183553_733710_sac",
             "20261205_000431_237165_sac", "20261205_132148_112254_sac", "20261206_235115_919263_sac"]
ABANDONED_RUN = "20261008_133251_701501_sac"   # racing-line warm start, 105k steps, no laps; not in curves
EVAL = RUNS / "20261205_000431_237165_sac/model/best_reward/eval"
FLYING = [RUNS / "20261205_000431_237165_sac/model/best_reward/eval_flying",
          RUNS / "20261205_000431_237165_sac/model/best_reward/eval_flying_track_limits",
          RUNS / "20261206_235115_919263_sac/model/final/eval_flying_track_limits"]
BASE = RUNS / "baseline_20261007_203629"


def load(runs):
    return pd.concat([pd.read_csv(RUNS / r / "summary.csv") for r in runs]).sort_values("step").reset_index(drop=True)


center, race = load(CENTER_RUNS), load(RACE_RUNS)
CENTER_END = int(center.step.max())                         # 298,626
center["h"] = center.step / HZ / 3600
race["h"] = (race.step + CENTER_END) / HZ / 3600            # racing line continues the same driver
for d in (center, race):
    d["lap_s"] = np.where(d.lap_completed == 1, d.progress_m / d.speed_mean, np.nan)  # distance / mean speed
abandoned_steps = int(pd.read_csv(RUNS / ABANDONED_RUN / "summary.csv").step.max())
TOTAL_STEPS = CENTER_END + int(race.step.max()) + abandoned_steps
TOTAL_H = TOTAL_STEPS / HZ / 3600
SWITCH_H = CENTER_END / HZ / 3600

ev = pd.read_json(EVAL / "metrics.json", typ="series")
tr = pd.read_csv(EVAL / "trace.csv")
base_m = pd.read_json(BASE / "metrics.json", typ="series")
base_tr = pd.read_csv(BASE / "trace.csv")
flying = [pd.read_json(p / "metrics.json", typ="series") for p in FLYING]

RL_S = float(ev.wall_time_s)                    # 119.81 s, standing start (trace speed at t=0 ≈ 0)
RL_EST_S = float(ev.progress_m / ev.speed_mean)  # same estimator used for training laps
LAP_M = float(ev.progress_m)
BASE_S = float(base_m.wall_time_s)
BASE_KMH = float(base_m.speed_mean * 3.6)

race_laps = race[race.lap_completed == 1]
center_laps = center[center.lap_completed == 1]
N_RACE_LAPS = len(race_laps)
N_RACE_CLEAN = int(race.success.sum())
FIRST_CENTER_LAP_H = float(center_laps.h.min())
FIRST_RACE_LAP_H = float(race_laps.h.min())
BEST_CENTER_LAP = float(center_laps.lap_s.min())
BEST_TRAIN_LAP = float(race_laps.lap_s.min())
EARLY_MED = float(race_laps[race_laps.h < race_laps.h.min() + 4].lap_s.median())
LATE_MED = float(race_laps[race_laps.h > 20].lap_s.median())
STEER_REV_RACE = float(race.steer_reversals_per_second.median())
FLYING_MAX_M = max(float(f.progress_m) for f in flying)
FLYING_MIN_M = min(float(f.progress_m) for f in flying)


def mmss(s, d=1):
    w = 2 if d == 0 else 3 + d
    return f"{int(s // 60)}:{s % 60:0{w}.{d}f}"


# corners: speed minima of the agent's flying lap, in Monza's fixed order of slow corners
def corner_marks():
    from scipy.signal import find_peaks
    v = ag.speed_kmh.values
    idx, _ = find_peaks(-v, prominence=30, distance=100)
    names = ["Rettifilo", "Roggia", "Lesmo 1", "Lesmo 2", "Ascari", "Parabolica"]
    assert len(idx) == len(names), len(idx)
    return [(ag.progress_m.iloc[i] / 1000, v[i], n) for i, n in zip(idx, names)]


# ── agent flying lap vs human laps (presentation/data, copied from the team's 2026-12-07 recordings) ──
DATA = HERE / "data"
AGENT_DIR = DATA / "agent_flying_lap_1m56s828"
HUMAN_DIR = DATA / "human_20261207_161205_342021"
am = pd.read_json(AGENT_DIR / "metrics.json", typ="series")
ag = pd.read_csv(AGENT_DIR / "lap_1m56s828.csv")
AG_S = float(am.lap_time_s)                                  # 116.83 s, flying lap, AC timestamps
_hum = pd.read_csv(HUMAN_DIR / "telemetry.csv")
TRACK_M = 5758.66064453125                                   # session.json track_length_m
_resets = np.where(np.diff(_hum.game_lap_time_s.values) < -5)[0] + 1   # AC lap clock resets = line crossings
HUMAN_LAPS = []                                              # (AC lap time, samples with >2 tyres out, start, end)
for i0, i1 in zip(_resets[:-1], _resets[1:]):
    t_ac = float(_hum.game_last_lap_time_s.iloc[i1 + 5])     # AC's own last-lap time, just after the crossing
    HUMAN_LAPS.append((t_ac, int((_hum.tyres_out.iloc[i0:i1] > 2).sum()), i0, i1))
_clean = sorted(l for l in HUMAN_LAPS if l[1] == 0)
HUMAN_S, _, _h0, _h1 = _clean[0]                             # best lap with no track-limit samples: 116.50 s
N_HUMAN_LAPS, N_HUMAN_CLEAN = len(HUMAN_LAPS), len(_clean)
hl = _hum.iloc[_h0:_h1].copy()
hl["d"], hl["t"] = hl.spline_position * TRACK_M, hl.game_lap_time_s
hl = hl.iloc[: int(np.argmax(hl.d.values)) + 1]              # drop samples after the line wraps to 0
ag["d"], ag["t"] = ag.progress_m / ag.progress_m.max() * TRACK_M, ag.lap_time_s
GRID = np.arange(0, TRACK_M, 5.0)


def on_grid(df, col):
    df = df.sort_values("d")
    df = df[df.d.diff().fillna(1) > 0]
    return np.interp(GRID, df.d, df[col])


DELTA = np.append(on_grid(ag, "t") - on_grid(hl, "t"), AG_S - HUMAN_S)[1:]   # agent − human, s (+ = agent behind)
GAP = AG_S - HUMAN_S
A_V, H_V = on_grid(ag, "speed_kmh"), on_grid(hl, "speed_kmh")
A_THR, H_THR = on_grid(ag, "throttle_pct") / 100, on_grid(hl, "throttle")
H_FLAT = H_THR > 0.95                                         # where the human is flat out
_dd = np.diff(np.append(0.0, DELTA))
LOST_FLAT, GAINED_CORNERS = float(_dd[H_FLAT].sum()), float(-_dd[~H_FLAT].sum())
FLAT_SHARE = float(H_FLAT.mean() * 100)
AG_FULL_IN_FLAT = float((A_THR[H_FLAT] > 0.95).mean() * 100)
AG_VMAX, H_VMAX = float(ag.speed_kmh.max()), float(hl.speed_kmh.max())


def _revs_per_s(x, mask):
    """Steering direction changes per second; a step counts if it exceeds 0.25% of that driver's steering range
    (agent and human steering are logged in different units, so the threshold is scale-free)."""
    x = np.asarray(x, float)
    thr = 0.0025 * (np.percentile(x, 99.5) - np.percentile(x, 0.5))
    d = np.diff(x[mask])
    d = d[np.abs(d) > thr]
    s = np.sign(d)
    return float((s[1:] != s[:-1]).sum()) / (mask.sum() * 0.0457)   # median sample period, both logs


A_REV = _revs_per_s(ag.steering_feedback_raw, (ag.speed_kmh > 200).values)
H_REV = _revs_per_s(hl.steer_angle_raw, (hl.speed_kmh > 200).values)
A_OVL = float(((ag.throttle_pct > 10) & (ag.brake_pct > 10)).mean() * 100)
H_OVL = float(((hl.throttle > .1) & (hl.brake > .1)).mean() * 100)
SECTORS = [(0, 600, "Start straight"), (600, 1250, "Rettifilo"), (1250, 1900, "Curva Grande"), (1900, 2300, "Roggia"),
           (2300, 3050, "Lesmos"), (3050, 3700, "Serraglio"), (3700, 4250, "Ascari"), (4250, 4800, "Back straight"),
           (4800, 5760, "Parabolica")]


def sector_gap(s, e):
    i, j = s // 5, min(e // 5, len(DELTA)) - 1
    return float(DELTA[j] - (DELTA[i - 1] if i else 0.0))


def sector_vmin(s, e):
    i, j = s // 5, min(e // 5, len(GRID))
    return float(A_V[i:j].min()), float(H_V[i:j].min())


ASCARI_GAIN = -sector_gap(3700, 4250)
ASCARI_VMIN = sector_vmin(3700, 4250)
LESMO_VMIN = sector_vmin(2600, 3050)
CORNERS = corner_marks()
WITHIN_1M = float((ag.lateral_error_m.abs() < 1).mean() * 100)

# ═══════════════════════════════════════════════════════════════ style
BG = "#0E0E10"
INK = "#F2F2F3"
INK2 = "#A3A3AB"      # secondary text
INK3 = "#6E6E77"      # tertiary text
LINE = "#2A2A30"      # hairlines
RED = "#D4202F"
RED_SOFT = "#3A1216"
GRAY = "#7A7C84"

DFONTS = Path("/Applications/Microsoft PowerPoint.app/Contents/Resources/DFonts")
for f in DFONTS.glob("Aptos*.ttf"):
    fm.fontManager.addfont(str(f))
plt.rcParams.update({
    "font.family": "Aptos", "font.size": 13, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": LINE, "xtick.color": INK3, "ytick.color": INK3, "axes.facecolor": "none",
    "figure.facecolor": "none", "savefig.facecolor": "none", "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "axes.grid": True, "grid.color": "#1E1E23",
    "grid.linewidth": 0.8, "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0,
    "xtick.major.pad": 6, "ytick.major.pad": 6,
})
SPEED_CMAP = LinearSegmentedColormap.from_list("speed", ["#4A0D14", "#A3161F", RED, "#F07A82", "#FFE3E5"])


def save(fig, name):
    p = ASSETS / name
    fig.savefig(p, dpi=220, transparent=True, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return p


def label(ax, x, y, s, color=INK2, size=11.5, **kw):
    ax.text(x, y, s, color=color, fontsize=size, **kw)


# ═══════════════════════════════════════════════════════════════ charts
def chart_track_speed():
    x, y, v = ag.track_x_m.values, ag.track_y_m.values, ag.speed_kmh.values
    pts = np.array([x, y]).T.reshape(-1, 1, 2)
    seg = np.concatenate([pts[:-1], pts[1:]], axis=1)
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.grid(False)
    lc = LineCollection(seg, cmap=SPEED_CMAP, norm=plt.Normalize(50, 270), linewidth=4.2, capstyle="round")
    lc.set_array(v[:-1])
    ax.add_collection(lc)
    ax.set_xlim(x.min() - 40, x.max() + 40)
    ax.set_ylim(y.min() - 40, y.max() + 40)
    ax.set_aspect("equal")
    ax.axis("off")
    cax = fig.add_axes([0.58, 0.06, 0.32, 0.025])
    cb = fig.colorbar(lc, cax=cax, orientation="horizontal", ticks=[60, 160, 260])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=10, colors=INK3, length=0)
    cb.ax.set_title("speed, km/h", fontsize=10, color=INK3, loc="left", pad=4)
    return save(fig, "track_speed.png")


def chart_learning():
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3), sharex=True)
    W = 100
    specs = [("Attempts that finish a lap", "lap_completed", 100, [0, 20, 40, 60]),
             ("Average distance per attempt (share of a lap)", None, 100, [0, 25, 50, 75, 100])]
    for ax, (title, col, scale, yt) in zip(axes, specs):
        for d, color, length in [(center, GRAY, 5786.6), (race, RED, LAP_M)]:
            series = d[col] * 100 if col else d.progress_m.clip(lower=0) / length * 100
            roll = series.rolling(W, min_periods=W // 2).mean()
            ax.plot(d.h, roll, color=color, lw=2)
        ax.axvspan(0, SWITCH_H, color="#17171B", zorder=0, lw=0)
        ax.set_xlim(0, 37.5)
        ax.set_ylim(0, yt[-1] * 1.08)
        ax.set_yticks(yt)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
        ax.set_xticks([0, 10, 20, 30])
        ax.set_xlabel("hours of driving experience")
        ax.set_title(title, loc="left", fontsize=14, color=INK, pad=12, fontweight="semibold")
        ax.grid(axis="x", visible=False)
    a0, a1 = axes
    end = race.lap_completed.rolling(W).mean().iloc[-1] * 100
    label(a0, 37.4, end + 3, f"{end:.0f}%", ha="right", color=INK, size=12.5, fontweight="semibold")
    endp = (race.progress_m.clip(lower=0) / LAP_M * 100).rolling(W).mean().iloc[-1]
    label(a1, 37.4, endp + 5, f"{endp:.0f}%", ha="right", color=INK, size=12.5, fontweight="semibold")
    fig.tight_layout(w_pad=4)
    return save(fig, "learning_curves.png"), end, endp


def chart_laptimes():
    fig, ax = plt.subplots(figsize=(12.2, 4.0))
    ax.scatter(center_laps.h, center_laps.lap_s, s=26, color=GRAY, alpha=.9, lw=0, label="centreline phase")
    ax.scatter(race_laps.h, race_laps.lap_s, s=16, color=RED, alpha=.55, lw=0, label="racing-line phase")
    med = race_laps.set_index("h").lap_s.rolling(60, min_periods=20).median()
    ax.plot(med.index, med.values, color=INK, lw=1.6)
    label(ax, med.index[-1] + 0.3, med.values[-1] - 4.2, "rolling median", ha="right", va="top", color=INK, size=11)
    label(ax, FIRST_CENTER_LAP_H + 0.6, 186, "first lap", va="center", color=INK3, size=10.5)
    ax.set_xlim(0, 37.5)
    ax.set_ylim(110, 195)
    ax.set_yticks([120, 140, 160, 180])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: mmss(v, 0)))
    ax.set_xticks([0, 10, 20, 30])
    ax.set_xlabel("hours of driving experience")
    ax.set_ylabel("lap time (lower is faster)")
    ax.grid(axis="x", visible=False)
    leg = ax.legend(loc="upper right", bbox_to_anchor=(1, 0.86), frameon=False, fontsize=11, labelcolor=INK2,
                    handletextpad=0.3, markerscale=1.4)
    for h in leg.legend_handles:
        h.set_alpha(1)
    return save(fig, "lap_times_training.png")


def chart_telemetry():
    fig, (a, b) = plt.subplots(2, 1, figsize=(12.2, 4.0), sharex=True, gridspec_kw={"height_ratios": [3.2, 1]})
    km = ag.progress_m / 1000
    a.plot(km, ag.speed_kmh, color=RED, lw=2)
    for x, v, n in CORNERS:
        label(a, x, v - 9, n, ha="center", va="top", color=INK2, size=10.5)
    a.set_ylim(0, 290)
    a.set_yticks([0, 100, 200])
    a.set_ylabel("speed, km/h")
    a.grid(axis="x", visible=False)
    b.fill_between(km, 0, ag.throttle_pct / 100, color="#3B3C42", lw=0, step="mid")
    b.fill_between(km, 0, ag.brake_pct / 100, color=RED, lw=0, step="mid")
    b.set_ylim(0, 1.05)
    b.set_yticks([])
    b.set_ylabel("pedals", labelpad=26)
    label(b, 5.76, 1.12, "throttle", ha="right", va="bottom", color=INK3, size=10)
    label(b, 5.2, 1.12, "brake", ha="right", va="bottom", color=RED, size=10)
    b.set_xlim(0, TRACK_M / 1000)
    b.set_xlabel("distance from start, km")
    b.grid(False)
    fig.tight_layout(h_pad=0.6)
    return save(fig, "telemetry.png")


def chart_vs_human():
    fig, (a, b) = plt.subplots(2, 1, figsize=(8.0, 3.8), sharex=True, gridspec_kw={"height_ratios": [1.25, 1]})
    km = GRID / 1000
    a.axhline(0, color=INK3, lw=1)
    a.plot(km, DELTA, color=RED, lw=1.8)
    a.set_ylim(-0.5, 1.1)
    a.set_yticks([0, 0.5, 1.0])
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"+{v:.1f} s" if v > 0 else "0"))
    a.set_ylabel("agent behind by")
    a.grid(axis="x", visible=False)
    label(a, 1.45, 0.62, "losing on the straights", ha="center", va="center", color=INK2, size=10.5)
    label(a, 2.86, 0.98, "Lesmo 2", ha="left", va="center", color=INK2, size=10.5)
    label(a, 4.02, -0.4, "Ascari", ha="left", va="center", color=INK2, size=10.5)
    label(a, km[-1], DELTA[-1] + 0.12, f"+{GAP:.1f} s", ha="right", va="bottom", color=INK, size=12, fontweight="semibold")
    b.plot(km, H_V, color=GRAY, lw=1.4)
    b.plot(km, A_V, color=RED, lw=1.6)
    b.set_ylim(0, 300)
    b.set_yticks([0, 100, 200])
    b.set_ylabel("speed, km/h")
    label(b, 0.05, 25, "human", color=INK2, size=10.5)
    label(b, 0.55, 25, "agent", color=RED, size=10.5)
    b.set_xlim(0, TRACK_M / 1000)
    b.set_xlabel("distance from start, km")
    b.grid(axis="x", visible=False)
    fig.tight_layout(h_pad=0.8)
    return save(fig, "vs_human.png")


def chart_lateral():
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    km = ag.progress_m / 1000
    ax.axhspan(-1, 1, color="#1A1A1F", lw=0)
    for lim in (-3, 3):
        ax.axhline(lim, color=INK3, lw=1, ls=(0, (4, 4)))
    ax.plot(km, ag.lateral_error_m, color=RED, lw=1.5)
    ax.set_ylim(-3.6, 3.6)
    ax.set_yticks([-3, -1, 0, 1, 3])
    ax.set_xlim(0, TRACK_M / 1000)
    ax.set_ylabel("distance from racing line, m")
    ax.set_xlabel("distance from start, km")
    ax.grid(axis="x", visible=False)
    return save(fig, "lateral_error.png")


# ═══════════════════════════════════════════════════════════════ pptx helpers
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
prs.core_properties.title = "Learning to Race Monza with Deep Reinforcement Learning"
prs.core_properties.author = "Seb, Shiv, Matt"
BLANK = prs.slide_layouts[6]
N_MAIN = 9
NOTES: list[str] = []
SPOKEN: list[int] = []   # words in each main slide's script
L, R = 0.75, 12.583          # content margins (inches)
W = R - L


def rgb(h):
    return RGBColor.from_string(h.lstrip("#"))


def text(sl, x, y, w, h, runs, size=16, color=INK, font="Aptos", bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, line=None, after=0, tracking=None):
    """runs: str | list of paragraphs, each a list of (text, color, font, size) tuples."""
    tb = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = [[(runs, color, font, size)]] if isinstance(runs, str) else runs
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if line:
            p.line_spacing = line
        p.space_after = Pt(after)
        for t, c, f, s in para:
            r = p.add_run()
            r.text = t
            r.font.name, r.font.size, r.font.bold = f, Pt(s), bold
            r.font.color.rgb = rgb(c)
            if tracking:
                r.font._element.set("spc", str(tracking))
    return tb


def hline(sl, x, y, w, color=LINE, weight=0.75):
    c = sl.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x), Inches(y), Inches(x + w), Inches(y))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(weight)
    return c


def vline(sl, x, y, h, color=LINE, weight=0.75):
    c = sl.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x), Inches(y), Inches(x), Inches(y + h))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(weight)
    return c


def box(sl, x, y, w, h, fill, shape=MSO_SHAPE.RECTANGLE):
    s = sl.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    s.line.fill.background()
    s.shadow.inherit = False
    return s


def arrow(sl, x1, y1, x2, y2, color=INK3, weight=1.0):
    c = sl.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(weight)
    ln = c.line._get_or_add_ln()
    ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "sm", "len": "sm"}))


def pic(sl, path, x, y, w=None, h=None):
    return sl.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)


def slide(num, section, title, appendix=False):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(BG)
    if title:
        text(s, L, 0.55, 8, 0.3, section.upper(), 10.5, RED, "Aptos SemiBold", tracking=200)
        text(s, L, 0.85, W, 0.9, title, 28, INK, "Aptos SemiBold", line=1.0)
    hline(s, L, 6.92, W)
    text(s, L, 7.02, 8, 0.25, "Learning to Race Monza  ·  ME597 Final Project", 9.5, INK3)
    text(s, R - 1.5, 7.02, 1.5, 0.25, "Backup" if appendix else f"{num:02d}", 9.5, INK3, align=PP_ALIGN.RIGHT)
    return s


def notes(s, num, title, speaker, script, cues, source):
    if isinstance(num, int):
        SPOKEN.append(len(script.split()))
    s.notes_slide.notes_text_frame.text = (f"SPEAKER: {speaker}  (~{len(script.split()) / 140:.1f} min)\nCUES: {cues}\n\n{script}\n\n"
                                           f"[Source] {source}")
    NOTES.append(f"## {num}. {title}\n**Speaker:** {speaker}  ·  **Cues:** {cues}\n\n{script}\n\n"
                 f"<sub>Source: {source}</sub>\n")


def metric(s, x, y, w, value, caption, color=INK, size=34, cap_size=12):
    text(s, x, y, w, 0.62, value, size, color, "Aptos Light")
    text(s, x, y + 0.66, w, 0.6, caption, cap_size, INK2, line=1.05)


def bullet_rows(s, x, y, w, rows, gap=0.78, head=16, body=12.5, num=False):
    for i, (h, b) in enumerate(rows):
        yy = y + i * gap
        hline(s, x, yy, w)
        if num:
            text(s, x, yy + 0.14, 0.5, 0.4, f"{i + 1:02d}", 11, RED, "Aptos SemiBold")
        off = 0.55 if num else 0
        text(s, x + off, yy + 0.12, w - off, 0.35, h, head, INK, "Aptos SemiBold")
        if b:
            text(s, x + off, yy + 0.43, w - off, 0.35, b, body, INK2)


# ═══════════════════════════════════════════════════════════════ build
def build():
    track_png = chart_track_speed()
    learn_png, end_complete, end_dist = chart_learning()
    laps_png, tele_png, vs_png, lat_png = chart_laptimes(), chart_telemetry(), chart_vs_human(), chart_lateral()
    target_kmh = 60  # configs/monza.yml baseline.target_speed_kmh

    # 1 ─ Title ─────────────────────────────────────────────────────────────────
    s = slide(1, "", None)
    text(s, L, 1.35, 6, 0.3, "ME597  ·  FINAL PROJECT  ·  DECEMBER 2026", 10.5, RED, "Aptos SemiBold", tracking=200)
    text(s, L, 1.85, 6.4, 2.3, [[("Learning to race", INK, "Aptos Light", 50)], [("Monza", INK, "Aptos SemiBold", 50)]],
         line=0.95)
    text(s, L, 3.9, 5.6, 0.9, "Deep reinforcement learning for autonomous lap driving in Assetto Corsa", 17, INK2, line=1.1)
    hline(s, L, 5.25, 1.2, RED, 1.5)
    text(s, L, 5.45, 5.5, 0.35, "Seb   ·   Shiv   ·   Matt", 15, INK, "Aptos SemiBold")
    pic(s, track_png, 6.55, 1.25, w=6.1)
    text(s, 6.75, 5.3, 3.3, 0.3, "Our agent's flying lap, coloured by speed", 10.5, INK3)
    notes(s, 1, "Title", "Seb",
          "Good morning, everyone. We're Seb, Shiv and Matt. Our question: can a computer teach itself to drive a race car "
          "fast, with nobody showing it how? On the right is a real lap of Monza driven entirely by our reinforcement-"
          "learning agent in Assetto Corsa, coloured by speed. I'll set up the problem and the system, Shiv will explain "
          "how the agent learns, and Matt will show how good it got, lap for lap against one of us.",
          "Simple question / point at the lap / who covers what",
          f"Track and colours: {AGENT_DIR.relative_to(REPO)}/lap_1m56s828.csv (track_x_m, track_y_m, speed_kmh).")

    # 2 ─ Problem ───────────────────────────────────────────────────────────────
    s = slide(2, "The problem", "Drive a GT3 car around Monza: fast, precise and with no human help")
    for i, (v, c) in enumerate([(f"{LAP_M / 1000:.2f} km", "lap of Monza along the\nracing line"),
                                ("3", "continuous controls:\nsteering, throttle and brake"),
                                ("25 Hz", "decisions per second, in real\ntime; the sim can't be sped up")]):
        metric(s, L + i * 2.75, 2.15, 2.5, v, c, size=38)
    text(s, L, 4.15, 8, 0.3, "SUCCESS CRITERIA", 10.5, INK3, "Aptos SemiBold", tracking=200)
    bullet_rows(s, L, 4.55, 7.6, [("Complete a full lap from a reset", None),
                                  ("Track the racing line: RMS error < 1 m, maximum < 3 m", None),
                                  ("Zero off-track events", None)], gap=0.6, num=True)
    vline(s, 9.15, 2.15, 4.25)
    text(s, 9.55, 2.15, 3.0, 0.3, "HUMAN BENCHMARK", 10.5, INK3, "Aptos SemiBold", tracking=200)
    text(s, 9.55, 2.6, 3.0, 1.0, mmss(HUMAN_S), 54, INK, "Aptos Light")
    text(s, 9.55, 3.65, 3.0, 1.2, f"A teammate's best clean lap of {N_HUMAN_LAPS}, timed by Assetto Corsa.",
         12.5, INK2, line=1.1)
    text(s, 9.55, 4.9, 3.0, 0.4, "BMW Z4 GT3", 16, INK, "Aptos SemiBold")
    text(s, 9.55, 5.3, 3.0, 0.6, "Same car and track for agent and human", 12.5, INK2)
    notes(s, 2, "The problem", "Seb",
          "Monza is about five and three-quarter kilometres of long straights broken up by chicanes. The agent drives a "
          "BMW Z4 GT3 with three continuous inputs, steering, throttle and brake, deciding twenty-five times a second in "
          "real time, so an hour of training is an hour of driving. We set three success criteria: finish a lap, track the "
          "racing line within one metre RMS and three metres at worst, and never leave the track. Our benchmark is one of "
          f"us. A teammate drove {N_HUMAN_LAPS} timed laps in the same car, and the best one inside the track limits was "
          f"{mmss(HUMAN_S)}. Keep that number in mind.",
          f"Monza / 3 controls at 25 Hz / three criteria / benchmark {mmss(HUMAN_S)}",
          "Lap length: data/monza-racing_line.csv; 25 Hz and 3 actions: configs/monza.yml; criteria: src/acrl_indy/metrics.py. "
          f"Human: {HUMAN_DIR.relative_to(REPO)}/telemetry.csv; lap times = AC game_last_lap_time_s at each line crossing; "
          f"clean = no samples with more than two tyres out ({N_HUMAN_CLEAN} of {N_HUMAN_LAPS} laps). An earlier "
          "team-reported 1:58.6 is superseded by this recording.")

    # 3 ─ Why ML ────────────────────────────────────────────────────────────────
    s = slide(3, "Why machine learning",
              "Classical control finishes the lap; racing fast needs more")
    text(s, L, 2.1, 5, 0.3, "OUR CLASSICAL BASELINE", 10.5, INK3, "Aptos SemiBold", tracking=200)
    text(s, L, 2.45, 5.5, 0.4, f"Pure-pursuit steering + PI speed control, {target_kmh} km/h target", 15, INK2)
    metric(s, L, 3.05, 2.6, mmss(BASE_S), "measured lap time", size=40)
    metric(s, L + 2.7, 3.05, 2.6, f"{BASE_KMH:.0f} km/h", "average speed", size=40)
    metric(s, L, 4.5, 2.6, f"{base_m.lap_lat_rms:.2f} m", "RMS tracking error", size=40)
    metric(s, L + 2.7, 4.5, 2.6, f"{int(base_m.oot_events)}", "off-track events", size=40)
    vline(s, 6.55, 2.1, 4.3)
    text(s, 7.0, 2.1, 5.5, 0.3, "WHY LEARN INSTEAD", 10.5, INK3, "Aptos SemiBold", tracking=200)
    bullet_rows(s, 7.0, 2.55, 5.55, [
        ("Decisions are coupled over time", "Where you brake sets corner entry, exit speed and the next straight."),
        ("Dynamics change with speed", "The right steering input depends on how fast the car is going."),
        ("Rules would need per-corner tuning", "A learned policy can adapt from experience instead."),
    ], gap=0.95)
    text(s, 7.0, 5.5, 5.55, 0.8, [[("→  ", RED, "Aptos SemiBold", 17), ("Learn the driving policy from experience "
                                                                       "with reinforcement learning.", INK, "Aptos SemiBold", 17)]],
         line=1.1)
    notes(s, 3, "Why machine learning", "Seb",
          "Why machine learning? We built the classical approach first: pure-pursuit steering with a PI speed loop and a "
          f"{target_kmh} km/h target. It finished a lap in {mmss(BASE_S)} with {base_m.lap_lat_rms:.2f} metres RMS error and "
          "no off-track events, which proved our sensors and controls were wired correctly. But racing fast is a different "
          "problem. Where you brake sets your corner entry, your exit speed and the whole next straight, and the right "
          "input changes with speed. Writing rules for that means tuning every corner by hand. So instead, we let the car "
          "learn from experience.",
          "Built classical first / measured: worked, deliberately slow / coupled decisions / so: RL",
          f"{BASE.relative_to(REPO)}/metrics.json: wall_time_s 361.45, speed_mean 16.02 m/s, lap_lat_rms 0.253, "
          "oot_events 0 (also docs/RESULTS.md). Target speed: configs/monza.yml baseline.target_speed_kmh = 60.")

    # 4 ─ System + data ─────────────────────────────────────────────────────────
    s = slide(4, "System and data", "A closed loop in which the agent generates all of its own data")
    nodes = [("Assetto Corsa", "vehicle physics", False), ("Telemetry plugin", "car state at 25 Hz", False),
             ("Gym environment", "125-value observation", False), ("Reward wrapper", "racing line, smoothing", True),
             ("SAC agent", "neural-network policy", True), ("Virtual joystick", "steer, throttle, brake", False)]
    nw, ng, ny = 1.75, 0.233, 2.3
    for i, (h, b, ours) in enumerate(nodes):
        x = L + i * (nw + ng)
        hline(s, x, ny, nw, RED if ours else INK3, 2 if ours else 1)
        text(s, x, ny + 0.15, nw, 0.35, h, 14.5, INK, "Aptos SemiBold")
        text(s, x, ny + 0.5, nw, 0.35, b, 11.5, INK2)
        if i < len(nodes) - 1:
            arrow(s, x + nw + 0.03, ny + 0.32, x + nw + ng - 0.03, ny + 0.32)
    text(s, L, 3.35, W, 0.3, "←  actions return to the simulator 25 times a second, closing the loop", 11.5, INK3)
    box(s, L, 3.85, 0.22, 0.04, RED)
    text(s, L + 0.32, 3.75, 5, 0.3, "built by our team", 11, INK2)
    box(s, L + 2.2, 3.85, 0.22, 0.04, INK3)
    text(s, L + 2.52, 3.75, 5, 0.3, "open-source foundation (assetto_corsa_gym), integrated and extended", 11, INK2)
    hline(s, L, 4.55, W)
    for i, (v, c) in enumerate([(f"{TOTAL_STEPS / 1e6:.1f} M", "driving decisions, all self-generated"),
                                (f"{TOTAL_H:.0f} h", "of driving experience (at 25 Hz)"),
                                ("0", "human-labelled examples or demonstrations")]):
        metric(s, L + i * 4.0, 4.85, 3.6, v, c, color=RED if i == 2 else INK, size=40)
    notes(s, 4, "System and data", "Seb",
          "Here's what we built. Assetto Corsa runs the physics. A telemetry plugin streams the car's state into a Gym "
          "environment as 125 numbers. The stages marked red are ours: the reward wrapper, the racing-line target and "
          "steering smoothing, and the Soft Actor-Critic agent with checkpointing and evaluation tools. Commands go back "
          "through a virtual joystick, 25 times a second. And the data? There's no dataset. Every sample was generated by "
          f"the agent driving: {TOTAL_STEPS / 1e6:.1f} million decisions, about {TOTAL_H:.0f} hours behind the wheel. Shiv?",
          "Left to right / red = ours / no dataset / 38 hours → hand to Shiv",
          f"Steps from runs/*/summary.csv: centreline runs to {CENTER_END:,}, racing-line chain to {int(race.step.max()):,}, "
          f"abandoned branch {abandoned_steps:,}; hours = steps / 25. 125 observations: docs/RESULTS.md.")

    # 5 ─ Learning approach (formulation + reward + SAC) ─────────────────────────
    s = slide(5, "Learning approach", "Model-free reinforcement learning with Soft Actor-Critic")
    text(s, L, 1.95, W, 0.7, [[("reward  =  ", INK2, "Aptos Light", 26), ("Δprogress", RED, "Aptos SemiBold", 26),
                               ("  −  0.1 · error²  −  10 · Δsteer²  −  rate & jerk terms", INK2, "Aptos Light", 26)]])
    cols = [("State", "125 values", "Speed, heading and position relative to the racing line, upcoming curvature"),
            ("Action", "3 continuous", "Steering, throttle and brake, applied as rate-limited changes"),
            ("Reward", "per step", "Metres gained along the racing line, so speed is learned, never commanded"),
            ("Episode end", "safety", "More than 4 m off the line, off track, or too slow")]
    cw = W / 4
    for i, (h, v, b) in enumerate(cols):
        x = L + i * cw
        hline(s, x, 2.95, cw - 0.3, RED if i == 2 else INK3, 1.5 if i == 2 else 1)
        text(s, x, 3.1, cw - 0.3, 0.4, h, 17, INK, "Aptos SemiBold")
        text(s, x, 3.5, cw - 0.3, 0.35, v, 12, RED, "Aptos SemiBold")
        text(s, x, 3.85, cw - 0.4, 1.0, b, 12, INK2, line=1.1)
    hline(s, L, 5.0, W)
    text(s, L, 5.2, 3, 0.3, "SOFT ACTOR-CRITIC", 10.5, INK3, "Aptos SemiBold", tracking=200)
    sac = [("Actor", "the driver: maps state to controls"), ("Twin critics", "estimate future reward"),
           ("Replay memory", "200k past transitions reused"), ("Entropy bonus", "keeps the policy exploring")]
    for i, (h, b) in enumerate(sac):
        x = L + i * cw
        text(s, x, 5.6, cw - 0.3, 0.35, h, 14.5, INK, "Aptos SemiBold")
        text(s, x, 5.95, cw - 0.4, 0.5, b, 12, INK2)
    notes(s, 5, "Learning approach", "Shiv",
          "Thanks, Seb. So how does a car teach itself to drive? Through trial and error, which is reinforcement learning. "
          "Twenty-five times a second, the agent looks at 125 numbers describing the car, picks a steering, throttle and "
          "brake input, and gets a score: mostly, how many metres it moved along the racing line. Drive faster, score more. "
          "We never told it to be fast; it figured that out. We take points off for drifting from the line and for "
          "twitchy steering. The learning algorithm is Soft Actor-Critic. Think of a driver and a coach. The actor is the "
          "driver: it chooses the inputs. The critics are the coach: they predict how much score each move will earn over "
          "the next few seconds, and the driver keeps shifting toward the moves the coach rates highly. Every moment of "
          "driving goes into a memory of the last 200,000, which it replays to learn from, so each hour of real-time "
          "driving goes further. And the 'soft' part is a bonus for staying a little unpredictable, so it keeps trying "
          "new things instead of settling on the first thing that works.",
          "Trial and error / score = metres / never told to be fast / driver + coach / replay memory / soft = keep exploring",
          "Weights: configs/indy.yml (w_progress 1.0, w_lat 0.1, 4 m termination) and configs/monza.yml (w_dsteer 10, "
          "memory_size 200,000); SAC settings in config.yml (gamma 0.992, so rewards ~125 steps ≈ 5 s ahead still count; entropy_lr set, so exploration is auto-tuned). Steering reversals: 12.2/s measured on one 48 s early telemetry trace (SETUP_LOG "
          f"2026-10-08); {STEER_REV_RACE:.1f}/s = median steer_reversals_per_second over racing-line training (summary.csv).")

    # 6 ─ Learning curves ───────────────────────────────────────────────────────
    s = slide(6, "Training progress", "Lap completion climbed fast, then plateaued at 30–40%")
    pic(s, learn_png, L - 0.05, 1.9, w=W + 0.1)
    text(s, L, 6.3, W, 0.5,
         f"Rolling average over 100 training attempts, with exploration on.  Grey: centreline curriculum (first "
         f"{SWITCH_H:.1f} h).  Red: racing line, warm-started from the centreline driver.", 10.5, INK3, line=1.1)
    notes(s, 6, "Training progress", "Shiv",
          "Here's training, straight from the logs. The x-axis is hours of driving. Left: the share of attempts that "
          "finished a lap. Right: how far an average attempt got. We used a curriculum. For the first "
          f"{SWITCH_H:.1f} hours, in grey, it learned to follow the centre of the road, finishing its first lap after "
          f"{FIRST_CENTER_LAP_H:.1f} hours. Then we switched to the racing line, starting from that driver. In red it climbs "
          f"steeply, then plateaus at 30 to 40 percent, ending at {end_complete:.0f}. These attempts have exploration noise "
          "switched on, so Matt will now show the policy with exploration off.",
          "Axes first / curriculum / steep climb / honest plateau",
          f"summary.csv for {', '.join(CENTER_RUNS)} and racing-line chain {RACE_RUNS[0]} … {RACE_RUNS[-1]}; "
          f"warm start confirmed in {RACE_RUNS[0]}/log.log; abandoned branch {ABANDONED_RUN} excluded.")

    # 7 ─ Evaluation lap ────────────────────────────────────────────────────────
    s = slide(7, "Evaluation lap", f"Exploration off: a {mmss(AG_S)} flying lap that meets all three criteria")
    pic(s, tele_png, L - 0.05, 1.6, w=W + 0.1)
    vals = [(mmss(AG_S), "flying lap, AC clock", RED), (f"{AG_VMAX:.0f} km/h", "top speed", INK),
            (f"{am.lap_lat_rms:.2f} m", "RMS error (target < 1 m)", INK),
            (f"{am.lap_lat_max:.2f} m", "max error (limit 3 m)", INK), (f"{int(am.oot_events)}", "off-track events", INK)]
    hline(s, L, 5.6, W)
    for i, (v, c, col) in enumerate(vals):
        metric(s, L + i * (W / 5), 5.72, W / 5 - 0.2, v, c, col, size=26, cap_size=11)
    notes(s, 7, "Evaluation lap", "Matt",
          "Thanks, Shiv. With exploration off, the saved policy drove a flying lap, timed by the simulator's own clock: "
          f"{mmss(AG_S)}. The red line is speed. It reaches {AG_VMAX:.0f} km/h on the straights and slows to about "
          f"{CORNERS[0][1]:.0f} for the first chicane, and the pedal trace below shows where it brakes. Nobody gave it those "
          "braking points; they came from the reward alone. It also stayed precise: "
          f"{am.lap_lat_rms:.2f} metres RMS from the line, {am.lap_lat_max:.2f} at worst, just inside our three-metre limit, "
          "and no off-track events. All three criteria met.",
          f"Exploration off / flying lap {mmss(AG_S)} / braking from reward alone / three criteria met",
          f"{AGENT_DIR.relative_to(REPO)}/metrics.json (lap_time_s {AG_S:.3f}, timing_mode flying, timing_source "
          f"{am.timing_source}, lap_valid true) and lap_1m56s828.csv. Checkpoint: {RACE_RUNS[3]}/model/best_reward. "
          "Corner labels: the six speed minima of this lap, in Monza's order.")

    # 8 ─ vs human ──────────────────────────────────────────────────────────────
    s = slide(8, "Benchmark", f"{GAP:.1f} s behind our human: slower on the straights, faster in the corners")
    metric(s, L, 1.9, 2.6, mmss(HUMAN_S), "human, best clean lap", INK, 36)
    metric(s, L + 2.75, 1.9, 2.6, mmss(AG_S), "RL agent, flying lap", RED, 36)
    metric(s, L + 5.5, 1.9, 2.6, f"+{GAP:.1f} s", f"gap  (+{GAP / HUMAN_S * 100:.1f}%)", INK, 36)
    hline(s, L, 3.3, W)
    pic(s, vs_png, L - 0.05, 3.42, w=7.25)
    vline(s, 8.2, 3.5, 3.15)
    rows = [("Not flat out on the straights", f"Full throttle on {AG_FULL_IN_FLAT:.0f}% of the distance where the human "
                                              f"is; top speed {AG_VMAX:.0f} vs {H_VMAX:.0f} km/h."),
            ("Jerky steering", f"{A_REV:.1f} corrections a second above 200 km/h; human {H_REV:.1f}."),
            ("Both pedals at once", f"{A_OVL:.0f}% of the lap; human {H_OVL:.0f}%."),
            ("Where it wins", f"More corner speed: −{ASCARI_GAIN:.1f} s at Ascari ({ASCARI_VMIN[0]:.0f} vs "
                              f"{ASCARI_VMIN[1]:.0f} km/h).")]
    for i, (h, b_) in enumerate(rows):
        y = 3.45 + i * 0.8
        text(s, 8.5, y, 4.1, 0.3, h, 14, RED if i == 3 else INK, "Aptos SemiBold")
        text(s, 8.5, y + 0.3, 4.1, 0.5, b_, 11, INK2, line=1.05)
    notes(s, 8, "Benchmark", "Matt",
          f"Now the head-to-head. Our teammate's best clean lap was {mmss(HUMAN_S)}; the agent's was {mmss(AG_S)}, just "
          f"{GAP:.1f} seconds slower. We recorded both laps, so we can line them up metre by metre. The top line is how far "
          f"behind the agent is. It loses time on the straights: where our driver is flat out it loses {LOST_FLAT:.1f} "
          f"seconds, because it's at full throttle only {AG_FULL_IN_FLAT:.0f} percent of that distance and tops out "
          f"{H_VMAX - AG_VMAX:.0f} km/h lower. Its steering is jerky, about {A_REV:.0f} corrections a second at speed where our "
          f"driver makes almost none, and it presses both pedals {A_OVL / H_OVL:.0f} times as often. Those are the likely "
          f"reasons it won't commit. But it wins {GAINED_CORNERS:.1f} seconds back in the corners: half a second at Ascari "
          "alone, where it carries far more speed.",
          f"{GAP:.1f} s / line up metre by metre / straights lost / jerky steering + pedals / corners won",
          f"Laps aligned by track position (human spline_position × {TRACK_M:.1f} m; agent progress_m rescaled), 5 m grid. "
          f"Flat out = human throttle > 95% ({FLAT_SHARE:.0f}% of the lap): agent {LOST_FLAT:+.2f} s there, "
          f"{-GAINED_CORNERS:+.2f} s elsewhere. Steering corrections: direction changes larger than 0.25% of each driver's "
          "steering range (units differ), above 200 km/h; result holds at 0.05–1% thresholds. Overlap: throttle and brake "
          "both > 10%. Timing: agent interpolated AC timestamps, human AC last-lap time. Agent brakes 10–30 m later "
          "than the human into 5 of 6 corners. Single laps on each side; the cause of the partial throttle is inferred, "
          "not proven.")

    # 9 ─ Conclusions + team ──────────────────────────────────────────────────
    s = slide(9, "Conclusions", "What we learned, what comes next, and who did what")
    text(s, L, 1.95, 5, 0.3, "FINDINGS", 10.5, INK3, "Aptos SemiBold", tracking=200)
    bullet_rows(s, L, 2.3, 5.6, [
        ("Reward design matters most", "Speed emerged from the progress term."),
        (f"Within {GAP / HUMAN_S * 100:.1f}% of a human", f"{mmss(AG_S)} vs {mmss(HUMAN_S)}, learned from scratch."),
        ("Reliability is the gap", f"~{end_complete:.0f}% of training attempts finish."),
    ], gap=0.72, head=15, body=12, num=True)
    vline(s, 6.75, 1.95, 2.45)
    text(s, 7.15, 1.95, 5, 0.3, "NEXT STEPS", 10.5, INK3, "Aptos SemiBold", tracking=200)
    bullet_rows(s, 7.15, 2.3, 5.45, [
        ("Smoother inputs", "Penalise steering corrections and throttle while braking."),
        ("More reliable training", "Raise lap completion beyond the 30–40% plateau."),
        ("Repeated evaluations", "Many laps per driver, then new tracks and cars."),
    ], gap=0.72, head=15, body=12, num=True)
    hline(s, L, 4.65, W)
    team = [("Seb", "Setup and validation", "Simulator, plugin and joystick setup; smoke tests; classical baseline"),
            ("Shiv", "Learning and control", "SAC integration; reward and racing-line target; steering filter"),
            ("Matt", "Experiments and evidence", "Training runs and monitoring; failure diagnosis; evaluation")]
    cw = W / 3
    for i, (n, r, b) in enumerate(team):
        x = L + i * cw
        text(s, x, 4.85, cw - 0.4, 0.5, n, 24, INK, "Aptos Light")
        text(s, x, 5.38, cw - 0.4, 0.35, r, 13.5, RED, "Aptos SemiBold")
        text(s, x, 5.75, cw - 0.4, 0.8, b, 12, INK2, line=1.1)
    notes(s, 9, "Conclusions and team", "Matt, then each person, then all",
          "MATT: Three findings. Reward design matters most: one progress term produced all of this speed. The agent got "
          f"within {GAP:.1f} seconds of a human lap, entirely from its own experience. And reliability is the gap: only "
          f"about {end_complete:.0f} percent of training attempts finish. Next, we'd smooth its inputs, which is exactly "
          "where the time went, make training more reliable, and evaluate over many laps rather than one. "
          "SEB: I set up the simulator, plugin and virtual joystick, wrote the smoke tests and built the classical baseline. "
          "SHIV: I integrated SAC and designed the reward, the racing-line target and the steering filter. "
          "MATT: And I ran the training experiments, diagnosed failures and built the evaluation. "
          "ALL: Thank you. We're happy to take questions.",
          "Three findings / smoother inputs / one line each / thank you",
          "End completion: last 100 racing-line episodes (summary.csv). Roles confirmed by the team.")

    # B1 ─ Backup: lap times over training ───────────────────────────────────────
    s = slide(10, "Backup", f"Training lap times fell from over three minutes to about {mmss(LATE_MED, 0)}", appendix=True)
    pic(s, laps_png, L - 0.05, 1.85, w=W + 0.1)
    text(s, L, 6.35, W, 0.5,
         f"Each dot is one completed training lap ({len(center_laps)} centreline, {N_RACE_LAPS} racing line), exploration "
         f"on. Lap time = lap distance ÷ average speed, an estimate (it gives {RL_EST_S:.1f} s for a lap clocked at "
         f"{RL_S:.1f} s).", 10.5, INK3, line=1.1)
    notes(s, "B1", "Backup: lap times over training", "Backup only",
          f"Use if asked how lap times improved. Best centreline lap {mmss(BEST_CENTER_LAP)}; racing-line median about "
          f"{mmss(EARLY_MED, 0)} early, {mmss(LATE_MED, 0)} after hour 20.",
          "If asked",
          "summary.csv episodes with lap_completed = 1; lap time = progress_m / speed_mean (validated against "
          f"{EVAL.relative_to(REPO)}). The logged total_time and ep_bestLapTime fields are not per-lap times.")

    # B2 ─ Backup: tracking error ─────────────────────────────────────────────────
    s = slide(11, "Backup", "Tracking error along the flying lap", appendix=True)
    pic(s, lat_png, L - 0.05, 1.9, w=8.2)
    text(s, L, 6.25, 8.2, 0.4, "Shaded: ±1 m target band.  Dashed: 3 m limit.", 10.5, INK3)
    vline(s, 9.3, 2.0, 4.2)
    metric(s, 9.7, 2.0, 2.9, f"{am.lap_lat_rms:.2f} m", "RMS error", INK, 34)
    metric(s, 9.7, 3.35, 2.9, f"{am.lap_lat_max:.2f} m", "maximum error", INK, 34)
    metric(s, 9.7, 4.7, 2.9, f"{WITHIN_1M:.0f}%", "of samples within 1 m of the line", RED, 34)
    notes(s, "B2", "Backup: tracking error", "Backup only",
          "Use only if asked about precision. Signed distance from the racing line across the flying lap.",
          "If asked", f"{AGENT_DIR.relative_to(REPO)}/lap_1m56s828.csv lateral_error_m.")

    # B3 ─ Backup: sources ─────────────────────────────────────────────────────────
    s = slide(12, "Backup", "Sources and data", appendix=True)
    src = [("Project code", "github.com/shivpatel6246/asseto_corsa_RL"),
           ("Environment", "dasGringuen/assetto_corsa_gym: Gym interface, AC plugin, SAC baseline"),
           ("Algorithm", "Haarnoja et al. (2018), Soft Actor-Critic, arXiv:1801.01290"),
           ("Training logs", f"runs/*/summary.csv, {len(center) + len(race):,} episodes across {len(CENTER_RUNS) + len(RACE_RUNS)} runs"),
           ("Agent flying lap", f"{AGENT_DIR.relative_to(REPO)}  ({AG_S:.3f} s)"),
           ("Human laps", f"{HUMAN_DIR.relative_to(REPO)}  (best clean {HUMAN_S:.3f} s, "
                          f"{N_HUMAN_CLEAN} clean of {N_HUMAN_LAPS})"),
           ("Classical baseline", str(BASE.relative_to(REPO)))]
    for i, (h, b) in enumerate(src):
        y = 2.05 + i * 0.6
        hline(s, L, y, W)
        text(s, L, y + 0.15, 2.8, 0.35, h, 13.5, INK, "Aptos SemiBold")
        text(s, L + 2.9, y + 0.15, W - 2.9, 0.35, b, 13.5, INK2)
    notes(s, "B3", "Backup: sources", "Backup only", "Use only for questions. Every chart is generated by "
          "presentation/build_final_deck.py directly from the files listed.", "If asked", "-")

    prs.save(OUT_PPTX)
    words = sum(SPOKEN)
    OUT_NOTES.write_text(
        "# Learning to Race Monza: speaker notes\n\n"
        f"9 slides, target under 10 minutes ({words} spoken words ≈ {words / 140:.1f} min at 140 words/min; 3 backup "
        "slides for questions). **Seb** 1–4 · **Shiv** 5–6 · **Matt** 7–9 · **everyone** on 9.\n\n"
        f"Delivery: look at the camera, pause after the big numbers ({mmss(HUMAN_S)}, {mmss(AG_S)}, {GAP:.1f} s), point at "
        "the charts while explaining the axes, and let your enthusiasm show. Use the cues; don't read the script.\n\n"
        + "\n".join(NOTES))
    print(f"saved {OUT_PPTX.name}, {OUT_NOTES.name}; spoken words on main slides: {words} (~{words / 140:.1f} min)")


if __name__ == "__main__":
    build()
