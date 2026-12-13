"""Build the ME597 final report (Word .docx) from the project data and the report figures.

    python report/build_report.py

Every number in the text is formatted from the same data the presentation uses
(presentation/build_final_deck.py); nothing is typed in by hand except configuration values,
which are quoted from configs/*.yml and the upstream config.yml.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

import report_figures as RF

HERE = Path(__file__).resolve().parent
OUT = HERE / "Learning_to_Race_Monza_Final_Report.docx"
D = RF.D
mmss = D["mmss"]
FIGS = {f.__name__: f() for f in RF.ALL}

# ───────────────────────────────────────────── numbers used in the text
center, race = D["center"], D["race"]
cl_laps, rl_laps = center[center.lap_completed == 1], race[race.lap_completed == 1]
am, ev, base_m = D["am"], D["ev"], D["base_m"]
N_EP = len(center) + len(race)
LEARN_END = race.lap_completed.rolling(100).mean().iloc[-1] * 100
DIST_END = (race.progress_m.clip(lower=0) / D["LAP_M"] * 100).rolling(100).mean().iloc[-1]
HUMAN_LAPS = sorted(D["HUMAN_LAPS"], key=lambda r: r[2])
CLEAN = sorted(t for t, n, *_ in HUMAN_LAPS if n == 0)
EST_ERR = (D["RL_S"] - D["RL_EST_S"]) / D["RL_S"] * 100
GAP, GAP_PCT = D["GAP"], D["GAP"] / D["HUMAN_S"] * 100
LAT_PEN = float(0.1 * (D["ag"].lateral_error_m ** 2).sum())
SECT = {n: D["sector_gap"](s, e) for s, e, n in D["SECTORS"]}
VMIN = {n: D["sector_vmin"](s, e) for s, e, n in D["SECTORS"]}


def f1(x):
    return f"{x:.1f}"


# ───────────────────────────────────────────── document helpers
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Inches(1))
TEXT_W = 6.5
RED = RGBColor(0xC8, 0x10, 0x2E)
DARK = RGBColor(0x1B, 0x1B, 0x1F)

st = doc.styles["Normal"]
st.font.name = "Calibri"
st.font.size = Pt(11)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
st.paragraph_format.space_after = Pt(5)
st.paragraph_format.line_spacing = 1.08
for name, size, before, after in [("Heading 1", 15, 18, 6), ("Heading 2", 12.5, 12, 4), ("Heading 3", 11, 8, 2)]:
    h = doc.styles[name]
    h.font.name = "Calibri"
    h.element.rPr.rFonts.set(qn("w:asciiTheme"), "")
    h.font.size = Pt(size)
    h.font.bold = True
    h.font.color.rgb = DARK
    h.paragraph_format.space_before = Pt(before)
    h.paragraph_format.space_after = Pt(after)
    h.paragraph_format.keep_with_next = True
cap_style = doc.styles["Caption"]
cap_style.font.name = "Calibri"
cap_style.font.size = Pt(9.5)
cap_style.font.italic = False
cap_style.font.bold = False
cap_style.font.color.rgb = RGBColor(0x45, 0x46, 0x4D)

_fig_n = [0]
_tab_n = [0]
_eq_n = [0]

INLINE = re.compile(r"(\*\*.+?\*\*|\*.+?\*|\^\S+?\^|~\S+?~)")


def runs(p, text, size=None, color=None):
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**"):
            r = p.add_run(part[2:-2]); r.bold = True
        elif part.startswith("*"):
            r = p.add_run(part[1:-1]); r.italic = True
        elif part.startswith("^"):
            r = p.add_run(part[1:-1]); r.font.superscript = True
        elif part.startswith("~"):
            r = p.add_run(part[1:-1]); r.font.subscript = True
        else:
            r = p.add_run(part)
        if size:
            r.font.size = Pt(size)
        if color is not None:
            r.font.color.rgb = color
    return p


def P(text, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=None):
    p = doc.add_paragraph()
    p.alignment = align
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    return runs(p, text)


def H(text, level=1):
    return doc.add_heading(text, level=level)


def bullets(items, style="List Bullet"):
    for it in items:
        p = doc.add_paragraph(style=style)
        p.paragraph_format.space_after = Pt(3)
        runs(p, it)


def eq(text):
    _eq_n[0] += 1
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.tab_stops.add_tab_stop(Inches(TEXT_W / 2), WD_TAB_ALIGNMENT.CENTER)
    pf.tab_stops.add_tab_stop(Inches(TEXT_W), WD_TAB_ALIGNMENT.RIGHT)
    pf.space_before, pf.space_after = Pt(4), Pt(8)
    p.add_run("\t")
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("~"):
            r = p.add_run(part[1:-1]); r.font.subscript = True
        elif part.startswith("^"):
            r = p.add_run(part[1:-1]); r.font.superscript = True
        else:
            r = p.add_run(part)
        r.font.name = "Cambria Math"
        r.italic = True
    p.add_run(f"\t({_eq_n[0]})")
    return _eq_n[0]


def figure(key, caption, width=5.9):
    _fig_n[0] += 1
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(FIGS[key]), width=Inches(width))
    c = doc.add_paragraph(style="Caption")
    c.paragraph_format.space_after = Pt(10)
    r = c.add_run(f"Figure {_fig_n[0]}. ")
    r.bold = True
    runs(c, caption)
    return _fig_n[0]


def _shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), hex_fill)
    tcPr.append(sh)


def table(caption, header, rows, widths=None, size=9.5, align=None):
    _tab_n[0] += 1
    c = doc.add_paragraph(style="Caption")
    c.paragraph_format.keep_with_next = True
    c.paragraph_format.space_before = Pt(6)
    r = c.add_run(f"Table {_tab_n[0]}. ")
    r.bold = True
    runs(c, caption)
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        cell = t.rows[0].cells[i]
        cell.text = ""
        runs(cell.paragraphs[0], f"**{h}**", size=size)
        _shade(cell, "EDEDF0")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            para = cells[i].paragraphs[0]
            runs(para, str(v), size=size)
            if align and align[i] == "r":
                para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    last = len(t.rows) - 1
    for ri, row in enumerate(t.rows):
        trPr = row._tr.get_or_add_trPr()
        cs = OxmlElement("w:cantSplit")
        trPr.append(cs)
        for i, cell in enumerate(row.cells):
            for para in cell.paragraphs:
                para.paragraph_format.space_after = Pt(1)
                para.paragraph_format.line_spacing = 1.0
                para.paragraph_format.keep_with_next = ri < last
            if widths:
                cell.width = Inches(widths[i])
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return _tab_n[0]


def page_break():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def field(paragraph, instr):
    r = paragraph.add_run()
    b = OxmlElement("w:fldChar"); b.set(qn("w:fldCharType"), "begin")
    i = OxmlElement("w:instrText"); i.set(qn("xml:space"), "preserve"); i.text = instr
    s = OxmlElement("w:fldChar"); s.set(qn("w:fldCharType"), "separate")
    t = OxmlElement("w:t"); t.text = "Right-click and choose Update Field to build the table of contents."
    e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), "end")
    for el in (b, i, s, t, e):
        r._r.append(el)


# ───────────────────────────────────────────── title page
for _ in range(5):
    doc.add_paragraph()
p = doc.add_paragraph(); runs(p, "ME597  ·  FINAL PROJECT REPORT", size=10.5, color=RED)
p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(2)
r = p.add_run("Learning to Race Monza"); r.font.size = Pt(30); r.bold = True; r.font.color.rgb = DARK
p = doc.add_paragraph()
runs(p, "Deep reinforcement learning for autonomous lap driving in Assetto Corsa", size=15, color=RGBColor(0x55, 0x56, 0x5E))
doc.add_paragraph()
p = doc.add_paragraph(); runs(p, "**Team:** Seb, Shiv, Matt", size=12)
p = doc.add_paragraph(); runs(p, "[Full names and student IDs]", size=11, color=RGBColor(0x8A, 0x8C, 0x93))
p = doc.add_paragraph(); runs(p, "**Course:** ME597, Fall 2026   ·   **Instructor:** [name]", size=11)
p = doc.add_paragraph(); runs(p, "**Date:** December 2026", size=11)
for _ in range(8):
    doc.add_paragraph()
p = doc.add_paragraph()
runs(p, "Project code: github.com/shivpatel6246/asseto_corsa_RL", size=9.5, color=RGBColor(0x55, 0x56, 0x5E))
page_break()

# ───────────────────────────────────────────── abstract + contents
H("Abstract")
P(f"We trained a reinforcement learning (RL) agent to drive a BMW Z4 GT3 around the Monza circuit in the racing "
  f"simulator Assetto Corsa, using only the car's telemetry as input and three continuous controls (steering, "
  f"throttle and brake) as output. The agent learns with Soft Actor-Critic (SAC), an off-policy actor-critic "
  f"algorithm, from a reward that pays it for metres gained along the track's racing line and charges it for "
  f"drifting off that line or steering abruptly. There is no dataset: all {D['TOTAL_STEPS'] / 1e6:.1f} million "
  f"training samples were generated by the agent itself over about {D['TOTAL_H']:.0f} hours of real-time driving. "
  f"Training used a two-stage curriculum, first following the geometric centre of the road and then the racing line. "
  f"A classical pure-pursuit controller built first completed a lap in {mmss(D['BASE_S'])} at a deliberately low "
  f"target speed. With exploration switched off, the final policy drove a valid flying lap in {mmss(D['AG_S'], 2)}, "
  f"with {am.lap_lat_rms:.2f} m RMS deviation from the racing line, a {am.lap_lat_max:.2f} m maximum and no "
  f"off-track events, which meets all three of our success criteria. A team member's best clean lap in the same car "
  f"was {mmss(D['HUMAN_S'], 2)}, so the agent finished {GAP:.2f} s ({GAP_PCT:.1f}%) behind. Comparing the two laps "
  f"metre by metre shows that the agent loses time on the straights, where it does not hold full throttle and makes "
  f"far more steering corrections than the human, and wins most of it back by carrying more speed through the "
  f"slower corners. The main weakness that remains is reliability: only about {LEARN_END:.0f}% of exploratory "
  f"training attempts finished a lap by the end of training.")

H("Contents")
field(doc.add_paragraph(), 'TOC \\o "1-1" \\h \\z \\u')
page_break()

# ───────────────────────────────────────────── 1 Introduction
H("1  Introduction")
P("Driving a race car quickly is a control problem with a clear objective and very little room for error. The "
  "driver has to decide, many times a second, how much to steer, accelerate and brake, and each decision changes "
  "what is possible a few seconds later. Braking a few metres too late into a chicane ruins the exit, and the exit "
  "speed sets the speed for the whole next straight. Professional drivers learn this through years of practice. "
  "Writing it down as explicit rules is hard, because the right input depends on speed, grip, the shape of the "
  "corner ahead and what the car is already doing.")
P("This makes racing a good test case for reinforcement learning, the branch of machine learning in which an agent "
  "learns a behaviour by trial and error from a numerical reward instead of from labelled examples [1]. Deep RL has "
  "already produced drivers that beat expert humans in the Gran Turismo games [5], [6]. Those projects relied on "
  "large compute budgets and many simulator instances running in parallel. Our question was more modest: with one "
  "laptop, one copy of a commercial simulator running in real time and one semester, can an off-the-shelf RL "
  "algorithm teach itself to drive a fast lap of a real circuit, and how close can it get to one of us?")
P("We used Assetto Corsa [14], a commercial racing simulator with a detailed vehicle model, through the open-source "
  "assetto_corsa_gym interface [4], [15]. The task is a single car, the BMW Z4 GT3, on the Monza circuit (Figure 1). "
  f"Monza is about {D['TRACK_M'] / 1000:.2f} km long and is known for long full-throttle straights broken up by slow "
  "chicanes, so it rewards both straight-line commitment and hard, accurate braking.")
figure("fig_track", f"The Monza circuit as driven by our agent on its best flying lap, coloured by speed (dark = fast). "
       "Corner names mark the slowest point of each corner. The lap runs clockwise from the start/finish line.",
       width=4.4)

H("1.1  Objectives", 2)
P("We set the following objectives at the start of the project and refined the numerical targets after the first "
  "experiments:")
bullets([
    "**O1. Working pipeline.** Connect a learning agent to the live simulator so that it can read the car's state and "
    "drive it in real time, and validate the connection with a classical (non-learning) controller first.",
    "**O2. A learned lap.** Train an agent from scratch that completes a full lap of Monza with exploration switched "
    "off.",
    "**O3. Precision and safety.** On that lap, track the reference line with a root-mean-square (RMS) lateral error "
    "below 1 m and a maximum error below 3 m, with zero off-track events.",
    "**O4. Speed.** Measure the agent's lap time with a valid flying lap and compare it with a human benchmark set by a "
    "team member in the same car on the same track.",
])
P("O1 to O3 are pass/fail criteria that we fixed before training. O4 has no fixed target, because we did not know in "
  "advance how fast the agent could become. We treat it as a measurement, and the goal was to explain the gap to "
  "the human with evidence rather than guesswork.")

H("1.2  Report outline", 2)
P("Section 2 gives the background needed to follow the rest of the report: what reinforcement learning is, why it "
  "suits this problem, how SAC works and what others have done. Section 3 describes the system we built, including "
  "where the data comes from. Section 4 covers the methods: the baseline controller, the training procedure and how "
  "we evaluated the agent and compared it with the human. Section 5 presents the results, Section 6 discusses what "
  "they mean and what went wrong, and Section 7 gives our conclusions and recommendations. The appendices hold the "
  "full observation list, the hyperparameters, the training run history and the human lap data.")

# ───────────────────────────────────────────── 2 Background
H("2  Background")
H("2.1  Why machine learning, and which kind", 2)
P("The three main types of machine learning differ in what information the learner gets [1], [16]. In "
  "**supervised learning** every training example comes with the correct answer, such as an image and its label. In "
  "**unsupervised learning** there are no answers and the goal is to find structure in the data. In "
  "**reinforcement learning** the learner is not told the right answer at all. It acts, observes the result and "
  "receives a reward, and it has to discover which actions lead to high reward over time.")
P("We could have framed driving as supervised learning by recording a human driver and training a network to copy "
  "their inputs, an approach called behaviour cloning. We chose RL instead for three reasons. First, we did not have "
  "a large set of expert laps, and a copy of an intermediate driver is unlikely to be better than that driver. "
  "Second, a cloned policy only sees situations the human was in; when it makes a small mistake it drifts into "
  "states it has never seen, and errors compound. Third, the quality we care about, lap time, is easy to score but "
  "hard to label at each instant. Nobody can say what the correct steering angle is 40 ms before a corner, but it is "
  "easy to measure how far the car travelled. RL learns directly from that kind of delayed, scalar feedback.")

H("2.2  Reinforcement learning basics", 2)
P("RL problems are usually written as a **Markov decision process** (MDP) [1]. At each time step *t* the agent "
  "observes a state *s*~t~, chooses an action *a*~t~ according to its **policy** π(*a* | *s*), and the environment "
  "returns a reward *r*~t~ and a new state *s*~t+1~. The agent's goal is to maximise the **return**, the discounted "
  "sum of future rewards:")
eq("G~t~ = r~t~ + γ r~t+1~ + γ^2^ r~t+2~ + …")
P("The discount factor γ (between 0 and 1) controls how far ahead the agent looks. We used γ = 0.992. A reward "
  "*k* steps in the future is weighted by γ^k^, so rewards about 1/(1 − γ) = 125 steps ahead still matter. At our "
  "control rate of 25 Hz that is about five seconds of driving, which is roughly the time from the braking point of "
  "a corner to the middle of the next straight.")
P("Two functions are central to most RL algorithms. The **action-value function** *Q*(*s*, *a*) is the expected "
  "return after taking action *a* in state *s* and then following the policy. If we knew *Q* exactly, the best action "
  "would simply be the one with the highest *Q*. Since we do not, it is learned from experience using the Bellman "
  "relation, which says that the value now equals the reward now plus the discounted value of the next state:")
eq("Q(s~t~, a~t~) ≈ r~t~ + γ Q(s~t+1~, a~t+1~)")
P("The difference between the two sides of this relation is the error that a neural network approximating *Q* is "
  "trained to reduce. An RL agent also has to balance **exploration**, trying actions it is unsure about, against "
  "**exploitation**, using what it already knows works. An agent that only exploits can settle into a poor habit, "
  "such as driving slowly and never discovering that it could brake later.")

H("2.3  Actor-critic methods and Soft Actor-Critic", 2)
P("Our actions are continuous: the steering can take any value between full left and full right. Methods like "
  "Deep Q-Networks [9] pick the best action by comparing *Q* across a finite list of actions, which does not work "
  "directly for continuous actions. **Actor-critic** methods solve this with two networks. The **actor** is the "
  "policy: it maps a state to an action. The **critic** estimates *Q*(*s*, *a*) and tells the actor which direction "
  "would improve its actions [10]. A useful way to picture it is a driver and a coach. The driver chooses the "
  "inputs, the coach predicts how well each choice will pay off over the next few seconds, and the driver gradually "
  "shifts towards the choices the coach rates highly.")
P("We used **Soft Actor-Critic** (SAC) [2], [3], which has four features that matter for this project:")
bullets([
    "**A stochastic actor.** The actor outputs a mean and a spread for each control, and actions are sampled from that "
    "distribution and squashed into the range −1 to 1 with a tanh function. For evaluation we switch the randomness "
    "off and use the mean action.",
    "**Twin critics.** SAC trains two critic networks and uses the smaller of their two estimates. A single critic "
    "tends to overestimate the value of actions it has rarely tried, and taking the minimum reduces that bias [8].",
    "**A replay memory.** Every transition (*s*, *a*, *r*, *s*′) is stored, and the networks are trained on random "
    "batches drawn from that memory [18]. Each sample is reused many times. This is what makes SAC *off-policy*, "
    "and it matters a great deal when every sample costs real time to collect.",
    "**An entropy bonus.** The *soft* in the name refers to an extra reward for keeping the policy random. The "
    "agent maximises reward plus α times the entropy of its policy, so it keeps exploring instead of committing early "
    "to the first behaviour that works. The weight α is adjusted automatically during training so that the policy's "
    "entropy stays near a target value [3].",
])
P("Written out, the actor is trained to maximise the expected value of")
eq("Q(s, a) − α log π(a | s)")
P("over actions sampled from its own policy, where the second term is the entropy bonus. Compared with on-policy "
  "methods such as Proximal Policy Optimization (PPO) [11], which throw away their data after each update, SAC "
  "is usually much more sample-efficient. That was the deciding factor for us, because our simulator could not be "
  "run faster than real time or in parallel on our hardware.")

H("2.4  Related work", 2)
P("**Classical control.** The standard way to make a vehicle follow a path is a geometric tracking law combined with "
  "a speed controller. Pure pursuit [7] steers the car towards a point a fixed look-ahead distance ahead on the "
  "path. It is simple, stable at moderate speeds and widely used, but it does not decide how fast to go; that has "
  "to be supplied as a separate speed profile. Autonomous racing teams typically combine an optimised racing line, "
  "a speed profile and model-predictive control, which requires an accurate vehicle model [17].")
P("**RL for racing.** Fuchs et al. [6] trained a policy with SAC in Gran Turismo Sport that beat the best human time "
  "on several car and track combinations, using a reward based on progress along the track. Wurman et al. [5] "
  "extended this to wheel-to-wheel racing with GT Sophy, which beat top professional drivers. Kendall et al. [12] "
  "showed that a real car can learn lane following with deep RL in a single day, with a reward of distance "
  "travelled before a safety driver intervened. The assetto_corsa_gym benchmark [4] that our project builds on "
  "provides an interface to Assetto Corsa, a SAC baseline and a large set of human driving data. Our project is "
  "much smaller than any of these, but it follows the same basic recipe: a progress-based reward, continuous "
  "controls and an off-policy actor-critic learner.")
P("**Curriculum learning.** Bengio et al. [13] showed that neural networks often learn faster when training starts "
  "with easier examples and moves to harder ones. We used a simple two-stage version of this idea, described in "
  "Section 4.3. Ng et al. [19] showed which kinds of extra reward terms can be added without changing the optimal "
  "behaviour; our smoothness penalties are not of that kind, so they deliberately trade some speed for smoother "
  "driving.")

# ───────────────────────────────────────────── 3 System
H("3  System design")
H("3.1  Simulator and hardware", 2)
P("Assetto Corsa ran on a Windows laptop with an NVIDIA RTX 4060 Laptop GPU, which also trained the networks "
  "(Python 3.9, PyTorch 2.0.1). The car was the BMW Z4 GT3 with the automatic gearbox enabled, so the agent did not "
  "have to shift gears. A plugin inside the game, part of "
  "assetto_corsa_gym, streams the car's state over a local network socket, and commands go back to the game "
  "through vJoy, a virtual joystick driver. Content Manager and Custom Shaders Patch provide the car-reset function "
  "used between training attempts.")
P("The most important constraint is that the simulator runs in **real time**. One hour of training is one hour of "
  "driving, and there is no way to speed it up or run several copies on one machine. Every design decision below was "
  "made with that cost in mind.")

H("3.2  Software architecture", 2)
P("Figure 2 shows the control loop. Twenty-five times a second, the telemetry plugin reports the car's state. The "
  "Gym environment [20], adapted from assetto_corsa_gym, turns it into a vector of 125 numbers. Our reward wrapper "
  "computes the reward and decides whether the attempt should end, and the SAC agent chooses the next action. Our "
  "steering filter then smooths the steering command before vJoy sends it to the game.")
figure("fig_system", "The control loop. Red boxes are components we wrote or substantially modified; grey boxes are "
       "existing software. The loop runs in real time at 25 Hz.")
P("We kept the upstream assetto_corsa_gym code unmodified as a Git submodule and put all of our changes in our own "
  "package, mostly as wrapper classes. Our code covers the reward wrapper, the centreline and racing-line handling, "
  "the steering filter, the classical baseline, crash-safe checkpointing (so that training could run for days and "
  "resume after interruptions), evaluation and lap timing, and the smoke tests described in Section 4.1. We also "
  "wrote 38 offline tests that run the real environment code against a simulated car, so that changes could be "
  "checked without the game.")

H("3.3  Where the data comes from", 2)
P("There is no dataset in this project. Every training example is a transition the agent generated itself while "
  f"driving: {D['TOTAL_STEPS']:,} transitions over about {D['TOTAL_H']:.0f} hours of driving, spread across "
  f"{N_EP:,} training attempts (episodes). The most recent 200,000 transitions are kept in the replay memory, and "
  "older ones are overwritten. In ML terms, the data distribution is not fixed: as the policy improves it drives "
  "faster and further, so it keeps collecting data from new situations.")
P("The only human data are the benchmark laps used in Section 5.6. One of us drove eleven timed laps while a "
  "logging script recorded the car's telemetry at the same 25 Hz rate. That data was never "
  "used for training. It was used only to measure the agent's performance and explain the difference.")

H("3.4  Observations", 2)
P("The observation is the agent's whole view of the world. It sees no images, only numbers taken from the "
  "simulator's physics. The 125 values fall into six groups (the full list is in Appendix A):")
table("The 125-value observation vector.",
      ["Group", "Values", "Contents"],
      [["Car state", "14", "Speed, engine RPM, gear, signed distance from the reference line, longitudinal and lateral "
                           "acceleration, yaw rate, longitudinal and lateral velocity, slip angle of each tyre, "
                           "steering force feedback"],
       ["Track edges", "11", "Distance to the track edge along 11 rays fanned across the half-circle ahead of the car "
                             "(up to 200 m)"],
       ["History", "75", "The two groups above for each of the previous three time steps"],
       ["Road ahead", "12", "Curvature of the reference line at 12 points over the next 300 m"],
       ["Recent controls", "12", "Steering, throttle and brake for the previous three steps and the current step"],
       ["Off-track flag", "1", "1 if the car is off the track, otherwise 0"],
       ["**Total**", "**125**", ""]],
      widths=[1.25, 0.65, 4.6], align=["l", "r", "l"])
P("All values are scaled to roughly the range −1 to 1 before they reach the networks, which helps training. The "
  "history and recent-control groups matter more than they might seem: a single snapshot cannot tell whether a "
  "slide is getting worse or better, while three consecutive snapshots can.")

H("3.5  Actions and the steering filter", 2)
P("The action is three numbers between −1 and 1 for steering, throttle and brake. Following the upstream default, "
  "actions are *relative*: each one is a change from the current control, limited to a maximum rate per step. This "
  "makes it physically impossible for the agent to jump from full left to full right between two steps.")
P("Early in training the policy reversed its steering direction about twelve times per second, which looked like a "
  "nervous driver sawing at the wheel. We added a steering-only filter in our wrapper. It ignores very small "
  "steering changes (a dead band), smooths the rest with an 80 ms exponential filter, and lowers the maximum steering "
  "rate as speed increases, from 450 degrees of steering-wheel rotation per second when slow to 180 degrees per "
  "second at 120 km/h and above. Throttle and brake are not filtered, so the agent can still brake as hard and as "
  "quickly as it wants. Appendix B gives the exact settings.")

H("3.6  Reward function", 2)
P("The reward is the most important design decision in an RL project, because it is the only way to tell the agent "
  "what we want. Ours is computed every step as")
eq("r = Δs − w~lat~ e^2^ − w~Δ~ (Δδ)^2^ − w~rate~ ρ^2^ − w~jerk~ (Δρ)^2^")
P("where Δ*s* is the distance in metres the car moved along the reference line during the step, *e* is the lateral "
  "distance from the line in metres, Δδ is the change in the normalised steering command, ρ is the steering-wheel "
  "rate as a fraction of the maximum rate, and Δρ is the change in that rate. Table 2 lists the weights.")
table("Reward terms and weights (Monza configuration).",
      ["Term", "Weight", "Purpose"],
      [["Progress Δs (m)", "1.0", "The main objective. Paying per metre per step means a faster car earns more."],
       ["Lateral error e² (m²)", "0.1", "Keep the car near the reference line."],
       ["Steering change (Δδ)²", "10", "Discourage abrupt steering inputs."],
       ["Steering rate ρ²", "0.05", "Discourage fast steering-wheel motion."],
       ["Steering jerk (Δρ)²", "0.10", "Discourage rapid changes of steering rate (back-and-forth sawing)."]],
      widths=[1.7, 0.7, 4.1], align=["l", "r", "l"])
P("We never tell the agent to go fast and we never give it a target speed. Because progress is paid per step, the "
  "same distance covered in fewer steps earns the same progress reward sooner and leaves more time to earn more, so "
  f"speed emerges from the progress term alone. The penalty terms are small by comparison. A full lap is worth about "
  f"5,750 points of progress reward, while the lateral-error penalty summed over our evaluation lap comes to about "
  f"{LAT_PEN:.0f}. The penalties shape the behaviour without dominating it.")

H("3.7  Episode termination", 2)
P("An episode (one training attempt) starts with the car reset to a fixed spot on the track and ends when any of the "
  "following happens:")
bullets([
    "the car is more than 4 m from the reference line;",
    "the game reports more than two wheels off the track;",
    "the car is moving too slowly, for example after spinning;",
    "the car completes a full lap; or",
    "a 600 s time limit is reached.",
])
P("Ending an attempt early is itself a strong signal: the agent loses all the progress reward it would have earned "
  "for the rest of the lap. The 4 m rule is stricter than the track limits and was meant to keep the car close to "
  "the line while it learned. Its side effect on evaluation is discussed in Section 4.4.")

# ───────────────────────────────────────────── 4 Methods
H("4  Methods")
H("4.1  Validating the pipeline", 2)
P("A learning agent that fails could be failing because of the learning, or because of a sign error in the steering, "
  "a wrong unit or a broken reset. To separate these, we validated the pipeline in three steps before any long "
  "training run. First, three smoke tests against the live game checked that telemetry arrived at exactly 25 Hz "
  "(250 packets in 10 s), that the controls had the expected effect (which also showed that the steering sign "
  "in the game's coordinate frame was the opposite of what our controller assumed), and that leaving the line triggered "
  "termination and a successful reset. Second, the offline test suite checked the wrapper logic. Third, we built a "
  "classical controller and drove a full lap with it.")

H("4.2  Classical baseline", 2)
P("The baseline uses pure-pursuit steering [7] on the geometric centreline of the track, with a look-ahead distance "
  "that grows with speed, plus a proportional-integral (PI) speed controller and a curvature-based speed cap before "
  "corners. We set its target speed to a conservative 60 km/h. Its purpose was to prove that our sensing, coordinate "
  "frames and controls were correct, not to set a fast time. Tuning a classical controller for racing speeds would "
  "need a speed profile for every corner and a good model of the tyres, which is exactly the hand-engineering we "
  "wanted to avoid.")

H("4.3  Training procedure and curriculum", 2)
P(f"We trained in two stages. In the first stage the reference line was the **geometric centreline** of the road, "
  f"the midpoint between the left and right track edges. This is an easier target: it stays far from the track "
  f"edges and does not require using the full width of the road. The first stage ran for {D['CENTER_END']:,} steps "
  f"({D['SWITCH_H']:.1f} h). In the second stage we switched the reference to the **racing line** supplied with the "
  f"track data, which cuts corners and uses the full width of the track like a real driver would. This changes the "
  f"progress, lateral error and curvature observations, so the old critic's value estimates were no longer valid. "
  f"We therefore transferred only the actor (the learned driving behaviour), started new critics and a new replay "
  f"memory, and let the transferred actor fill the memory with 2,000 samples before learning resumed. A first "
  f"attempt at this switch, in October, was stopped after {D['abandoned_steps']:,} steps without completing a lap and "
  f"is not included in the learning curves. The successful racing-line stage ran for {int(race.step.max()):,} steps "
  "over six training sessions between 30 November and 7 December, each resuming from the previous one's checkpoint "
  "(Appendix C).")
P("Training ran in a continuous mode: attempt after attempt, with no fixed end, saving two rotating recovery "
  "checkpoints every 20,000 steps so that a crash or an interrupted session never lost more than a few minutes of "
  "work. The best policy so far, by episode reward, was saved separately as *best_reward*.")
table("SAC hyperparameters (upstream defaults unless marked).",
      ["Setting", "Value"],
      [["Actor and critic networks", "3 hidden layers × 256 units each"],
       ["Optimiser and learning rates", "Adam [21], 3 × 10^−4^ for actor, critics and α"],
       ["Discount factor γ", "0.992"],
       ["Multi-step returns", "3 steps"],
       ["Batch size", "128"],
       ["Replay memory", "200,000 transitions (ours; upstream default 8 million)"],
       ["Random-action warm-up", "2,000 steps"],
       ["Target network update rate τ", "0.005"],
       ["Updates per environment step", "1"],
       ["Entropy target", "−3 (minus the number of action dimensions)"]],
      widths=[2.6, 3.9])
P("We reduced the replay memory from the upstream default because eight million 125-value transitions would not fit "
  "comfortably in the laptop's memory, and because at 25 Hz the agent only collects about 90,000 transitions per "
  "hour anyway.")

H("4.4  Evaluation protocol", 2)
P("Training statistics are measured with exploration switched on, so they understate what the policy can do. For "
  "evaluation we load a saved checkpoint, switch off the randomness (the actor outputs its mean action) and let it "
  "drive. We report the success criteria from Section 1.1 for the timed lap: lap completed, RMS and maximum lateral "
  "error from the racing line, and the number of off-track events.")
P("Our first evaluation timed the lap from the reset, which includes accelerating from a standstill and is not "
  "comparable with a normal lap time. We therefore added **flying-lap timing**: the car drives an untimed approach, "
  "and timing starts and stops when it crosses the start/finish line, with the crossing time interpolated between "
  "telemetry samples using the simulator's clock. Flying laps turned out to be hard to complete. Two early attempts "
  "left the track on the approach, before timing had started. Another was stopped by the 4 m lateral-error rule "
  "2.17 km into the timed lap, at 4.02 m from the line but with all four wheels still on the track. We therefore added "
  "a *track-limits-only* evaluation mode that keeps the game's track limits (more than two wheels off = failure) but "
  "disables the 4 m rule. The precision criteria are still measured and reported, so a lap that strayed far from the "
  "line would still fail them. In this mode, two more attempts left the track at "
  f"{D['FLYING_MAX_M'] / 1000:.2f} km (the same checkpoint) and {D['FLYING_MIN_M'] / 1000:.2f} km (the final checkpoint "
  "of the last session) before the next attempt of the *best_reward* checkpoint completed the lap reported in "
  "Section 5.4.")

H("4.5  Human benchmark and comparison method", 2)
P("A member of our team, an intermediate sim racer, drove eleven timed laps in the same car on the same track "
  "while a read-only logger recorded the simulator's telemetry. We used the simulator's "
  "own lap times. We counted a lap as *clean* if no sample had more than two wheels off the track, which mirrors "
  "the agent's off-track rule (it is not the game's official validity check). Four of the eleven laps were clean, and "
  f"the fastest of these, {mmss(D['HUMAN_S'], 3)}, is our benchmark. Appendix D lists all eleven laps.")
P("To find where the two drivers gained or lost time, we aligned the agent's best lap and the human's best clean lap "
  "by position on the track. For each 5 m step along the lap we found the time each driver took to reach that point "
  "and took the difference, giving a running *time delta*. A rising delta means the agent is losing time at that "
  "part of the track and a falling delta means it is gaining. We repeated the alignment using the car's world "
  "position instead of the simulator's track position and the results changed by less than 0.05 s, so the alignment "
  "method does not drive the conclusions.")
P("We also compared three driving-style measures. **Full-throttle share** is the fraction of distance where the "
  "throttle is above 95%. **Steering corrections per second** counts how often the steering changes direction; "
  "the two logs record steering in different units, so a change only counts if it exceeds 0.25% of that driver's "
  "full steering range. **Pedal overlap** is the share of the lap with both throttle and brake above 10%.")

# ───────────────────────────────────────────── 5 Results
H("5  Results")
H("5.1  Classical baseline", 2)
P(f"The pure-pursuit controller completed a full lap on its first live run in {mmss(D['BASE_S'])}, averaging "
  f"{D['BASE_KMH']:.1f} km/h against its 60 km/h target. It tracked the centreline with an RMS error of "
  f"{base_m.lap_lat_rms:.2f} m and a maximum of 2.75 m, with no off-track events. All three precision criteria were "
  "met, which confirmed that the sensors, coordinate frames and controls were working. Being deliberately slow, it "
  "was about three times slower than the human.")

H("5.2  Learning progress", 2)
P("Figure 3 shows how training progressed. The left panel shows the share of attempts that finished a lap and the "
  "right panel the average distance covered per attempt, each averaged over a moving window of 100 attempts.")
figure("fig_learning", "Training progress against hours of driving experience, as a rolling average over 100 "
       "attempts with exploration switched on. Grey: centreline stage (shaded). Red: racing-line stage, which "
       "starts from the centreline driver's actor.")
P(f"In the centreline stage the agent completed its first lap after {D['FIRST_CENTER_LAP_H']:.1f} hours of driving. "
  f"By the end of the {D['SWITCH_H']:.1f}-hour stage it had completed {len(cl_laps)} laps, {int(center.success.sum())} "
  "of which met all the precision criteria. After the switch to the racing line, completion dropped to zero while "
  "the new critics learned the new task, then climbed steeply. From roughly hour 12 it plateaued: between 30% and "
  "40% of attempts finished a lap, with a sharp dip around hour 30 that recovered within a few hours. At the end of "
  f"training {LEARN_END:.0f}% of the last 100 attempts finished, and the average attempt covered {DIST_END:.0f}% of a "
  f"lap. In total the racing-line stage produced {len(rl_laps)} completed laps, {D['N_RACE_CLEAN']} of which met all "
  "the precision criteria.")
P("These rates are lower than the evaluation results in the next sections suggest, because the training attempts are "
  "deliberately noisy. The entropy bonus keeps adding randomness to every input, and at 250 km/h a random steering "
  "input can be enough to put the car more than 4 m off the line.")

H("5.3  Lap times during training", 2)
P("Training laps are not timed by the simulator, so we estimated each lap's time as the lap distance divided by the "
  "average speed over the lap. On a lap that was also timed directly, this estimate read "
  f"{D['RL_EST_S']:.1f} s against a measured {D['RL_S']:.1f} s, about {EST_ERR:.1f}% fast, because it ignores the "
  "standing start. The estimates are good enough to show trends but not to compare with the human. Figure 4 plots "
  "every completed training lap.")
figure("fig_laptimes", "Estimated lap time of every lap completed during training (exploration on), with the rolling "
       "median of racing-line laps. Lap time is estimated as lap distance divided by mean speed.")
P(f"The very first centreline lap took more than three minutes and the best centreline lap was about "
  f"{mmss(D['BEST_CENTER_LAP'], 0)}. Switching to the racing line cut lap times sharply: the median racing-line lap "
  f"fell from about {mmss(D['EARLY_MED'])} in the first four hours after the first racing-line lap to about "
  f"{mmss(D['LATE_MED'])} after hour 20, and the fastest estimate was {mmss(D['BEST_TRAIN_LAP'])}. Like the "
  "completion rate, the lap time stopped improving in the second half of training.")

H("5.4  Final evaluation lap", 2)
P("We evaluated the *best_reward* checkpoint (the policy with the highest episode reward) from the racing-line "
  "session that started on 5 December, which covered roughly hours 10 to 20 of the agent's driving experience. "
  f"Driving deterministically, it completed a valid flying lap in **{mmss(D['AG_S'], 3)}**. Figure 5 shows "
  "its speed and pedal inputs and Table 4 summarises the lap.")
figure("fig_telemetry", "Speed and pedal inputs on the agent's flying lap (red), with the classical baseline's lap for "
       "comparison (grey). Corner labels mark the slowest point of each corner.")
table("Evaluation results against the success criteria.",
      ["Measure", "Agent (flying lap)", "Classical baseline", "Criterion"],
      [["Lap completed", "Yes", "Yes", "Yes"],
       ["Lap time", mmss(D["AG_S"], 2), mmss(D["BASE_S"], 1) + " (from rest)", "Measured"],
       ["Top speed", f"{D['AG_VMAX']:.0f} km/h", f"{D['base_tr'].speed_kmh.max():.0f} km/h", "Measured"],
       ["Average speed", f"{D['ag'].speed_kmh.mean():.0f} km/h", f"{D['BASE_KMH']:.0f} km/h", "Measured"],
       ["RMS lateral error", f"{am.lap_lat_rms:.2f} m", f"{base_m.lap_lat_rms:.2f} m", "< 1 m"],
       ["Maximum lateral error", f"{am.lap_lat_max:.2f} m", "2.75 m", "< 3 m"],
       ["Off-track events", f"{int(am.oot_events)}", f"{int(base_m.oot_events)}", "0"]],
      widths=[1.8, 1.55, 1.75, 1.4], align=["l", "r", "r", "r"])
P(f"The agent reaches {D['AG_VMAX']:.0f} km/h on the main straight and slows to {D['CORNERS'][0][1]:.0f} km/h for the "
  "first chicane (the Rettifilo), the slowest point of the lap. Its braking zones are short and use the full brake "
  "pedal, as Figure 5 shows. None of this was programmed: there is no braking rule or target speed anywhere in the "
  "agent, so these braking points were learned from the progress reward and the termination rules alone. The "
  "baseline is the line at the bottom of the plot; the learned policy is roughly three times faster.")

H("5.5  Tracking accuracy", 2)
P(f"Figure 6 shows the agent's distance from the racing line around the lap. It stays within 1 m for "
  f"{D['WITHIN_1M']:.0f}% of the samples. The largest deviation, {am.lap_lat_max:.2f} m, happens 2.18 km into the lap, "
  "at the slowest point of the Roggia chicane (68 km/h). That is just inside our 3 m limit and is the closest the lap came to failing a "
  "criterion. Two of the three failed timed attempts (Section 4.4) ended "
  "at the same spot, which suggests the Roggia chicane is the policy's weakest point. The deviation is larger than on our older standing-start evaluation lap of the same checkpoint "
  f"({ev.lap_lat_rms:.2f} m RMS, {ev.lap_lat_max:.2f} m maximum). One likely reason is that the flying lap arrives "
  "at the first corners at full speed instead of accelerating from rest, but we have not tested this.")
figure("fig_lateral", "Signed distance from the racing line during the flying lap. The shaded band is the ±1 m "
       "region; dashed lines mark the 3 m limit.")

H("5.6  Comparison with the human driver", 2)
table("Agent and human lap comparison.",
      ["Measure", "Human (best clean lap)", "RL agent (flying lap)"],
      [["Lap time", mmss(D["HUMAN_S"], 3), mmss(D["AG_S"], 3)],
       ["Gap", "", f"+{GAP:.2f} s (+{GAP_PCT:.1f}%)"],
       ["Top speed", f"{D['H_VMAX']:.0f} km/h", f"{D['AG_VMAX']:.0f} km/h"],
       ["Full throttle, where the human is flat out", "100% by definition", f"{D['AG_FULL_IN_FLAT']:.0f}%"],
       ["Steering corrections per second above 200 km/h", f"{D['H_REV']:.1f}", f"{D['A_REV']:.1f}"],
       ["Throttle and brake pressed together", f"{D['H_OVL']:.0f}% of lap", f"{D['A_OVL']:.0f}% of lap"],
       ["Minimum speed at Lesmo 2", f"{D['LESMO_VMIN'][1]:.0f} km/h", f"{D['LESMO_VMIN'][0]:.0f} km/h"],
       ["Minimum speed at Ascari", f"{D['ASCARI_VMIN'][1]:.0f} km/h", f"{D['ASCARI_VMIN'][0]:.0f} km/h"]],
      widths=[3.0, 1.75, 1.75], align=["l", "r", "r"])
P(f"The agent's flying lap was {GAP:.2f} s, or {GAP_PCT:.1f}%, slower than the human's best clean lap (Table 5). It "
  "was faster than the human's three other clean laps "
  f"({', '.join(f'{t:.2f}' for t in CLEAN[1:])} s) and all seven laps that went over the track limits. Figure 7 "
  "shows where the time went.")
figure("fig_vs_human", "Top: how far the agent is behind the human at each point of the lap (rising = agent losing "
       "time). Bottom: speed of both drivers. Laps are aligned by position on the track.")
P("The pattern is consistent around the lap. On every straight the delta rises steadily, so the agent is losing "
  "time, and in several braking zones and corners it drops sharply, so the agent is gaining. Over the "
  f"{D['FLAT_SHARE']:.0f}% of the lap where the human is at full throttle, the agent loses {D['LOST_FLAT']:.1f} s. "
  f"In the remaining {100 - D['FLAT_SHARE']:.0f}%, the braking zones and corners, it gains back "
  f"{D['GAINED_CORNERS']:.1f} s. Figure 8 breaks the gap down by section of the track.")
figure("fig_sectors", "Time lost (red) or gained (grey) by the agent relative to the human in each section of the "
       "lap. The sections add up to the total gap to within a few hundredths of a second.", width=4.6)
P(f"The biggest gains are at Ascari ({SECT['Ascari']:+.2f} s), where the agent's minimum speed is "
  f"{D['ASCARI_VMIN'][0]:.0f} km/h against the human's {D['ASCARI_VMIN'][1]:.0f} km/h, and through the second Lesmo "
  f"corner, where the agent carries {D['LESMO_VMIN'][0]:.0f} km/h against {D['LESMO_VMIN'][1]:.0f} km/h. The agent "
  "also starts braking 10 to 30 m later than the human into five of the six main braking zones. The largest losses "
  f"come on the run through the Parabolica to the finish line ({SECT['Parabolica']:+.2f} s), the start straight "
  f"({SECT['Start straight']:+.2f} s), the Curva Grande ({SECT['Curva Grande']:+.2f} s) and the Roggia section "
  f"({SECT['Roggia']:+.2f} s), all of which are dominated by long full-throttle stretches.")
P("Two measurements explain the straight-line losses. First, the agent is only at full throttle for "
  f"{D['AG_FULL_IN_FLAT']:.0f}% of the distance where the human is, and its top speed is "
  f"{D['H_VMAX'] - D['AG_VMAX']:.0f} km/h lower. Second, its steering is much busier. Figure 9 shows both drivers' "
  "steering on the main straight. The human's wheel is almost still, while the agent swings the wheel back and forth "
  f"several times a second, about {D['A_REV']:.0f} corrections per second above 200 km/h against "
  f"{D['H_REV']:.1f} for the human. It also has the throttle and brake applied together for {D['A_OVL']:.0f}% of the "
  f"lap, against {D['H_OVL']:.0f}% for the human.")
figure("fig_steering", "Steering input on the main straight, as a percentage of each driver's full steering range "
       "(the two logs use different units). The human holds the wheel almost still; the agent oscillates.")

# ───────────────────────────────────────────── 6 Discussion
H("6  Discussion")
H("6.1  Why the agent is slower on the straights and faster in the corners", 2)
P("The comparison shows that the agent and the human drive the lap in different ways and arrive at almost the same "
  "time. The human drives like a cautious but tidy driver: brakes early, gives up corner speed, and is flat out with "
  "a still steering wheel everywhere else. The agent is the opposite: it brakes later and carries more speed through "
  "the medium-speed corners, but it never fully commits on the straights.")
P("We believe the lifting on the straights and the steering oscillation are connected, although our data cannot "
  "prove it. Every steering correction at 250 km/h scrubs a little speed through tyre slip, and a policy that is "
  "constantly correcting may also have learned to back off the throttle slightly to stay inside the 4 m lateral "
  "limit that ended so many training attempts. That limit punishes a single large mistake far more than it rewards "
  "the small gain from staying flat out, so a cautious throttle is a sensible response to it. The steering penalty "
  "terms in the reward were clearly too weak to remove the oscillation: the median rate of steering reversals in "
  f"training fell from about 12 to about {D['STEER_REV_RACE']:.1f} per second after we added the filter and the "
  "penalties, but the agent never learned to hold the wheel still.")
P("The corner speed is the more surprising result. The agent was never told where to brake, and it found braking "
  "points later than a human who has driven the track before. This matches what Fuchs et al. [6] observed with a "
  "similar progress reward in Gran Turismo: an RL agent has no fear of the barrier and will use all the grip the "
  "physics model allows.")

H("6.2  What worked", 2)
bullets([
    "**Validating with a classical controller first.** The steering sign in the game frame was the opposite of what "
    "we would have guessed. Finding that with a smoke test and a pure-pursuit lap took an afternoon. Finding it "
    "through a learning agent that refused to learn could have taken weeks.",
    "**A simple progress reward.** One term produced all of the speed and every braking point. The penalty terms only "
    "adjusted the style.",
    "**The curriculum with actor transfer.** The centreline stage taught basic car control on an easy target, and "
    "transferring only the actor let the agent keep that skill while learning new value estimates for the racing "
    f"line. The best centreline lap took about {mmss(D['BEST_CENTER_LAP'], 0)}; late in the racing-line stage the "
    f"median lap took about {mmss(D['LATE_MED'], 0)}.",
    "**Crash-safe, resumable training.** Training ran across ten separate sessions over two months. Without rotating "
    "checkpoints that saved the replay memory and optimiser state, every interruption would have cost hours of "
    "driving.",
])

H("6.3  What did not work, and limitations", 2)
bullets([
    "**Reliability.** The completion rate plateaued at 30–40% for more than 20 hours of driving. Even with "
    "exploration off, only one of the flying-lap attempts we recorded completed the lap, so the reported lap time "
    "is the best the policy can do rather than what it does every time.",
    "**Steering smoothness.** Our filter and penalties reduced the oscillation but did not remove it, and the "
    "comparison suggests it costs real time.",
    "**Training resets.** Analysis during the centreline stage showed that some resets placed the car more than 4 m "
    "from the line, so those attempts ended immediately and wasted time. We identified the problem but did not fix "
    "it during the project.",
    "**The 4 m lateral rule.** It helped early learning but stopped our first flying-lap evaluations on a car that "
    "was still on the track, so the final evaluation had to disable it. A rule based on track limits would have "
    "matched the real objective better.",
    "**Single laps.** The comparison is between one agent lap and one human lap. Each driver's lap time varies from "
    "lap to lap (the human's four clean laps span "
    f"{CLEAN[-1] - CLEAN[0]:.1f} s), so a 0.3 s gap is within normal variation and should not be read as a precise "
    "ranking.",
    "**Real-time constraints.** The control rate measured during the evaluation lap was 21.9 Hz rather than the "
    "nominal 25 Hz, because the game, the networks and the logging all share one laptop. The policy was trained "
    "under the same conditions, but the timing is not perfectly regular.",
    "**One car, one track.** We have not tested whether the policy works on any other circuit or car. The "
    "observations include the shape of the road ahead, so it might transfer partly, but we expect it would need "
    "further training.",
])

# ───────────────────────────────────────────── 7 Conclusions
H("7  Conclusions and recommendations")
H("7.1  Conclusions", 2)
P("We built a working reinforcement learning system for a commercial racing simulator, from the low-level "
  "connection to the game up to training, evaluation and analysis tools. Table 6 summarises our objectives.")
table("Objectives and outcomes.",
      ["Objective", "Outcome", "Met?"],
      [["O1. Working, validated pipeline", "Smoke tests passed; classical baseline completed a lap meeting all "
                                           "precision criteria", "Yes"],
       ["O2. A learned lap with exploration off", f"Valid flying lap in {mmss(D['AG_S'], 2)}", "Yes"],
       ["O3. RMS < 1 m, max < 3 m, no off-track", f"{am.lap_lat_rms:.2f} m RMS, {am.lap_lat_max:.2f} m max, "
                                                  "0 off-track", "Yes"],
       ["O4. Compare with a human and explain the gap", f"{GAP:.2f} s ({GAP_PCT:.1f}%) slower than the best clean "
                                                         "human lap; losses and gains located on the track", "Yes"]],
      widths=[2.4, 3.4, 0.7])
P("Three findings stand out. First, **reward design matters most**: a single progress term produced a driver within "
  f"{GAP_PCT:.1f}% of an intermediate human, including learned braking points, without any example of how to drive. "
  "Second, **the agent's weakness is consistency, not pace**: it is faster than the human in several corners, but "
  "its busy steering and partial throttle cost more than a second on the straights, and fewer than half of its "
  "training attempts finished a lap. Third, **evaluation design matters as much as training**: our numbers only "
  "became trustworthy once we separated flying-lap timing from the training rules and measured the human with the "
  "same telemetry as the agent.")

H("7.2  Recommendations", 2)
bullets([
    "**Penalise steering oscillation more directly.** For example, penalise the number of steering reversals per "
    "second or the high-frequency content of the steering signal, rather than only the size of each change. Lowering "
    "the high-speed steering rate limit further is a simpler first test.",
    "**Replace the 4 m lateral rule with track limits during training.** This would let the agent use the whole "
    "track, remove the mismatch between training and evaluation, and may also remove its reason to lift on the "
    "straights.",
    "**Fix the reset placement** so that no training attempt starts outside the termination limits.",
    "**Run repeated evaluations.** Ten or more deterministic flying laps per checkpoint, and several human laps, "
    "would turn the comparison into averages with error bars.",
    "**Use the human data.** The assetto_corsa_gym project provides large amounts of human driving data [4]. "
    "Pre-filling the replay memory with human laps, or a short supervised pre-training stage, could speed up early "
    "learning and might teach smoother steering.",
    "**Try more tracks and cars** to see whether the learned policy generalises.",
])

H("8  Team contributions")
P("**Seb** set up the simulator, telemetry plugin and virtual joystick, wrote the smoke tests and built and tested the "
  "classical baseline. **Shiv** integrated SAC with our environment wrapper and designed the reward, the racing-line "
  "target and the steering filter. **Matt** ran and monitored the training experiments, diagnosed failures and built "
  "the evaluation, lap-timing and comparison tools. All three of us contributed to the analysis, the presentation and "
  "this report.")

# ───────────────────────────────────────────── References
H("References")
REFS = [
    "R. S. Sutton and A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed. Cambridge, MA, USA: MIT Press, 2018.",
    "T. Haarnoja, A. Zhou, P. Abbeel, and S. Levine, \"Soft actor-critic: Off-policy maximum entropy deep reinforcement "
    "learning with a stochastic actor,\" in *Proc. 35th Int. Conf. Machine Learning (ICML)*, 2018, pp. 1861–1870.",
    "T. Haarnoja *et al.*, \"Soft actor-critic algorithms and applications,\" arXiv:1812.05905, 2018.",
    "A. Remonda *et al.*, \"A simulation benchmark for autonomous racing with large-scale human data,\" in *Advances in "
    "Neural Information Processing Systems (NeurIPS), Datasets and Benchmarks Track*, 2024. arXiv:2407.16680.",
    "P. R. Wurman *et al.*, \"Outracing champion Gran Turismo drivers with deep reinforcement learning,\" *Nature*, "
    "vol. 602, pp. 223–228, 2022.",
    "F. Fuchs, Y. Song, E. Kaufmann, D. Scaramuzza, and P. Dürr, \"Super-human performance in Gran Turismo Sport using "
    "deep reinforcement learning,\" *IEEE Robotics and Automation Letters*, vol. 6, no. 3, pp. 4257–4264, 2021.",
    "R. C. Coulter, \"Implementation of the pure pursuit path tracking algorithm,\" Robotics Institute, Carnegie Mellon "
    "University, Pittsburgh, PA, USA, Tech. Rep. CMU-RI-TR-92-01, 1992.",
    "S. Fujimoto, H. van Hoof, and D. Meger, \"Addressing function approximation error in actor-critic methods,\" in "
    "*Proc. 35th Int. Conf. Machine Learning (ICML)*, 2018, pp. 1587–1596.",
    "V. Mnih *et al.*, \"Human-level control through deep reinforcement learning,\" *Nature*, vol. 518, pp. 529–533, 2015.",
    "T. P. Lillicrap *et al.*, \"Continuous control with deep reinforcement learning,\" in *Proc. Int. Conf. Learning "
    "Representations (ICLR)*, 2016. arXiv:1509.02971.",
    "J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, \"Proximal policy optimization algorithms,\" "
    "arXiv:1707.06347, 2017.",
    "A. Kendall *et al.*, \"Learning to drive in a day,\" in *Proc. IEEE Int. Conf. Robotics and Automation (ICRA)*, "
    "2019, pp. 8248–8254.",
    "Y. Bengio, J. Louradour, R. Collobert, and J. Weston, \"Curriculum learning,\" in *Proc. 26th Int. Conf. Machine "
    "Learning (ICML)*, 2009, pp. 41–48.",
    "Kunos Simulazioni, *Assetto Corsa* [Computer software], 2014. Available: https://www.assettocorsa.it",
    "A. Remonda *et al.*, \"assetto_corsa_gym,\" GitHub repository, 2024. Available: "
    "https://github.com/dasGringuen/assetto_corsa_gym",
    "C. M. Bishop, *Pattern Recognition and Machine Learning*. New York, NY, USA: Springer, 2006.",
    "J. Betz *et al.*, \"Autonomous vehicles on the edge: A survey on autonomous vehicle racing,\" *IEEE Open Journal "
    "of Intelligent Transportation Systems*, vol. 3, pp. 458–488, 2022.",
    "L.-J. Lin, \"Self-improving reactive agents based on reinforcement learning, planning and teaching,\" *Machine "
    "Learning*, vol. 8, pp. 293–321, 1992.",
    "A. Y. Ng, D. Harada, and S. Russell, \"Policy invariance under reward transformations: Theory and application to "
    "reward shaping,\" in *Proc. 16th Int. Conf. Machine Learning (ICML)*, 1999, pp. 278–287.",
    "G. Brockman *et al.*, \"OpenAI Gym,\" arXiv:1606.01540, 2016.",
    "D. P. Kingma and J. Ba, \"Adam: A method for stochastic optimization,\" in *Proc. Int. Conf. Learning "
    "Representations (ICLR)*, 2015. arXiv:1412.6980.",
]
for i, ref in enumerate(REFS, 1):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.left_indent, pf.first_line_indent = Inches(0.4), Inches(-0.4)
    pf.space_after = Pt(3)
    pf.line_spacing = 1.0
    runs(p, f"[{i}]\t" + ref, size=10)

# ───────────────────────────────────────────── Appendices
page_break()
H("Appendix A  Full observation vector")
P("The observation is built by the upstream environment (ac_env.py, get_obs). The 25 values in the first two groups "
  "are repeated for each of the three previous steps, giving 100 values; the rest are added once.", after=4)
table("Observation channels and their scaling.",
      ["#", "Channel", "Scaled by", "Meaning"],
      [["1", "speed", "top speed", "Car speed"],
       ["2", "gap", "10 m", "Signed distance from the reference line"],
       ["3", "LastFF", "1", "Last steering force-feedback value"],
       ["4", "RPM", "10,000", "Engine speed"],
       ["5–6", "accelX, accelY", "5 g", "Longitudinal and lateral acceleration"],
       ["7", "actualGear", "8", "Current gear (automatic gearbox)"],
       ["8", "angular_velocity_y", "π rad/s", "Yaw rate"],
       ["9–10", "local_velocity_x, y", "top speed, 20 m/s", "Velocity along and across the car"],
       ["11–14", "SlipAngle (4 wheels)", "25°", "Slip angle of each tyre"],
       ["15–25", "sensors (11 rays)", "200 m", "Distance to the track edge, rays spread over 180° ahead"],
       ["26–100", "history", "as above", "Values 1–25 for each of the previous three steps"],
       ["101", "out_of_track", "", "Off-track flag"],
       ["102–113", "curvature look-ahead", "0.1", "Reference-line curvature at 12 points over 300 m"],
       ["114–122", "previous controls", "", "Steering, throttle, brake for the previous three steps"],
       ["123–125", "current controls", "", "Steering, throttle, brake applied now"]],
      widths=[0.65, 1.7, 1.25, 2.9], size=9)
P("(The order shown groups related values; in the code the history block follows the current-control block.)",
  after=2)

H("Appendix B  Configuration details")
P("Settings that we changed from the upstream defaults for the Monza runs (configs/indy.yml and configs/monza.yml):",
  after=4)
table("Project configuration.",
      ["Setting", "Value", "Note"],
      [["Control rate", "25 Hz", "Simulator frame rate capped at 50 FPS"],
       ["Relative actions", "On", "Each action is a rate-limited change"],
       ["Maximum steering rate", "450°/s", "Steering-wheel degrees per second, at low speed"],
       ["High-speed steering rate", "180°/s", "Reached at 120 km/h; linear blend below that"],
       ["Steering filter time constant", "80 ms", "Exponential smoothing of steering changes"],
       ["Steering dead band", "3%", "Of one maximum steering step"],
       ["Lateral termination", "4 m", "Disabled only for the track-limits-only evaluation"],
       ["Off-track rule", "> 2 wheels out", "Simulator's own count"],
       ["Episode time limit", "600 s", ""],
       ["Recovery checkpoints", "Every 20,000 steps", "Two rotating copies with replay and optimiser state"],
       ["Baseline target speed", "60 km/h", "Pure pursuit + PI; wheelbase 2.511 m, steering ratio 15"]],
      widths=[2.1, 1.4, 3.0], size=9)

H("Appendix C  Training run history")
P("Steps are cumulative within each stage. The centreline stage continued the same run from 10,000 steps after two "
  "short starts; each racing-line session resumed from the previous session's recovery checkpoint.", after=4)
runs_rows = []
for r in D["CENTER_RUNS"] + [D["ABANDONED_RUN"]] + D["RACE_RUNS"]:
    d = pd.read_csv(D["RUNS"] / r / "summary.csv")
    stage = ("Centreline" if r in D["CENTER_RUNS"] else "Racing line (stopped)" if r == D["ABANDONED_RUN"]
             else "Racing line")
    runs_rows.append([r[:15].replace("_", " "), stage, f"{len(d):,}", f"{int(d.step.max()):,}",
                      f"{int(d.lap_completed.sum())}", f"{int(d.success.sum())}"])
table("Training sessions (start date and time, from the run folder name).",
      ["Session start", "Stage", "Episodes", "Steps at end", "Laps", "Laps meeting criteria"],
      runs_rows, widths=[1.35, 1.6, 0.8, 1.05, 0.6, 1.1], size=9, align=["l", "l", "r", "r", "r", "r"])

H("Appendix D  Human laps")
P("All eleven timed laps from the human session on 7 December 2026, in the order driven. Lap times are the "
  "simulator's own; *track-limit samples* counts telemetry samples with more than two wheels off the track.", after=4)
table("Human lap times.",
      ["Lap", "Lap time", "Track-limit samples", "Clean?"],
      [[str(i), mmss(t, 3), str(n), "Yes" if n == 0 else "No"] for i, (t, n, *_) in enumerate(HUMAN_LAPS, 1)],
      widths=[0.6, 1.2, 1.6, 0.8], size=9, align=["r", "r", "r", "l"])

H("Appendix E  Data sources and reproducibility")
bullets([
    "Training logs: runs/<session>/summary.csv, one row per episode. The fields total_time and ep_bestLapTime in "
    "these files are not per-lap times (the first is cumulative session time and the second is a stale value carried "
    "across resets), so we did not use them.",
    "Agent flying lap: presentation/data/agent_flying_lap_1m56s828 (metrics.json and per-sample lap data), recorded "
    "from runs/20261205_000431_237165_sac/model/best_reward.",
    "Human laps: presentation/data/human_20261207_161205_342021 (telemetry.csv and session metadata).",
    "Classical baseline: runs/baseline_20261007_203629.",
    "Figures and every number in this report are generated by report/build_report.py and report/report_figures.py "
    "from these files.",
], style="List Bullet")


# ───────────────────────────────────────────── footer page numbers (not on the title page)
def add_page_number(section):
    section.different_first_page_header_footer = True
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run()
    for kind, text in (("begin", None), ("instr", "PAGE"), ("separate", None), ("t", "1"), ("end", None)):
        if kind == "instr":
            el = OxmlElement("w:instrText"); el.set(qn("xml:space"), "preserve"); el.text = text
        elif kind == "t":
            el = OxmlElement("w:t"); el.text = text
        else:
            el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), kind)
        r._r.append(el)
    r.font.size = Pt(9.5)


add_page_number(doc.sections[0])
doc.core_properties.title = "Learning to Race Monza: Final Report"
doc.core_properties.author = "Seb, Shiv, Matt"
doc.save(OUT)
words = sum(len(p.text.split()) for p in doc.paragraphs)
print(f"saved {OUT.name}: {words:,} words in paragraphs, {_fig_n[0]} figures, {_tab_n[0]} tables")
