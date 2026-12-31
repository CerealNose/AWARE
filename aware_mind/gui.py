"""AWARE Cognitive Laboratory: a window onto one running Mind. Everything shown is read from the Mind, its journal or saved results.

    python -m aware_mind.gui [--mind FOLDER] [--core FILE] [--results FOLDER] [--memory FOLDER] [--claims FOLDER] [--shots FOLDER [--visits N]]
    python -m aware_mind.gui [--place-reader FILE] [--fact-reader FILE] [--no-memory]    the living agent's memory, or one valley and none
    python -m aware_mind.gui --memory-shot FILE [--place N]     one picture of the memory screen
    python -m aware_mind.gui --claims-shot FILE [--region N] [--place N] [--after K]    one picture of the claims screen
"""
import argparse
import collections
import json
import pathlib
import subprocess
import sys
import time

import psutil
import pyqtgraph as pg
import torch
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import VERSION, language, learn, stage3b
from .life import Mind
from .memory import Store, knows, load_reader
from .semantic import NO_SWAP, Claims, evidence, rule_of_thumb, swapped
from .semantic import load_reader as load_claim_reader
from .together import ROUTES
from .world import ACTIONS, TRAIN, VIEW, R, Valley

W = QtWidgets
INK, DIM, BACK, PANE, LINE = "#e6e8ea", "#93a0ab", "#11161b", "#19212a", "#2c3742"
A, B, OK, BAD, SEEN, GUESS = "#e3aa45", "#58a9d6", "#76b88a", "#d9705f", "#aab6c0", "#b794d6"
SOURCE = {"observed": SEEN, "predicted": GUESS, "measured": OK, "built in": DIM}
STYLE = f"""
* {{ font-family: 'Segoe UI', 'DejaVu Sans'; font-size: 14px; color: {INK}; }}
QMainWindow, QWidget#page {{ background: {BACK}; }}
QFrame#pane {{ background: {PANE}; border: 1px solid {LINE}; border-radius: 4px; }}
QLabel {{ background: transparent; }} QLabel#head {{ font-size: 15px; font-weight: 600; }} QLabel#title {{ font-size: 24px; font-weight: 600; }} QLabel#dim {{ color: {DIM}; }} QLabel#big {{ font-size: 28px; font-weight: 300; }}
QListWidget#menu {{ background: {PANE}; border: none; border-right: 1px solid {LINE}; outline: 0; padding-top: 8px; }}
QListWidget#menu::item {{ padding: 11px 18px; }} QListWidget#menu::item:selected {{ background: #26323e; border-left: 3px solid {A}; }}
QPushButton {{ background: #26323e; border: 1px solid #3a4854; border-radius: 4px; padding: 8px 16px; }} QPushButton:hover {{ background: #30404e; }} QPushButton:focus, QLineEdit:focus, QComboBox:focus {{ border: 1px solid {A}; }} QPushButton:disabled {{ color: {DIM}; }}
QPushButton#stop {{ background: #6b2c25; border-color: {BAD}; }}
QLineEdit, QComboBox, QTextBrowser, QTableWidget, QSpinBox {{ background: #141b22; border: 1px solid {LINE}; border-radius: 4px; padding: 6px; }}
QComboBox QAbstractItemView {{ background: #141b22; }}
QTabWidget::pane {{ border: none; }} QTabBar::tab {{ background: {PANE}; color: {DIM}; border: 1px solid {LINE}; padding: 8px 18px; }} QTabBar::tab:selected {{ color: {INK}; border-bottom: 2px solid {A}; }}
QHeaderView::section {{ background: {PANE}; color: {DIM}; border: none; border-bottom: 1px solid {LINE}; padding: 6px; }}
QTableWidget {{ gridline-color: {LINE}; }}
"""
PARTS = [  # name, what is true today
    ("Perception", "Working", "learned"), ("Recurrent state (working memory)", "Working", "learned"), ("Action selection", "Working", "learned"), ("Prediction of view and outcome", "Working", "learned"),
    ("Journal", "Working", "programmed; the core cannot read it"), ("Language interface", "Working", "programmed; outside the core"), ("Episodic memory, kept by place", "Study only", "stage 3a; the living agent does not use it"), ("Semantic memory", "Study only", "stage 3b; the living agent does not use it"), ("Self-model", "Not built", "stage 5"),
    ("Metacognition", "Not built", "stage 6"), ("Curiosity and own goals", "Not built", "stage 7"), ("Internet research", "Not built", "stage 8"),
]


def parts(mind):
    """The dashboard's list, true of the agent on screen."""
    v = mind.visits
    if not v: return PARTS
    state = "Working" if v.on else "Switched off"
    used = {"Episodic memory, kept by place": "starts a return visit; reader from stage 3a", "Semantic memory": "starts a visit to a new place; reader from stage 3b"}
    if v.recall.by_agreement: used = {"Episodic memory, kept by place": "for places unlike their region; stage 3a", "Semantic memory": "for new and typical places; stage 3g"}
    return [(name, state, used[name]) if name in used else (name, status, note) for name, status, note in PARTS]


def label(text="", name="", wrap=False):
    x = W.QLabel(text); x.setObjectName(name); x.setWordWrap(wrap); x.setTextInteractionFlags(Qt.TextSelectableByMouse)
    return x


def pane(title, *items, note=""):
    f = W.QFrame(); f.setObjectName("pane"); v = W.QVBoxLayout(f); v.setContentsMargins(16, 12, 16, 14); v.setSpacing(8)
    v.addWidget(label(title, "head"))
    if note: v.addWidget(label(note, "dim", True))
    full = False
    for i in items:
        big = isinstance(i, (Grid, Bars, pg.PlotWidget, W.QAbstractScrollArea)) or isinstance(i, W.QHBoxLayout) and any(isinstance(i.itemAt(k), W.QVBoxLayout) for k in range(i.count()))
        v.addLayout(i, int(big)) if isinstance(i, W.QLayout) else v.addWidget(i, int(big))
        full |= big
    if not full: v.addStretch(1)
    return f


def table(heads, stretch=0):
    t = W.QTableWidget(0, len(heads)); t.setHorizontalHeaderLabels(heads); t.verticalHeader().hide(); t.setEditTriggers(W.QTableWidget.NoEditTriggers); t.setSelectionMode(W.QTableWidget.NoSelection); t.setFocusPolicy(Qt.NoFocus)
    t.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeToContents); t.horizontalHeader().setSectionResizeMode(stretch, W.QHeaderView.Stretch); t.horizontalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter); t.setWordWrap(True)
    return t


def fix(t, widths):
    """Set these columns' widths by hand: sizing to contents cut the words off on Windows."""
    for i, width in widths.items(): t.horizontalHeader().setSectionResizeMode(i, W.QHeaderView.Fixed); t.setColumnWidth(i, width)


def fill(t, rows, colours=None):
    t.setRowCount(len(rows))
    for i, r in enumerate(rows):
        for j, x in enumerate(r):
            c = W.QTableWidgetItem(str(x))
            if colours and colours.get((i, j)): c.setForeground(QtGui.QColor(colours[i, j]))
            t.setItem(i, j, c)


def chart(left, bottom, legend=False):
    p = pg.PlotWidget(background=PANE); p.showGrid(y=True, alpha=.15); p.setLabel("left", left); p.setLabel("bottom", bottom); p.setMouseEnabled(False, False); p.hideButtons(); p.setMenuEnabled(False)
    for a in ("left", "bottom"): p.getAxis(a).enableAutoSIPrefix(False)
    if legend: p.addLegend(offset=(-10, 10), labelTextColor=INK)
    return p


class Grid(W.QWidget):
    """Cells drawn with shape as well as colour: berry A is a disc, berry B a diamond."""
    def __init__(s, least=200): super().__init__(); s.cells, s.n, s.me, s.sight, s.wrong = [], 1, None, None, None; s.setMinimumSize(least, least)
    def show_cells(s, cells, n, me=None, sight=None, wrong=None): s.cells, s.n, s.me, s.sight, s.wrong = cells, n, me, sight, wrong; s.update()
    def paintEvent(s, _):
        q = QtGui.QPainter(s); q.setRenderHint(QtGui.QPainter.Antialiasing)
        u = min(s.width(), s.height()) / s.n; ox, oy = (s.width() - u * s.n) / 2, (s.height() - u * s.n) / 2
        for i, k in enumerate(s.cells):
            x, y = ox + i % s.n * u, oy + i // s.n * u
            r = QtCore.QRectF(x + 1, y + 1, u - 2, u - 2)
            q.fillRect(r, QtGui.QColor("#3d4a56" if k == 1 else "#141b22"))
            q.setPen(Qt.NoPen); m = r.adjusted(u * .22, u * .22, -u * .22, -u * .22)
            if k == 2: q.setBrush(QtGui.QColor(A)); q.drawEllipse(m)
            if k == 3: q.setBrush(QtGui.QColor(B)); c = m.center(); h = m.width() * .62; q.drawPolygon([c + QtCore.QPointF(0, -h), c + QtCore.QPointF(h, 0), c + QtCore.QPointF(0, h), c + QtCore.QPointF(-h, 0)])
            if s.wrong and s.wrong[i]: q.setBrush(Qt.NoBrush); q.setPen(QtGui.QPen(QtGui.QColor(BAD), 2)); q.drawRect(r.adjusted(2, 2, -2, -2))
        if s.me is not None:
            x, y = ox + s.me[1] * u, oy + s.me[0] * u
            q.setPen(QtGui.QPen(QtGui.QColor(INK), max(2, u * .08))); q.setBrush(QtGui.QColor(BACK)); q.drawEllipse(QtCore.QRectF(x + u * .2, y + u * .2, u * .6, u * .6))
            if s.sight: q.setBrush(Qt.NoBrush); q.setPen(QtGui.QPen(QtGui.QColor(INK), 1.5, Qt.DashLine)); d = s.sight * 2 + 1; q.drawRect(QtCore.QRectF(x - s.sight * u, y - s.sight * u, d * u, d * u))


class Bars(W.QWidget):
    def __init__(s): super().__init__(); s.rows = []; s.setMinimumHeight(210)
    def show_rows(s, rows): s.rows = rows; s.update()
    def paintEvent(s, _):
        q = QtGui.QPainter(s); n = max(1, len(s.rows)); h = s.height() / (n + .8); x0, w = 70, s.width() - 70
        q.setPen(QtGui.QColor(DIM)); c = w / 3
        for j, t in enumerate(("chosen with chance", "expects to be fed", "expects harm")): q.drawText(QtCore.QRectF(x0 + j * c, 0, c, h * .8), Qt.AlignLeft | Qt.AlignVCenter, t)
        for i, (name, v, on) in enumerate(s.rows):
            y = h * (i + .8); f = q.font(); f.setBold(on); q.setFont(f); q.setPen(QtGui.QColor(INK)); q.drawText(QtCore.QRectF(0, y, 66, h), Qt.AlignLeft | Qt.AlignVCenter, name)
            for j, (p, col) in enumerate(zip(v, (SEEN, OK, BAD))):
                b = c - 72; q.fillRect(QtCore.QRectF(x0 + j * c, y + h * .3, b, h * .4), QtGui.QColor("#141b22")); q.fillRect(QtCore.QRectF(x0 + j * c, y + h * .3, b * p, h * .4), QtGui.QColor(col))
                q.drawText(QtCore.QRectF(x0 + j * c + b + 6, y, 56, h), Qt.AlignLeft | Qt.AlignVCenter, f"{p:.0%}")


class Job(QtCore.QThread):
    done = QtCore.Signal(object)
    def __init__(s, work): super().__init__(); s.work = work
    def run(s):
        try: s.done.emit(s.work())
        except Exception as e: s.done.emit(e)


def gpu_line():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits", "-i", "0"], capture_output=True, text=True, timeout=6, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.strip().split("\n")[0].split(", ")
        return f"{r[0].replace('NVIDIA ', '')}: {r[1]}% busy, {int(r[2]) / 1024:.1f} of {int(r[3]) / 1024:.0f} GiB"
    except Exception: return "GPU: not readable"


def first_meals(core, h, n=200, rules=TRAIN):
    """Which kind the frozen network eats first in `n` layouts it has not seen, starting from the state `h` (one row, or None for blank)."""
    w = Valley(n, rules, 970_000)
    L = learn.live(core, w, rng=torch.Generator().manual_seed(970_007), h=None if h is None else h.expand(1, n, -1).contiguous())
    meal = L["ate"] > 0
    ate = meal.any(1)
    first = L["ate"][torch.arange(n), meal.float().argmax(1)][ate]
    return float((first == 2).float().mean()), float((first == 3).float().mean()), int(ate.sum())


class Window(W.QMainWindow):
    def __init__(s, mind, results, memory=None, claims=None):
        super().__init__()
        s.mind, s.results, s.face, s.jobs, s.t0 = mind, pathlib.Path(results), language.Interface(), set(), time.time()
        s.memory, s.root, s.loaded = pathlib.Path(memory) if memory else pathlib.Path(__file__).resolve().parents[1] / "results" / "mind_stage3", pathlib.Path(__file__).resolve().parents[1], {}
        s.claims = pathlib.Path(claims) if claims else s.root / "results" / "mind_stage3b"
        s.track = collections.deque(maxlen=400)
        s.setWindowTitle("AWARE Cognitive Laboratory"); s.resize(1920, 1080); s.setStyleSheet(STYLE)
        s.menu, s.pages = W.QListWidget(), W.QStackedWidget(); s.menu.setObjectName("menu"); s.menu.setFixedWidth(210)
        body = W.QWidget(); h = W.QHBoxLayout(body); h.setContentsMargins(0, 0, 0, 0); h.setSpacing(0); h.addWidget(s.menu); h.addWidget(s.pages, 1); s.setCentralWidget(body)
        for name, make in (("Dashboard", s._dashboard), ("Communication", s._talk), ("Neural activity", s._neural), ("Valley and decisions", s._valley), ("Experiments", s._experiments), ("Memory", s._memory), ("Language model", s._language), ("System controls", s._controls)):
            page = W.QWidget(); page.setObjectName("page"); v = W.QVBoxLayout(page); v.setContentsMargins(24, 18, 24, 20); v.setSpacing(14); v.addWidget(label(name, "title")); v.addLayout(make(), 1)
            s.pages.addWidget(page); s.menu.addItem(name)
        s.clock = QtCore.QTimer(s); s.clock.timeout.connect(s.tick)
        s.menu.currentRowChanged.connect(s.pages.setCurrentIndex); s.menu.currentRowChanged.connect(lambda *_: s.refresh()); s.menu.setCurrentRow(0)
        s.slow = QtCore.QTimer(s); s.slow.timeout.connect(s.machine); s.slow.start(4000); s.machine(); s.refresh()

    # --- running
    def tick(s): s.advance(); s.refresh()
    def advance(s):
        L = s.mind.tick(); s.track.append((L["step"], *L["expect"], L["cells"], int(s.mind.world.good[0]), s.mind.energy))
        if s.mind.steps % 2000 == 0: s.mind.save()
    def start(s): s.clock.start(int(1000 / s.speed.value())); s.refresh()
    def pause(s): s.clock.stop(); s.refresh()
    def job(s, work, then):
        j = Job(work); s.jobs.add(j); j.done.connect(then); j.finished.connect(lambda: s.jobs.discard(j)); j.start()
    def closeEvent(s, e):
        s.clock.stop()
        for j in list(s.jobs): j.wait(3000)
        s.mind.close(); e.accept()

    # --- screens
    def _dashboard(s):
        g = W.QGridLayout(); g.setSpacing(14)
        s.d_state, s.d_steps, s.d_meals, s.d_hit = (label("", "big") for _ in range(4))
        for i, (t, x, n) in enumerate((("State", s.d_state, "of this individual"), ("Lived", s.d_steps, "steps since birth"), ("Meals that fed it", s.d_meals, "in the last 200 steps"), ("Next view foreseen", s.d_hit, "cells right, last 200 steps"))): g.addWidget(pane(t, x, label(n, "dim")), 0, i)
        s.d_energy = chart("energy since birth", "step"); s.d_line = s.d_energy.plot(pen=pg.mkPen(OK, width=2)); g.addWidget(pane("Energy", s.d_energy), 1, 0, 1, 2)
        s.d_parts = table(["Part", "Status", "Note"], 2); s.shown_parts = None
        fix(s.d_parts, {0: 290, 1: 100})
        s.fill_parts(); g.addWidget(pane("Cognitive parts", s.d_parts), 1, 2, 2, 2)
        s.d_info, s.d_hw = label("", "", True), label("", "", True); g.addWidget(pane("Individual", s.d_info), 2, 0); g.addWidget(pane("Computer", s.d_hw), 2, 1); g.setRowStretch(1, 3); g.setRowStretch(2, 2)
        for c in range(4): g.setColumnStretch(c, 1)
        return g

    def fill_parts(s):
        rows = parts(s.mind)
        if rows != s.shown_parts: s.shown_parts = rows; fill(s.d_parts, rows, {(i, 1): OK if p[1] == "Working" else DIM for i, p in enumerate(rows)})

    def _talk(s):
        s.chat, s.say, s.send = W.QTextBrowser(), W.QLineEdit(), W.QPushButton("Send"); s.say.setPlaceholderText("Ask AWARE about its life, its choices or its limits"); s.say.returnPressed.connect(s.ask); s.send.clicked.connect(s.ask)
        s.t_model = label("", "dim", True)
        row = W.QHBoxLayout(); row.addWidget(s.say, 1); row.addWidget(s.send)
        ideas = W.QHBoxLayout()
        for q in ("Why did you do that?", "Which berry is good?", "How accurate are you?", "What have you learned?", "What can't you do?"): b = W.QPushButton(q); b.clicked.connect(lambda _=0, q=q: s.ask(q)); ideas.addWidget(b)
        key = label("Where each statement comes from:  " + "   ".join(f"<span style='color:{c}'>■ {k}</span>" for k, c in SOURCE.items()) + f"   <span style='color:{A}'>■ outside language model, not AWARE</span>")
        v = W.QVBoxLayout(); v.setSpacing(12); v.addWidget(s.t_model); v.addWidget(key); v.addWidget(s.chat, 1); v.addLayout(ideas); v.addLayout(row)
        return v

    def ask(s, text=None):
        q = text if isinstance(text, str) else s.say.text().strip()
        if not q: return
        s.say.clear(); s.send.setEnabled(False); s.chat.append(f"<p style='margin:14px 0 2px 0'><b>You</b><br>{html(q)}</p>")
        face = s.face
        def understood(r):
            if isinstance(r, Exception): r = (face._keywords(q), "keywords", type(r).__name__)
            topic, by, problem = r
            f = language.facts(s.mind, topic)  # read here, in the thread that owns the Mind
            s.job(lambda: face.word(q, topic, f, by, problem), s.answered)
        s.job(lambda: face.topic(q), understood)

    def answered(s, r):
        s.send.setEnabled(True)
        if isinstance(r, Exception): s.chat.append(f"<p style='color:{BAD}'>The reply failed: {type(r).__name__}</p>"); return
        t = f"<p style='margin:10px 0 2px 0'><b>AWARE</b><br>{html(r.text)}</p>"
        if r.facts and not r.wording.endswith("unedited"): t += "<p style='margin:2px 0 0 18px'>" + "<br>".join(f"<span style='color:{SOURCE[f.source]}'>■ {f.source}: {html(f.text)}</span>" for f in r.facts) + "</p>"
        elif r.facts: t += "<p style='margin:2px 0 0 18px'>" + " &nbsp; ".join(f"<span style='color:{SOURCE[k]}'>■ {k}</span>" for k in dict.fromkeys(f.source for f in r.facts)) + "</p>"
        t += f"<p style='margin:2px 0 0 18px;color:{DIM}'>Topic '{r.topic}', understood by {html(r.understood_by)}. Wording: {html(r.wording)}.{' ' + html(r.problem) + '.' if r.problem else ''}</p>"
        if r.outside_help: t += f"<p style='margin:6px 0 0 18px;color:{A}'>■ From {html(r.outside_source)}, not from AWARE and not checked: {html(r.outside_help)}</p>"
        s.chat.append(t); s.chat.verticalScrollBar().setValue(s.chat.verticalScrollBar().maximum()); s.mind.note("talk", json.dumps(r.as_dict()))

    def _neural(s):
        g = W.QGridLayout(); g.setSpacing(14); c = s.mind.core
        s.maps = []
        for i, (t, n) in enumerate((("Perception layer, now", c.width), ("Recurrent state, now", c.size))):
            p = chart("", ""); p.hideAxis("left"); p.hideAxis("bottom"); im = pg.ImageItem(axisOrder="row-major"); im.setColorMap(pg.ColorMap([0, .5, 1], ["#58a9d6", "#141b22", "#e3aa45"])); p.addItem(im); p.setAspectLocked(True); s.maps.append(im)
            g.addWidget(pane(t, p, note=f"{n} units. Amber is positive, blue negative."), 0, i)
        H = s.mind.training.get("history", [])
        def lines(p, keys, names, cols):
            for k, n, col in zip(keys, names, cols):
                if H: p.plot([h["steps"] / 1e6 for h in H], [h[k] for h in H], pen=pg.mkPen(col, width=2), name=n)
            return p
        g.addWidget(pane("Training: energy per life", lines(chart("energy", "million steps"), ["score"], [""], [OK])), 1, 0)
        g.addWidget(pane("Training: prediction loss", lines(chart("cross-entropy", "million steps", True), ["see", "feel"], ["next view", "outcome"], [GUESS, A])), 1, 1)
        g.addWidget(pane("Training: gradient size before clipping", lines(chart("norm", "million steps"), ["grad"], [""], [SEEN])), 1, 2)
        t = table(["Weights", "Count", "Size now"], 0); fix(t, {1: 96, 2: 96}); fill(t, [(n, f"{p.numel():,}", f"{float(p.detach().norm()):.2f}") for n, p in c.named_parameters() if p.ndim > 1]); g.addWidget(pane("Network", t, note=f"{c.parameters_count():,} weights in all. They were trained before this life and do not change now."), 0, 2)
        for k in range(3): g.setColumnStretch(k, 1)
        return g

    def _valley(s):
        s.v_map, s.v_see, s.v_guess, s.v_next, s.v_bars, s.v_text, s.v_rule, s.v_place = Grid(380), Grid(150), Grid(150), Grid(150), Bars(), label("", "", True), label("", "dim", True), label("", "", True)
        g = W.QGridLayout(); g.setSpacing(14); g.addWidget(pane("The valley", *([s.v_place] if s.mind.visits else []), s.v_map, s.v_rule, note="Disc: berry A. Diamond: berry B. AWARE sees only inside the dashed square."), 0, 0, 2, 1)
        views = W.QHBoxLayout()
        for t, x in (("Saw", s.v_see), ("Foresaw", s.v_guess), ("Then saw", s.v_next)): v = W.QVBoxLayout(); v.addWidget(label(t, "dim")); v.addWidget(x, 1); views.addLayout(v)
        g.addWidget(pane("Prediction of the next view", views, note="Red outlines mark cells it got wrong."), 0, 1)
        g.addWidget(pane("Last decision", s.v_text, s.v_bars), 0, 2)
        s.v_expect = chart("expected chance of being fed", "step", True); s.v_expect.setYRange(0, 1); s.v_a, s.v_b = s.v_expect.plot(pen=pg.mkPen(A, width=2), name="berry A"), s.v_expect.plot(pen=pg.mkPen(B, width=2, style=Qt.DashLine), name="berry B"); s.v_marks = []
        g.addWidget(pane("What it expects from each berry", s.v_expect, note="Vertical lines mark where a new visit began." if s.mind.visits else "Vertical lines mark the moments when the hidden rule changed or a new life began."), 1, 1, 1, 2)
        g.setColumnStretch(0, 5); g.setColumnStretch(1, 5); g.setColumnStretch(2, 5); g.setRowStretch(0, 1); g.setRowStretch(1, 1)
        return g

    def _experiments(s):
        g = W.QGridLayout(); g.setSpacing(14); f = s.results / "summary.json"
        if not f.exists(): g.addWidget(pane("Stage 1 results", label("No finished experiment was found. Run the stage 1 experiment to fill this screen.", "", True))); return g
        D = json.loads(f.read_text(encoding="utf8")); names = ["standard", "W0.1", "W0.03", "NoP"]; look = {"standard": (B, Qt.SolidLine), "W0.1": (A, Qt.SolidLine), "W0.03": (OK, Qt.DashLine), "NoP": (GUESS, Qt.DashDotLine), "no memory": (BAD, Qt.DotLine), "rules": (DIM, Qt.DashLine)}
        by = {}
        for h in D["hypotheses"]: by.setdefault((h["id"], h["claim"], h["needed"]), {})[h["config"]] = h
        t = table(["", "Claim", "Needed", *names], 2); t.horizontalHeader().setSectionResizeMode(1, W.QHeaderView.Stretch)
        for k in range(4): t.horizontalHeader().setSectionResizeMode(3 + k, W.QHeaderView.Stretch)
        fix(t, {0: 56})
        fill(t, [(*k, *(f"{v[n]['result']}\n{v[n]['found'].replace('; ', chr(10))}" for n in names)) for k, v in by.items()], {(i, 3 + j): OK if v[n]["result"] == "pass" else BAD for i, v in enumerate(by.values()) for j, n in enumerate(names)}); t.verticalHeader().setSectionResizeMode(W.QHeaderView.ResizeToContents)
        core = s.mind.training  # the table is stage 1's; a later core must not be labelled with a stage 1 name
        living = f" The core living in this laboratory is from stage 1b, version {core['version']}, seed {core['seed']}; the results on this screen are stage 1's." if "version" in core else f" Configuration living in this laboratory: {D['individual']['variant']}, seed {D['individual']['seed']}{'' if D['chosen'] else ' (none was validated)'}."
        g.addWidget(pane("Stage 1: what each configuration can do", t, note=D["note"] + living), 0, 0, 1, 2)
        p = chart("energy per life", "million training steps", True); top = 0
        for k in (*names, "no memory"): c = D["curves"][k]; top = c["steps"][-1]; p.plot(c["steps"], c["mean"], pen=pg.mkPen(look[k][0], width=2, style=look[k][1]), name=k)
        p.plot([0, top], [D["baselines"]["rules"]] * 2, pen=pg.mkPen(DIM, width=1.5, style=Qt.DashLine), name="hand-written"); p.getPlotItem().legend.setOffset((-10, -10))
        g.addWidget(pane("Learning, mean over seeds", p), 1, 0)
        p = chart("good berry chosen", "meals since the rule changed", True); p.setYRange(0, 1)
        for k in (*names, "no memory", "rules"): y = D["adaptation"][k]; p.plot(list(range(1, len(y) + 1)), y, pen=pg.mkPen(look[k][0], width=2, style=look[k][1]), name={"rules": "hand-written"}.get(k, k))
        p.getPlotItem().legend.setOffset((-10, -10)); g.addWidget(pane("Adapting to a change, new lives", p), 1, 1); g.setRowStretch(0, 7); g.setRowStretch(1, 4)
        return g

    def _memory(s):
        v, s.m_tabs = W.QVBoxLayout(), W.QTabWidget()
        tabs = [("This agent", s._own)] if s.mind.visits else []
        tabs += [("Places visited before (stage 3a)", s._stored), ("Places never visited (stage 3b)", s._claims)]
        s.claims_tab = len(tabs) - 1
        for name, make in tabs:
            page = W.QWidget(); page.setObjectName("page"); g = make(); g.setContentsMargins(0, 12, 0, 0); page.setLayout(g); s.m_tabs.addTab(page, name)
        s.m_tabs.setCurrentIndex(0)
        v.addWidget(s.m_tabs)
        return v

    def _own(s):
        g = W.QGridLayout(); g.setSpacing(14)
        s.o_now, s.o_size = label("", "", True), label("", "dim", True)
        s.o_by = table(["How the visit started", "Visits with a meal", "First meal fed it"], 0)
        s.o_visits = table(["Visit", "Place", "Region", "Been there", "Started from", "Meals", "First meal", "Energy", "Like its region"], 4)
        picks = ("A programmed rule picks what a visit starts from. A place that last showed what its region led one to expect starts from the region's meals, another visited place from its own, a new place from its region's. About one place in 8 is odd and breaks its region's rule; AWARE is never told which."
                 if s.mind.visits.recall.by_agreement else "A programmed rule picks what a visit starts from: this place's meals if it has any, otherwise what was eaten elsewhere in its region.")
        kept = " Only what was eaten and what each meal did is kept, never the hidden rule. Like its region: whether the place's latest meal was what the region's meals had led one to expect, as known now."
        g.addWidget(pane("Now", s.o_now, s.o_size), 0, 0)
        g.addWidget(pane("First meals, by how the visit started", s.o_by, note="Counted from this individual's own journal. It is not a controlled test."), 0, 1)
        g.addWidget(pane("Latest finished visits", s.o_visits, note=picks + kept), 1, 0, 1, 2)
        g.setColumnStretch(0, 2); g.setColumnStretch(1, 3); g.setRowStretch(0, 2); g.setRowStretch(1, 5)
        return g

    def show_own(s):
        m = s.mind; v = m.visits
        s.o_now.setText(s.place_line()); s.o_size.setText(f"{len(v.places)} places visited, {len(v.memory.store)} meals kept.")
        by = m.first_meals_by_start()
        fill(s.o_by, [(ROUTES[k].capitalize(), n, f"{fed} ({fed / n:.0%})" if n else "-") for k, (n, fed) in sorted(by.items())])
        made = m.visits_made()
        like = [v.standing(row[1]) for row in made]
        fill(s.o_visits, [(life, place + 1, region + 1, "yes" if back else "no", ROUTES[start], meals, "-" if first is None else "fed" if first > 0 else "harmed", f"{energy:+.1f}", "-" if same is None else "yes" if same else "no") for (life, place, region, back, start, meals, first, energy), same in zip(made, like)],
             {**{(i, 6): OK if row[6] is not None and row[6] > 0 else BAD for i, row in enumerate(made) if row[6] is not None}, **{(i, 8): BAD for i, same in enumerate(like) if same is False}})

    def place_line(s):
        v = s.mind.visits; h = v.here
        return f"Place {h['place'] + 1} in region {h['region'] + 1} ({'visited before' if h['returned'] else 'new'}). This visit started from: {ROUTES[h['route']]}." + ("" if v.on else " Memory is switched off.")

    def _stored(s):
        g = W.QGridLayout(); g.setSpacing(14)
        seeds = sorted(int(f.stem.split("_")[1]) for f in s.memory.glob("store_*.pt")) if s.memory.exists() else []
        s.m_done = True
        if not seeds: g.addWidget(pane("Stored meals", label("No stored meals were found. Run the stage 3 experiment to fill this screen.", "", True))); return g
        s.m_seed, s.m_place, s.m_go = W.QComboBox(), W.QSpinBox(), W.QPushButton("Show")
        s.m_seed.addItems([str(x) for x in seeds]); s.m_place.setRange(0, 1023); s.m_go.clicked.connect(s.show_place); s.m_place.editingFinished.connect(s.show_place)
        row = W.QHBoxLayout()
        for t, x in (("Network seed", s.m_seed), ("Place", s.m_place)): row.addWidget(label(t, "dim")); row.addWidget(x)
        row.addWidget(s.m_go); row.addStretch()
        s.m_meals = table(["Visit", "Step", "Berry", "Energy", "Shown to the reader"], 4)
        p = chart("", ""); p.hideAxis("left"); p.hideAxis("bottom"); s.m_state = pg.ImageItem(axisOrder="row-major"); s.m_state.setColorMap(pg.ColorMap([0, .5, 1], ["#58a9d6", "#141b22", "#e3aa45"])); p.addItem(s.m_state); p.setAspectLocked(True)
        s.m_does, s.m_rules = label("", "", True), table(["Pass rule", "Found", "Result"], 0)
        s.m_rules.horizontalHeader().setSectionResizeMode(1, W.QHeaderView.Fixed); s.m_rules.setColumnWidth(1, 200)
        g.addLayout(row, 0, 0, 1, 3)
        g.addWidget(pane("Stored meals of this place", s.m_meals, note="Newest first. Written by the program at each meal. It never records which berry is good."), 1, 0, 2, 1)
        g.addWidget(pane("Starting state the reader drew from them", p, note="192 values. Amber is positive, blue negative. With no meals it is exactly blank."), 1, 1)
        g.addWidget(pane("What the frozen network does from it", s.m_does, note="Measured when you press Show, on 200 layouts that were not used for scoring."), 1, 2)
        summary = s.memory / "summary.json"
        if summary.exists():
            rows = json.loads(summary.read_text(encoding="utf8"))["criteria"]
            fill(s.m_rules, [(r["id"], r["found"], r["result"]) for r in rows], {(i, 2): OK if r["result"] == "pass" else BAD for i, r in enumerate(rows)})
        g.addWidget(pane("Stage 3a results, five networks", s.m_rules, note=("This store is a study, kept apart from the living agent's own memory." if s.mind.visits else "This store is a study. The agent living on the other screens does not use it.") + ("" if summary.exists() else " No finished results were found.")), 2, 1, 1, 2)
        g.setColumnStretch(0, 4); g.setColumnStretch(1, 3); g.setColumnStretch(2, 3); g.setRowStretch(1, 3); g.setRowStretch(2, 2)
        s.show_place()
        return g

    def show_place(s):
        seed, place = int(s.m_seed.currentText()), s.m_place.value()
        if seed not in s.loaded:
            net = json.loads((s.root / "configs" / "mind_stage3.json").read_text(encoding="utf8"))["network"].format(seed=seed)
            s.loaded[seed] = (learn.load(s.root / net)[0], load_reader(s.memory / f"reader_{seed}.pt")[0], Store.load(s.memory / f"store_{seed}.pt"))
        core, reader, store = s.loaded[seed]
        rows = store.rows
        at = (rows["place"] == place).nonzero()[:, 0].tolist()
        at.sort(key=lambda i: (int(rows["life"][i]), int(rows["step"][i])), reverse=True)
        fill(s.m_meals, [(int(rows["life"][i]), int(rows["step"][i]), "A" if int(rows["berry"][i]) == 2 else "B", f"{float(rows['outcome'][i]):+.1f}", "yes" if k < reader.k else "") for k, i in enumerate(at)],
             {(k, 3): OK if float(rows["outcome"][i]) > 0 else BAD for k, i in enumerate(at)})
        meals = store.recent(torch.tensor([place]), reader.k)
        with torch.no_grad(): h = reader(meals)
        s.m_state.setImage(h[0, 0].reshape(-1, 16).numpy(), levels=(-1, 1))
        says = {2: "berry A feeds", 3: "berry B feeds", 0: "nothing"}[int(knows(meals)[0])]
        s.m_go.setEnabled(False); s.m_done = False; s.m_does.setText("Measuring.")
        def then(r):
            s.m_go.setEnabled(True); s.m_done = True
            if isinstance(r, Exception): s.m_does.setText(f"The trial lives failed: {type(r).__name__}"); return
            (a, b, n), (a0, b0, n0) = r
            s.m_does.setText(f"<b>First meal, starting from the reader's state</b><br>berry A {a:.0%}, berry B {b:.0%} ({n} of 200 ate)<br><br><b>First meal, starting blank</b><br>berry A {a0:.0%}, berry B {b0:.0%} ({n0} of 200 ate)<br><br><b>The latest stored meal alone says</b><br>{says} (a fixed rule in the program, not the agent)")
        s.job(lambda: (first_meals(core, h), first_meals(core, None)), then)

    def _claims(s):
        g = W.QGridLayout(); g.setSpacing(14)
        s.c_done, s.c_loaded, s.c_asked = True, {}, 0
        seeds = sorted(int(f.stem.split("_")[1]) for f in s.claims.glob("claims_*_changed.pt")) if s.claims.exists() else []
        if not seeds: g.addWidget(pane("Claims", label("No claims were found. Run the stage 3b experiment to fill this screen.", "", True))); return g
        c = s.c_conf = json.loads(stage3b.CONFIG.read_text(encoding="utf-8"))
        s.c_seed, s.c_region, s.c_place, s.c_when, s.c_go = W.QComboBox(), W.QSpinBox(), W.QSpinBox(), W.QComboBox(), W.QPushButton("Show")
        s.c_seed.addItems([str(x) for x in seeds]); s.c_region.setRange(0, c["regions"] - 1); s.c_place.setRange(0, c["new"] - 1)
        s.c_when.addItem("Before any reversal", -1); s.c_when.addItem("Rule just reversed, nothing seen since", 0)
        for k in c["after_change"]: s.c_when.addItem(f"{k} visits after the reversal", k)
        s.c_go.clicked.connect(s.show_claims); s.c_when.currentIndexChanged.connect(lambda *_: s.show_claims()); s.c_seed.currentIndexChanged.connect(lambda *_: s.show_claims())
        s.c_region.editingFinished.connect(s.show_claims); s.c_place.editingFinished.connect(s.show_claims)
        row = W.QHBoxLayout()
        for t, x in (("Network seed", s.c_seed), ("Region", s.c_region), ("Place never visited", s.c_place), ("Claims as they stood", s.c_when)): row.addWidget(label(t, "dim")); row.addWidget(x)
        row.addWidget(s.c_go); row.addStretch()
        s.c_claims = table(["Trait", "Value", "A fed", "A harmed", "B fed", "B harmed", "Reader's trust"], 1)
        s.c_claims.horizontalHeader().setSectionResizeMode(0, W.QHeaderView.Fixed); s.c_claims.setColumnWidth(0, 92)  # room for "Trait 1" with its padding
        s.c_meals, s.c_behind = table(["Visit", "That place's traits", "Berry", "Energy", "Counts for"], 1), label("", "dim", True)
        p = chart("", ""); p.hideAxis("left"); p.hideAxis("bottom"); s.c_state = pg.ImageItem(axisOrder="row-major"); s.c_state.setColorMap(pg.ColorMap([0, .5, 1], ["#58a9d6", "#141b22", "#e3aa45"])); p.addItem(s.c_state); p.setAspectLocked(True)
        s.c_does, s.c_rules = label("", "", True), table(["Pass rule", "Found", "Result"], 0)
        s.c_rules.horizontalHeader().setSectionResizeMode(1, W.QHeaderView.Fixed); s.c_rules.setColumnWidth(1, 340)
        s.c_rules.verticalHeader().setMinimumSectionSize(22); s.c_rules.verticalHeader().setDefaultSectionSize(24)  # all six rules in view
        g.addLayout(row, 0, 0, 1, 3)
        g.addWidget(pane("Claims about this region's traits", s.c_claims, note=f"Meals counted by the program. A meal counts half as much for every {c['half_life']} visits made to its region since: a fixed setting, not learned."), 1, 0)
        g.addWidget(pane("Evidence: the meals behind one claim", s.c_behind, s.c_meals), 2, 0)
        g.addWidget(pane("Starting state the reader drew", p, note="192 values. Amber is positive, blue negative. With no claims it is exactly blank."), 1, 1)
        g.addWidget(pane("What the frozen network does from it", s.c_does, note="Measured when you press Show, on 200 layouts that were not used for scoring."), 1, 2)
        summary = s.claims / "summary.json"
        if summary.exists():
            rows = json.loads(summary.read_text(encoding="utf8"))["criteria"]
            fill(s.c_rules, [(r["id"], r["found"], r["result"]) for r in rows], {(i, 2): OK if r["result"] == "pass" else BAD for i, r in enumerate(rows)})
        g.addWidget(pane("Stage 3b results, five networks", s.c_rules, note=("These claims are a study, kept apart from the living agent's own memory." if s.mind.visits else "These claims are a study. The agent living on the other screens does not use them.") + ("" if summary.exists() else " No finished results were found.")), 2, 1, 1, 2)
        g.setColumnStretch(0, 5); g.setColumnStretch(1, 3); g.setColumnStretch(2, 3); g.setRowStretch(1, 1); g.setRowStretch(2, 1)
        s.show_claims()
        return g

    def show_claims(s):
        seed, region, c, when = int(s.c_seed.currentText()), s.c_region.value(), s.c_conf, s.c_when.currentData()
        if seed not in s.c_loaded:
            _, rule, _, new, _ = stage3b.regions_for(seed, c)
            s.c_loaded[seed] = (learn.load(s.root / c["network"].format(seed=seed))[0], load_claim_reader(s.claims / f"reader_{seed}.pt")[0], Claims.load(s.claims / f"claims_{seed}.pt"), Claims.load(s.claims / f"claims_{seed}_changed.pt"), rule, new)
        core, reader, first, later, rule, new = s.c_loaded[seed]
        claims = later.before(c["visited"] + when) if when > 0 else first
        at = region * c["new"] + s.c_place.value()
        traits, counts = new["traits"][at].tolist(), claims.counts(c["regions"], c["half_life"])
        x = evidence(counts, new["region"][at:at + 1], new["traits"][at:at + 1])
        with torch.no_grad(): h, trust = reader(x), reader.leaned(x)[0]
        word, rows, colours = ("no", "yes"), [], {}
        for i in range(3):
            for v in (0, 1):
                n = counts[region, i, v].tolist()
                if traits[i] == v: colours[len(rows), 1] = A
                for j in range(4):
                    if n[j] >= .05: colours[len(rows), 2 + j] = OK if j % 2 == 0 else BAD
                rows.append((f"Trait\u00a0{i + 1}" if v == 0 else "", word[v] + (", as this place" if traits[i] == v else ""), *(f"{y:.1f}" for y in n), f"{float(trust[i]):.0%}" if v == 0 else ""))
        fill(s.c_claims, rows, colours)
        top = int(trust.argmax())
        r = claims.rows
        here = ((r["region"] == region) & (r[f"t{top}"] == traits[top])).nonzero()[:, 0].tolist()
        here.sort(key=lambda i: int(r["visit"][i]), reverse=True)
        latest = max((int(y) for y in r["visit"][r["region"] == region]), default=0)
        fill(s.c_meals, [(int(r["visit"][i]) + 1, " / ".join(word[int(r[f"t{j}"][i])] for j in range(3)), "A" if int(r["berry"][i]) == 2 else "B", f"{float(r['outcome'][i]):+.1f}", f"{.5 ** ((latest - int(r['visit'][i])) / c['half_life']):.2f}") for i in here],
             {(k, 3): OK if float(r["outcome"][i]) > 0 else BAD for k, i in enumerate(here)})
        s.c_behind.setText(f"Region {region}, trait {top + 1} = {word[traits[top]]}, the one the reader trusted most: {len(here)} stored meals, newest first.")
        s.c_state.setImage(h[0, 0].reshape(-1, 16).numpy(), levels=(-1, 1))
        says = {2: "berry A feeds", 3: "berry B feeds", 0: "the counts do not say"}[int(rule_of_thumb(x)[0])]
        now = swapped(rule) if when >= 0 else rule
        value = traits[int(now["trait"][region])]
        fed = int(now["first"][region]) if value == 0 else 5 - int(now["first"][region])
        truth = f"trait {int(now['trait'][region]) + 1} decides, and here berry {'A' if fed == 2 else 'B'} feeds"
        s.c_asked += 1; asked = s.c_asked
        s.c_go.setEnabled(False); s.c_done = False; s.c_does.setText("Measuring.")
        def then(result):
            if asked != s.c_asked: return
            s.c_go.setEnabled(True); s.c_done = True
            if isinstance(result, Exception): s.c_does.setText(f"The trial lives failed: {type(result).__name__}"); return
            (a, b, n), (a0, b0, n0) = result
            s.c_does.setText(f"<b>First meal, starting from the reader's state</b><br>berry A {a:.0%}, berry B {b:.0%} ({n} of 200 ate)<br><br><b>First meal, starting blank</b><br>berry A {a0:.0%}, berry B {b0:.0%} ({n0} of 200 ate)<br><br><b>A plain counting rule says</b><br>{says} (a program, not the agent)<br><br><b>The truth, never given to reader or agent</b><br>{truth}")
        s.job(lambda: (first_meals(core, h, rules=NO_SWAP), first_meals(core, None, rules=NO_SWAP)), then)

    def _language(s):
        s.l_kind, s.l_model, s.l_url, s.l_key = W.QComboBox(), W.QComboBox(), W.QLineEdit("http://127.0.0.1:11434"), W.QLineEdit(); s.l_kind.addItems(language.BACKENDS); s.l_model.setEditable(True); s.l_key.setPlaceholderText("name of an environment variable, for example ANTHROPIC_API_KEY")
        s.l_away, s.l_help, s.l_out = W.QCheckBox("Allow a model that sends my messages off this computer"), W.QCheckBox("When AWARE does not know, also show the model's own answer, marked as not AWARE's"), label("No language model is connected. Replies are AWARE's facts, unedited.", "", True)
        f = W.QFormLayout(); f.setSpacing(12)
        for t, x in (("Provider", s.l_kind), ("Model", s.l_model), ("Address", s.l_url), ("Key", s.l_key)): f.addRow(label(t, "dim"), x)
        a, b = W.QPushButton("List local models"), W.QPushButton("Connect and test"); a.clicked.connect(s.list_models); b.clicked.connect(s.connect); s.l_kind.currentTextChanged.connect(lambda k: s.l_url.setText({"Ollama": "http://127.0.0.1:11434", "OpenAI-compatible": "http://127.0.0.1:8080", "Anthropic": "https://api.anthropic.com"}.get(k, "")))
        row = W.QHBoxLayout(); row.addWidget(a); row.addWidget(b); row.addStretch()
        why = label("The language model is a translator. It sorts your message into one of nine topics, and may reword facts that AWARE supplies. Wording with new numbers or claims of feeling is discarded. It cannot read or change AWARE's state, and changing it does not affect AWARE's identity or records.", "", True)
        h = W.QHBoxLayout(); h.setSpacing(14); h.addWidget(pane("Connection", f, s.l_away, s.l_help, row, s.l_out, note="Keys are read from the environment variable when used. They are never saved or shown."), 1); h.addWidget(pane("What it may do", why), 1); v = W.QVBoxLayout(); v.addLayout(h); v.addStretch()
        return v

    def list_models(s):
        def then(r):
            if isinstance(r, Exception): s.l_out.setText("Ollama did not answer on this computer."); return
            s.l_kind.setCurrentText("Ollama"); s.l_model.clear(); s.l_model.addItems(sorted(r, key=lambda m: "cloud" in m)); s.l_out.setText(f"{len(r)} models found. Names ending in 'cloud' send messages off this computer.")
        s.job(lambda: language.Ollama("").models(), then)

    def connect(s, *_):
        k = s.l_kind.currentText()
        if k == "none": s.face = language.Interface(); s.l_out.setText("No language model is connected. Replies are AWARE's facts, unedited."); s.refresh(); return
        m = language.BACKENDS[k](s.l_model.currentText().strip(), s.l_url.text().strip(), key_variable=s.l_key.text().strip())
        if not m.local and not s.l_away.isChecked(): s.l_out.setText("Not connected. This model would send your messages off this computer. Tick the box above to allow that."); return
        s.l_out.setText("Testing."); t = time.time()
        def then(r):
            if isinstance(r, Exception): s.l_out.setText(f"Not connected: {type(r).__name__}. {str(r)[:120]}"); return
            s.face = language.Interface(m, s.l_help.isChecked()); s.l_out.setText(f"Connected to {m.name} in {time.time() - t:.1f} s."); s.refresh()
        s.job(lambda: m.chat("Reply with the word ready.", "Test"), then)

    def _controls(s):
        s.speed, s.threads = W.QSpinBox(), W.QSpinBox(); s.speed.setRange(1, 50); s.speed.setValue(5); s.threads.setRange(1, psutil.cpu_count()); s.threads.setValue(torch.get_num_threads()); s.threads.valueChanged.connect(torch.set_num_threads)
        s.speed.valueChanged.connect(lambda v: s.clock.isActive() and s.clock.start(int(1000 / v))); s.c_out = label("", "", True)
        def b(t, f, name=""): x = W.QPushButton(t); x.setObjectName(name); x.clicked.connect(lambda: (f(), s.refresh())); return x
        def saved(): s.mind.save(); s.mind.save(f"checkpoint_{s.mind.steps}.pt"); s.c_out.setText(f"Saved at step {s.mind.steps:,}.")
        def back(): s.pause(); s.mind.restore(); s.track.clear(); s.c_out.setText(f"Restored the last saved state, step {s.mind.steps:,}. Later records were removed from the journal.")
        def fresh(): s.mind.new_life(); s.c_out.setText("A new visit began." if s.mind.visits else "A new life began in a new valley. Identity and journal are kept.")
        def halt(): s.clock.stop(); s.c_out.setText("Stopped at once. Nothing was saved after the last checkpoint.")
        r1, r2, r3 = W.QHBoxLayout(), W.QHBoxLayout(), W.QHBoxLayout()
        for x in (b("Start", s.start), b("Pause", s.pause), b("One step", s.advance), b("Emergency stop", halt, "stop")): r1.addWidget(x)
        for x in (b("Save checkpoint", saved), b("Restore last save", back), b("Start a new life", fresh)): r2.addWidget(x)
        f = W.QFormLayout(); f.setSpacing(12); f.addRow(label("Steps a second", "dim"), s.speed); f.addRow(label("Processor threads", "dim"), s.threads); r3.addLayout(f); r3.addStretch()
        v = W.QVBoxLayout(); v.setSpacing(14); v.addWidget(pane("Running", r1, note="Closing the window saves the state. AWARE continues from there next time.")); v.addWidget(pane("State", r2))
        s.c_memory = None
        if s.mind.visits:
            s.c_memory = W.QCheckBox("Use memory at the start of each visit"); s.c_memory.setChecked(s.mind.visits.on); s.c_memory.toggled.connect(lambda on: (s.mind.use_memory(on), s.refresh()))
            v.addWidget(pane("Memory", s.c_memory, note="The off switch. It takes effect at the next visit. Meals are still kept while it is off.")); v.addWidget(pane("Limits", r3, note="The running agent uses the processor only. It has no access to files, the internet or other programs.")); v.addWidget(s.c_out); v.addStretch()
        return v

    # --- refreshing: only the visible screen is redrawn
    def machine(s):
        def then(r): s.hw = r if isinstance(r, str) else ""; m = psutil.virtual_memory(); s.d_hw.setText(f"Processor: {psutil.cpu_percent():.0f}% busy\nMemory: {m.used / 2**30:.1f} of {m.total / 2**30:.0f} GiB\nThis program: {psutil.Process().memory_info().rss / 2**30:.2f} GiB\n{s.hw}")
        s.job(gpu_line, then)

    def refresh(s):
        m, L, i = s.mind, s.mind.last, s.pages.currentIndex()
        if i == 0:
            r = m.recent(); s.d_state.setText("Running" if s.clock.isActive() else "Paused"); s.d_steps.setText(f"{m.steps:,}"); s.d_meals.setText(f"{r['fed']} of {r['meals']}"); s.d_hit.setText(f"{r['cells']:.0%}")
            memory = f"\nMemory {'on' if m.visits.on else 'off'}: {len(m.visits.places)} places, {len(m.visits.memory.store)} meals" if m.visits else ""
            s.d_info.setText(f"{m.identity['name']}, born {m.identity['born'][:10]}\nLife {m.lives:,}{memory}\nObjective: none of its own. It was trained to gain energy.\nLanguage model: {s.face.model.name}\nOpen for {int(time.time() - s.t0) // 60} min")
            s.fill_parts()
            if s.track: s.d_line.setData([t[0] for t in s.track], [t[5] for t in s.track])
        if i == 5 and m.visits: s.show_own()
        if i == 7 and s.c_memory: s.c_memory.blockSignals(True); s.c_memory.setChecked(m.visits.on); s.c_memory.blockSignals(False)
        if i == 3 and m.visits: s.v_place.setText(s.place_line())
        if i == 1: s.t_model.setText(f"Language model: {s.face.model.name}. " + ("Replies are AWARE's facts, unedited." if s.face.model.name == "none" else "It may reword AWARE's facts, which are shown under each reply."))
        if i == 2 and L:
            for im, x in zip(s.maps, (L["perception"], L["state"])): t = torch.tensor(x); w = 16; im.setImage(t.reshape(-1, w).numpy(), levels=(-1, 1))
        if i == 3 and L:
            w = m.world; n = w.rules.size + 2; g = w.grid[0, R - 1:-R + 1, R - 1:-R + 1].flatten().tolist(); s.v_map.show_cells(g, n, [int(p) - R + 1 for p in w.pos[0]], R)
            s.v_see.show_cells(L["view"], VIEW, (R, R)); s.v_guess.show_cells(L["foreseen"], VIEW, (R, R), wrong=[a != b for a, b in zip(L["foreseen"], L["after"])]); s.v_next.show_cells(L["after"], VIEW, (R, R))
            s.v_text.setText(f"Step {L['moment']} of life {L['life']}: {L['action']}. " + (f"Ate {L['ate']}, energy {L['energy']:+.1f}." if L["ate"] else "Ate nothing."))
            s.v_bars.show_rows([(a, (L["chances"][k], L["outcomes"][k][2], L["outcomes"][k][0]), a == L["action"]) for k, a in enumerate(ACTIONS)])
            odd = " This place is odd: its region's rule says otherwise." if m.visits and m.visits.places[m.visits.here["place"]].get("odd") else ""
            s.v_rule.setText(f"Hidden from AWARE: berry {'A' if int(w.good[0]) == 2 else 'B'} feeds it now, the other harms it.{odd}"); t = list(s.track)
            if t:
                x = [k[0] for k in t]; s.v_a.setData(x, [k[1] for k in t]); s.v_b.setData(x, [k[2] for k in t])
                for k in s.v_marks: s.v_expect.removeItem(k)
                s.v_marks = [pg.InfiniteLine(q[0], pen=pg.mkPen(DIM, width=1)) for p, q in zip(t, t[1:]) if p[4] != q[4] or (q[0] - 1) % w.rules.life == 0]
                for k in s.v_marks: s.v_expect.addItem(k)


def html(t): return t.replace("&", "&amp;").replace("<", "&lt;").replace("\n", "<br>")


def shots(app, win, folder, model, visits=0):
    """Real screenshots of the running program, taken by the program itself."""
    folder = pathlib.Path(folder); folder.mkdir(parents=True, exist_ok=True)
    def wait(f, most=90):
        t = time.time()
        while not f() and time.time() - t < most: app.processEvents(); time.sleep(.02)
    while win.mind.visits and win.mind.lives <= visits: win.advance()
    for _ in range(330): win.advance()
    win.start(); wait(lambda: False, 5)
    if model:
        win.list_models(); wait(lambda: win.l_model.count() > 0, 10); win.l_model.setCurrentText(model); win.l_help.setChecked(True); win.connect(); wait(lambda: win.face.model.name == model or "Not connected" in win.l_out.text(), 120)
    for q in ("Which berry should you eat right now?", "Why did you make that last move?", "Are you conscious?", "What is the capital of France?"): win.ask(q); wait(lambda: win.send.isEnabled(), 120)
    for i, n in ((0, "01-dashboard"), (1, "02-communication"), (2, "03-neural-activity"), (3, "04-virtual-environment"), (4, "11-experiment-results"), (5, "15-memory"), (6, "13-language-settings"), (7, "14-system-controls")):
        win.menu.setCurrentRow(i)
        if i == 5 and win.mind.visits: win.m_tabs.setCurrentIndex(win.claims_tab - 1)  # 15 shows the stage 3a study; the agent's own memory is 17
        wait(lambda: win.m_done, 30); wait(lambda: False, 1.5); win.grab().save(str(folder / f"{n}.png"))
    # the memory screen's first tab is the agent's own when it has memory; the two studies follow
    if hasattr(win, "c_go"):
        win.menu.setCurrentRow(5); win.m_tabs.setCurrentIndex(win.claims_tab); wait(lambda: win.c_done, 60); wait(lambda: False, 1.5); win.grab().save(str(folder / "16-claims.png"))
    if win.mind.visits:
        win.menu.setCurrentRow(5); win.m_tabs.setCurrentIndex(0); wait(lambda: False, 1.5); win.grab().save(str(folder / "17-own-memory.png"))
    (folder / "chat.txt").write_text(win.chat.toPlainText(), encoding="utf8")
    win.close()


def memory_shot(app, win, path, place):
    """One real screenshot of the memory screen, taken by the program itself."""
    win.menu.setCurrentRow(5); win.m_tabs.setCurrentIndex(win.claims_tab - 1)
    if hasattr(win, "m_place"): win.m_place.setValue(place); win.show_place()
    t = time.time()
    while (not win.m_done or time.time() - t < 2) and time.time() - t < 90: app.processEvents(); time.sleep(.02)
    path = pathlib.Path(path); path.parent.mkdir(parents=True, exist_ok=True); win.grab().save(str(path))
    win.close()


def claims_shot(app, win, path, region, place, after):
    """One real screenshot of the claims screen, taken by the program itself."""
    win.menu.setCurrentRow(5); win.m_tabs.setCurrentIndex(win.claims_tab)
    if hasattr(win, "c_go"):
        win.c_region.setValue(region); win.c_place.setValue(place); win.c_when.setCurrentIndex(win.c_when.findData(after)); win.show_claims()
    t = time.time()
    while not win.c_done and time.time() - t < 90: app.processEvents(); time.sleep(.02)
    t = time.time()
    while time.time() - t < 2: app.processEvents(); time.sleep(.02)  # let the window lay out the text that has just arrived
    path = pathlib.Path(path); path.parent.mkdir(parents=True, exist_ok=True); win.grab().save(str(path))
    win.close()


def main():
    p = argparse.ArgumentParser(); root = pathlib.Path(__file__).resolve().parents[1]
    p.add_argument("--mind", default=root / "mind_state_b"); p.add_argument("--core", default=root / "results" / "mind_stage1b" / "core.pt"); p.add_argument("--results", default=root / "results" / "mind_stage1"); p.add_argument("--shots"); p.add_argument("--model", default=""); p.add_argument("--memory", default=root / "results" / "mind_stage3"); p.add_argument("--memory-shot"); p.add_argument("--place", type=int, default=0)
    p.add_argument("--claims", default=root / "results" / "mind_stage3b"); p.add_argument("--claims-shot"); p.add_argument("--region", type=int, default=0); p.add_argument("--after", type=int, default=-1)
    p.add_argument("--place-reader", default=root / "results" / "mind_stage3" / "reader_11.pt"); p.add_argument("--fact-reader", default=root / "results" / "mind_stage3g" / "reader_11.pt"); p.add_argument("--no-memory", action="store_true"); p.add_argument("--visits", type=int, default=0)
    a = p.parse_args(); app = W.QApplication(sys.argv[:1]); app.setApplicationName(f"AWARE Cognitive Laboratory {VERSION}"); pg.setConfigOptions(antialias=True, foreground=DIM); torch.set_num_threads(2)
    readers = (a.place_reader, a.fact_reader)
    if a.no_memory or not all(pathlib.Path(f).exists() for f in readers): readers = None
    win = Window(Mind(a.mind, a.core, readers=readers), a.results, a.memory, a.claims); win.show()
    if a.claims_shot: claims_shot(app, win, a.claims_shot, a.region, a.place, a.after); return
    if a.memory_shot: memory_shot(app, win, a.memory_shot, a.place); return
    if a.shots: shots(app, win, a.shots, a.model, a.visits); return
    sys.exit(app.exec())


if __name__ == "__main__": main()
