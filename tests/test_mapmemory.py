"""Stage 3h: the map must hold only what the agent has seen, and hold it in the right place."""
import subprocess

import pytest
import torch

from aware_mind import learn, stage3h
from aware_mind.mapmemory import EMPTY, MID, SIDE, UNKNOWN, WALL, MapCore, MapMaze, believe, fair_moves
from aware_mind.maze import Maze, Walls
from aware_mind.world import OBS, R

A, B = 3, 4  # a berry as the map writes it


def roam(w, steps, seed=3):
    """Random moves; yields after each one."""
    rng = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        w.step(torch.randint(0, 5, (w.n,), generator=rng))
        yield


def test_every_remembered_cell_matches_the_valley():
    w = MapMaze(64, Walls(), seed=1)
    off = torch.arange(SIDE) - MID
    for _ in roam(w, 199):
        y, x = w.pos[:, 0, None] + off, w.pos[:, 1, None] + off
        inside = ((y >= 0) & (y < w.w))[:, :, None] & ((x >= 0) & (x < w.w))[:, None, :]
        true = w.grid[w.row[:, None, None], y.clamp(0, w.w - 1)[:, :, None], x.clamp(0, w.w - 1)[:, None, :]]
        m, known = w.map.cells, w.map.cells > UNKNOWN
        assert inside[known].all()
        assert ((m == WALL) == (true == 1))[known].all()  # walls are always right
        berry = (m == 3) | (m == 4)
        assert (true == m - 1)[berry].all()  # a remembered berry is still there, and of that kind
        assert (true != 1)[m == EMPTY].all()
        near = slice(MID - R, MID + R + 1)
        assert torch.equal(m[:, near, near].flatten(1), w.view() + 1)  # what is in view is written exactly
    assert (w.map.cells > UNKNOWN).sum((1, 2)).float().mean() > 60  # it does keep more than one view


def test_twin_holds_only_the_current_view():
    w = MapMaze(16, Walls(), seed=2, keep=False)
    for _ in roam(w, 50):
        assert ((w.map.cells > UNKNOWN).sum((1, 2)) == 25).all()


def test_the_valley_is_unchanged():
    a, b = Maze(32, Walls(), seed=5), MapMaze(32, Walls(), seed=5)
    rng = torch.Generator().manual_seed(1)
    for _ in range(100):
        act = torch.randint(0, 5, (32,), generator=rng)
        oa, ra, ea, _ = a.step(act)
        ob, rb, eb, _ = b.step(act)
        assert torch.equal(oa, ob[:, :OBS]) and torch.equal(ra, rb) and torch.equal(ea, eb) and torch.equal(a.grid, b.grid)


def blank(w):
    w.map.cells = torch.full_like(w.map.cells, EMPTY)
    return w.map.cells


def test_fair_helper_heads_for_a_remembered_good_berry():
    w = MapMaze(4, Walls(), seed=0)
    m = blank(w)
    m[:, MID, MID + 3] = A
    assert fair_moves(w, torch.full((4,), 2)).tolist() == [[False, False, False, True, False]] * 4  # right
    m[:, MID, MID + 1] = WALL
    assert fair_moves(w, torch.full((4,), 2)).tolist() == [[True, True, False, False, False]] * 4  # round the wall
    assert fair_moves(w, torch.zeros(4, dtype=torch.long)).all()  # no belief yet: all moves
    assert fair_moves(w, torch.full((4,), 3)).all()  # no berry of the believed kind: all moves
    m[:, MID, MID + 1] = B
    assert fair_moves(w, torch.full((4,), 2)).tolist() == [[True, True, False, False, False]] * 4  # round the other kind too


def test_fair_helper_uses_only_the_map_and_the_belief():
    w = MapMaze(64, Walls(), seed=4)
    for _ in roam(w, 30): pass
    belief = torch.randint(2, 4, (64,), generator=torch.Generator().manual_seed(0))
    before = fair_moves(w, belief)
    w.good, w.grid = 5 - w.good, torch.zeros_like(w.grid)  # the truth changes; nothing the agent holds does
    assert torch.equal(before, fair_moves(w, belief))


def test_belief_follows_meals():
    ate, out = torch.tensor([0, 2, 2, 3]), torch.tensor([0., 1., -.5, -.5])
    assert believe(torch.tensor([3, 0, 0, 3]), ate, out).tolist() == [3, 2, 3, 2]


def test_map_core_trains_in_the_map_valley():
    torch.manual_seed(0)
    core = MapCore()
    w = MapMaze(8, Walls(), seed=0)
    y, _ = core(w.observe()[:, None], core.start(8))
    assert y.shape == (8, 1, core.size)
    core, hist = learn.train("standard", 0, rules=Walls(), hp=dict(updates=1, worlds=8, balance_meals=True), core=core, make=MapMaze)
    assert len(hist) == 1 and core.look[0].weight.grad is not None


def test_settings_can_all_be_built():
    c = stage3h.json.loads(stage3h.CONFIG.read_text())
    for world in c["worlds"]:
        for setting in c["settings"]:
            MapMaze(64, stage3h.rules_of(c, world, setting), seed=7)
    assert stage3h.rules_of(c, "straight", "other walls") == Walls(shape="corner", walls=4)


def fake_cards(monkeypatch, names, used_gib=0.):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(names))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: names[i])
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i: (int((12 - used_gib) * 2 ** 30), 12 * 2 ** 30))
    monkeypatch.setattr(stage3h.sys, "platform", "linux")


def test_card_check_stops_when_the_card_cannot_be_seen(monkeypatch):
    fake_cards(monkeypatch, ["NVIDIA GeForce RTX 4060"])
    with pytest.raises(SystemExit, match="can be seen"): stage3h.card("3060", 4)
    fake_cards(monkeypatch, [])
    with pytest.raises(SystemExit, match="can be seen"): stage3h.card("3060", 4)


def test_card_check_stops_when_the_card_is_in_use(monkeypatch):
    fake_cards(monkeypatch, ["NVIDIA GeForce RTX 4060", "NVIDIA GeForce RTX 3060"], used_gib=6)
    with pytest.raises(SystemExit, match="in use"): stage3h.card("3060", 4)
    fake_cards(monkeypatch, ["NVIDIA GeForce RTX 4060", "NVIDIA GeForce RTX 3060"], used_gib=1)
    assert stage3h.card("3060", 4) == ("cuda:1", 1.0)


def fake_windows(monkeypatch, out, code=0):
    asked = []

    def run(command, **kwargs):
        asked.append(command)
        return subprocess.CompletedProcess(command, code, stdout=out, stderr="no such counter")

    fake_cards(monkeypatch, ["NVIDIA GeForce RTX 4060", "NVIDIA GeForce RTX 3060"])  # PyTorch says the card is empty
    monkeypatch.setattr(stage3h.sys, "platform", "win32")
    monkeypatch.setattr(stage3h.subprocess, "run", run)
    monkeypatch.setattr(torch, "ones", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    return asked


def test_card_check_uses_windows_counters_on_windows(monkeypatch):
    asked = fake_windows(monkeypatch, f"{6 * 2 ** 30 + stage3h.MARK}\n")
    with pytest.raises(SystemExit, match="in use, 6.0 GB"): stage3h.card("3060", 4)
    assert "GPU Adapter Memory" in asked[0][-1] and "PID" not in asked[0][-1]
    fake_windows(monkeypatch, f"{2 ** 30 + stage3h.MARK}\n")
    assert stage3h.card("3060", 4) == ("cuda:1", 1.0)


def test_card_check_stops_when_windows_cannot_say(monkeypatch):
    fake_windows(monkeypatch, "", code=1)
    with pytest.raises(SystemExit, match="cannot tell"): stage3h.card("3060", 4)
