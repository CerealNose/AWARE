import torch

from aware_mind import learn, stage4, stage4b
from aware_mind.core import Core
from aware_mind.maze import PIECES, Maze, Walls, joined, layouts, placements
from aware_mind.world import R, TRAIN

SHAPES = [Walls(shape="straight", walls=6), Walls(shape="corner", walls=4)]


def test_no_layout_seals_a_cell_off_and_pieces_never_overlap():
    for rules in SHAPES:
        rng = torch.Generator().manual_seed(1)
        wall = layouts(4000, rules, placements(rules.shape, rules.size), rng)
        assert joined(wall).all()
        assert (wall.sum((1, 2)) == rules.walls * len(PIECES[rules.shape][0])).all()


def test_a_sealed_cell_is_noticed():
    wall = torch.zeros(2, 5, 5, dtype=torch.bool)
    wall[0, 0, 1] = wall[0, 1, 0] = True  # the corner cell is cut off
    wall[1, 0, 1] = True
    assert joined(wall).tolist() == [False, True]


def test_the_world_keeps_its_berries_and_nobody_stands_in_a_wall():
    w = Maze(64, SHAPES[1], seed=3)
    rng = torch.Generator().manual_seed(4)
    walls = w.grid == 1
    for _ in range(200):
        before = w.pos.clone()
        w.step(torch.randint(0, 5, (64,), generator=rng))
        assert (w.grid[w.row, w.pos[:, 0], w.pos[:, 1]] != 1).all()
        assert ((w.pos - before).abs().sum(1) <= 1).all()
        for kind in (2, 3): assert ((w.grid == kind).sum((1, 2)) == 3).all()
    assert torch.equal(w.grid == 1, walls)


def test_the_open_valley_is_left_as_it_was():
    assert TRAIN.rocks == 5 and TRAIN.size == 9 and TRAIN.berries == 4


def test_the_memory_helper_heads_for_a_berry_no_longer_in_view():
    w = Maze(1, SHAPES[0], seed=0)
    w.grid[:, R:-R, R:-R] = 0
    w.good = torch.tensor([2])
    w.pos = torch.tensor([[R, R]])
    w.grid[0, R, R + 2] = 2
    memory = torch.zeros_like(w.grid)
    stage4b.remember(memory, w)
    w.pos = torch.tensor([[R, R + 7]])  # now far from it
    assert stage4.allowed(w, "way, no ban").tolist() == [[True] * 5]
    assert stage4b.recall(w, memory).tolist() == [[False, False, True, False, False]]


def test_growth_compares_the_last_updates_with_earlier_ones():
    history = [{"score": s} for s in [10, 10, 10, 10, 11, 11]]
    assert abs(stage4b.growth(history, 2, 4) - .1) < 1e-9


def test_training_and_measuring_work_in_the_walled_valley():
    torch.manual_seed(0)
    core, history = learn.train("standard", 1, rules=SHAPES[0], hp=dict(updates=2, worlds=16), make=Maze)
    assert len(history) == 2
    r = stage4b.lives(core.eval(), SHAPES[0], 16, 5, "view")
    assert set(r) == {"energy", "meals", "right"}
    assert stage4b.lives(Core().eval(), SHAPES[1], 16, 5)["meals"] >= 0
