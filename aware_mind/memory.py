"""Stage 3a: an episodic store of meals, kept by place, and a small reader that turns a place's latest meals into the state a life
starts from. The core itself is not changed. The store holds only what the agent felt: never which berry is good."""
import torch
from torch import nn

K = 8  # meals the reader is shown
FIELDS = ("place", "life", "step", "berry", "outcome")


class Store:
    """One row per meal eaten: place, visit number, step, berry kind (2 or 3) and the energy it gave. Rows are only ever added."""

    def __init__(s, rows=None):
        s.rows = rows or {k: torch.zeros(0, dtype=torch.float32 if k == "outcome" else torch.long) for k in FIELDS}

    def __len__(s): return len(s.rows["place"])

    def add(s, places, lived, life):
        """Remember every meal of one visit. `places` names the place of each world; `lived` is what learn.live returns."""
        ate = lived["ate"].cpu()
        world, step = (ate > 0).nonzero(as_tuple=True)
        new = dict(place=places.cpu()[world], life=torch.full_like(step, life), step=step, berry=ate[world, step], outcome=lived["r"].cpu()[world, step].float())
        s.rows = {k: torch.cat([s.rows[k], new[k]]) for k in FIELDS}

    def recent(s, places, k=K):
        """The latest k meals of each place in the order eaten, as (places, k, 4): berry A, berry B, fed, harmed. A place with
        fewer meals has all-zero rows first."""
        places = places.cpu()
        if not len(s): return torch.zeros(len(places), k, 4)
        order = (s.rows["place"] * 10**10 + s.rows["life"] * 10**5 + s.rows["step"]).argsort()
        at = s.rows["place"][order]
        low, high = torch.searchsorted(at, places), torch.searchsorted(at, places, right=True)
        row = high[:, None] - k + torch.arange(k)
        there = row >= low[:, None]
        i = order[row.clamp(0, len(s) - 1)]
        berry, outcome = s.rows["berry"][i], s.rows["outcome"][i]
        return torch.stack([berry == 2, berry == 3, outcome > 0, outcome < 0], -1).float() * there[..., None]

    def shuffled(s, seed):
        """A control: the same meals, with every place's meals filed under another place."""
        names = s.rows["place"].unique()
        if len(names) < 2: return Store(dict(s.rows))
        order = names[torch.randperm(len(names), generator=torch.Generator().manual_seed(seed))]
        moved = torch.zeros(int(names.max()) + 1, dtype=torch.long)
        moved[order] = order.roll(-1)  # one cycle through all places, so none keeps its own
        return Store(dict(s.rows, place=moved[s.rows["place"]]))

    def save(s, path): torch.save(dict(format=1, **s.rows), path)

    @classmethod
    def load(cls, path):
        d = torch.load(path, map_location="cpu", weights_only=True)
        if d.pop("format") != 1: raise ValueError("unknown store format")
        return cls({k: d[k] for k in FIELDS})


def knows(meals):
    """What the remembered meals themselves say: the kind (2 or 3) shown good by the latest one, or 0 with nothing remembered.
    A reference for how much the store holds; no agent uses it."""
    said = torch.where(meals[..., 2] + meals[..., 3] > 0, torch.where((meals[..., 0] > 0) == (meals[..., 2] > 0), 2, 3), 0)
    return said[:, -1]


class Reader(nn.Module):
    """Meals in, starting state out. With no meals the state is blank, so the core behaves exactly as it does without a store."""

    def __init__(s, k=K, width=64, state=192):
        super().__init__()
        s.k, s.width, s.size = k, width, state
        s.net = nn.Sequential(nn.Linear(k * 4, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, state))
        nn.init.zeros_(s.net[-1].weight); nn.init.zeros_(s.net[-1].bias)  # training starts from the unchanged agent

    def forward(s, meals):
        x = meals.flatten(1)
        return (torch.tanh(s.net(x)) * x.any(1, keepdim=True))[None]  # tanh: the range a GRU state can take


def save_reader(path, reader, extra):
    torch.save(dict(format=1, k=reader.k, width=reader.width, state=reader.size, weights={k: v.cpu() for k, v in reader.state_dict().items()}, extra=extra), path)


def load_reader(path, device="cpu"):
    d = torch.load(path, map_location=device, weights_only=True)
    if d["format"] != 1: raise ValueError("unknown reader format")
    r = Reader(d["k"], d["width"], d["state"]).to(device)
    r.load_state_dict(d["weights"])
    return r.eval(), d["extra"]
