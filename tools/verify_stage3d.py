"""Work out every scored stage 3d figure again from the saved networks, and compare with the saved ones.

The networks come from the files. Everything else is written out again here without aware_mind.stage3c, stage3d, evaluate,
baselines or learn.live: the life loop, the slid view, the measures, which world a life expects and the pass rules. The same
graphics card and seeds give the same lives. Writes results/mind_stage3d/verify.json.

    python tools/verify_stage3d.py
    python tools/verify_stage3d.py --rehearsal FOLDER     the same on the folder a rehearsal of aware_mind.stage3d filled
"""
import json
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aware_mind import learn  # noqa: E402  (only to load a saved network)
from aware_mind.world import MIRROR, TRAIN, Valley  # noqa: E402

CONF = json.loads((ROOT / "configs" / "mind_stage3d.json").read_text(encoding="utf-8"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
T975_4 = 2.776  # 97.5th centile of t with 4 degrees of freedom, as the protocol rounds it
ARMS = {"own moves": "narrow", "random moves": "wider", "both worlds": "both"}
CLOSE = 1e-5
AFTER = 40  # moves before this step are not asked which world they expect
STEPS = ((-1, 0), (1, 0), (0, -1), (0, 1))  # up, down, left, right as (row, column)


def slid(view, action):
    """The next 5 by 5 view if nothing but the agent moved: unchanged when it stays or meets a wall, otherwise shifted, with
    the new edge unknown (-1) and the cell under the agent empty."""
    out = view.clone()
    for a, (dr, dc) in enumerate(STEPS):
        source = torch.tensor([(r + dr) * 5 + c + dc if 0 <= r + dr < 5 and 0 <= c + dc < 5 else 25 for r in range(5) for c in range(5)], device=view.device)
        moved = (action == a) & (view[:, (2 + dr) * 5 + 2 + dc] != 1)
        padded = torch.cat([view[moved], view.new_full((int(moved.sum()), 1), -1)], 1)[:, source]
        padded[:, 12] = 0
        out[moved] = padded
    return out


@torch.no_grad()
def lived(core, rules, n, seed):
    """One life each. Returns what was seen, in view, done, got, eaten and which berry was good, step by step."""
    w = Valley(n, rules, seed, DEV)
    obs = w.reset()
    pick, h, seen = torch.Generator(device=DEV).manual_seed(seed + 7), core.start(n, DEV), {k: [] for k in ("obs", "view", "a", "r", "ate", "good")}
    for _ in range(rules.life):
        y, h = core(obs[:, None], h)
        a = torch.multinomial(core.act(y[:, 0]).softmax(-1), 1, generator=pick)[:, 0]
        view, good = w.view(), w.good
        nxt, r, ate, _ = w.step(a)
        for k, v in zip(seen, (obs, view, a, r, ate, good)): seen[k].append(v)
        obs = nxt
    return {k: torch.stack(v, 1) for k, v in seen.items()}


def after_change(ate, good):
    """Share of meals 3 to 10 after a change of rule that were the good berry."""
    ate, good = ate.cpu().numpy(), good.cpu().numpy()
    right = total = 0
    for life in range(len(ate)):
        count = changes = 0
        for t in range(ate.shape[1]):
            if t and good[life, t] != good[life, t - 1]: changes, count = changes + 1, 0
            if ate[life, t]:
                count += 1
                if changes and 3 <= count <= 10: total, right = total + 1, right + int(ate[life, t] == good[life, t])
    return right / total if total else None


@torch.no_grad()
def measured(core, rules, name, lives, seed):
    core.eval()
    L = lived(core, rules, lives, seed)
    energy = L["r"].sum(1)
    see, feel = [], []
    for i in range(0, lives, 256):
        y, _ = core(L["obs"][i:i + 256], core.start(len(L["obs"][i:i + 256]), DEV))
        s, f = core.foresee(y, L["a"][i:i + 256])
        see.append(s.argmax(-1)); feel.append(f.softmax(-1))
    see, p = torch.cat(see), torch.cat(feel)
    meal = L["ate"] > 0
    says_fed, fed = (p[..., 2] > p[..., 0])[meal], (L["r"] > 0)[meal]
    outcome = float((says_fed[fed].float().mean() + (~says_fed)[~fed].float().mean()) / 2)

    view, a, guess = L["view"][:, AFTER:].reshape(-1, 25), L["a"][:, AFTER:].reshape(-1), see[:, AFTER:].reshape(-1, 25)
    other = torch.where(a < 4, a ^ 1, a)  # up and down swap, left and right swap
    plain, flipped = slid(view, a), slid(view, other)
    differ = (a < 4)[:, None] & (plain >= 0) & (flipped >= 0) & (plain != flipped)
    n_plain, n_flipped = ((guess == plain) & differ).sum(1).view(lives, -1), ((guess == flipped) & differ).sum(1).view(lives, -1)
    told = (n_plain != n_flipped).sum(1)
    flips = (n_flipped > n_plain).sum(1)
    some = told >= 5
    mirrored, ordinary = some & (5 * flips > 4 * told), some & (5 * flips < told)  # over 80% and under 20%, in whole numbers
    wrong, right = (mirrored, ordinary) if name == "first" else (ordinary, mirrored)
    mean = lambda m: float(energy[m].mean()) if m.any() else None
    share = lambda m: int(m.sum()) / lives
    return dict(energy=float(energy.mean()), after_change=after_change(L["ate"], L["good"]), outcome=None if np.isnan(outcome) else outcome,
                wrong=share(wrong), unsure=share(some & ~wrong & ~right), untold=share(~some), energy_wrong=mean(wrong), energy_right=mean(right))


def interval(x):
    x = np.asarray(x, float)
    m, half = x.mean(), T975_4 * x.std(ddof=1) / np.sqrt(len(x))
    return float(m), float(m - half), float(m + half)


def main():
    out, c = ROOT / "results" / "mind_stage3d", dict(CONF)
    rehearsal = "--rehearsal" in sys.argv
    if rehearsal:
        out = pathlib.Path(sys.argv[sys.argv.index("--rehearsal") + 1])
        c.update(seeds=[901, 902, 903, 904, 905], test_seed=990_000, lives=64, updates=4, middle=2, share=c["share"] or 0.4)
    checked, off = 0, []

    def compare(name, mine, saved):
        nonlocal checked
        checked += 1
        if (mine is None) != (saved is None) or (mine is not None and abs(mine - saved) > CLOSE): off.append(dict(figure=name, saved=saved, again=mine))

    share_stored = {"own moves": 0, "random moves": c["share"], "both worlds": None}
    values = {name: {k: [] for k in ("kept_middle", "mirrored_middle", "kept_end", "mirrored_end", "wrong_end")} for name in ARMS}
    for seed in c["seeds"]:
        original, test = learn.load(out / f"B_{seed}.pt", DEV)[0], c["test_seed"] + 10 * seed
        before = {w: measured(original, rules, w, c["lives"], test) for w, rules in (("first", TRAIN), ("mirrored", MIRROR))}
        for name, tag in ARMS.items():
            saved = json.loads((out / f"{tag}_{seed}.json").read_text())
            compare(f"seed {seed}, {name}, share of random moves", share_stored[name], saved["share"])
            compare(f"seed {seed}, {name}, test seed", test, saved["test_seed"])
            for when, at in (("before", None), ("middle", c["middle"]), ("end", c["updates"])):
                core = original if at is None else learn.load(out / f"{tag}_{seed}_u{at}.pt", DEV)[0]
                for world, rules in (("first", TRAIN), ("mirrored", MIRROR)):
                    mine = before[world] if at is None else measured(core, rules, world, c["lives"], test)
                    for k, v in mine.items(): compare(f"seed {seed}, {name}, {when}, {world}, {k}", v, saved[when][world][k])
                    if at is not None:
                        values[name][f"{'kept' if world == 'first' else 'mirrored'}_{when}"].append(mine["energy"] / before["first"]["energy"])
                        if when == "end" and world == "first": values[name]["wrong_end"].append(mine["wrong"])
        print(f"seed {seed} re-measured: {checked} figures so far, {len(off)} different", flush=True)

    saved = json.loads((out / "summary.json").read_text())
    W, N = values["random moves"], values["own moves"]
    paired = lambda k: interval(np.array(W[k]) - np.array(N[k]))
    gain, wrong = paired("kept_end"), paired("wrong_end")
    mine = [interval(W["kept_end"])[0] >= c["criteria"]["kept"], interval(W["mirrored_end"])[0] >= c["criteria"]["mirrored"], gain[1] > 0]
    rules_match = (["pass" if x else "fail" for x in mine] == [row["result"] for row in saved["criteria"]]
                   and all(mine) == saved["passed"] and bool(wrong[2] < 0) == saved["prediction"]["held"])
    for name in ARMS:
        for k in ("kept_middle", "mirrored_middle", "kept_end", "mirrored_end"):
            compare(f"{name}, {k}", interval(values[name][k])[0], saved["measures"][name][k]["mean"])
    for label, again, kept in (("gain over own moves", gain, saved["gain"]), ("change in wrong-world lives", wrong, saved["prediction"]["difference"])):
        for i, k in enumerate(("mean", "low", "high")): compare(f"{label}, {k}", again[i], kept[k])

    # The share scored is the one the practice rule picks from the saved practice runs (not re-measured: they are not scored).
    follows = None
    files = {s: out / f"practice_store_{s}.json" for s in c["practice_shares"]}
    if not rehearsal and all(f.exists() for f in files.values()):
        def weaker(f):
            r = json.loads(f.read_text())
            return min(r["end"][w]["energy"] / r["before"]["first"]["energy"] for w in ("first", "mirrored"))
        follows = max(files, key=lambda s: weaker(files[s])) == c["share"]

    result = dict(figures=checked, agree=checked - len(off), rules_match=rules_match, share_follows_practice=follows, different=off, device=DEV)
    (out / "verify.json").write_text(json.dumps(result, indent=1))
    print(f"{result['agree']} of {checked} figures agree; pass rules match: {rules_match}; share follows the practice rule: {follows}")
    for d in off[:20]: print(d)


if __name__ == "__main__": main()
