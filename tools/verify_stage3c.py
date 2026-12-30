"""Work out every scored stage 3c figure again from the saved networks, and compare with the saved ones.

The networks come from the files. Everything else is written out again here without aware_mind.stage3c, evaluate or
learn.live: the life loop, the three measures, the old test and the pass rules. The same graphics card and seeds give the
same lives. Writes results/mind_stage3c/verify.json.

    python tools/verify_stage3c.py
    python tools/verify_stage3c.py --rehearsal FOLDER     the same on the folder a rehearsal of aware_mind.stage3c filled
"""
import json
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aware_mind import learn  # noqa: E402  (only to load a saved network)
from aware_mind.core import Core  # noqa: E402
from aware_mind.world import MIRROR, TRAIN, Valley  # noqa: E402

CONF = json.loads((ROOT / "configs" / "mind_stage3c.json").read_text(encoding="utf-8"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
T975_4 = 2.776  # 97.5th centile of t with 4 degrees of freedom, as the protocol rounds it
TAGS = {"no protection": "none", "rehearsal": "rehearsal", "penalty": "penalty", "penalty, added after practice": "penalty_added"}
CLOSE = 1e-5


@torch.no_grad()
def lived(core, rules, n, seed, fresh_layout=True):
    """One life each. Returns what was seen, done, got, eaten and which berry was good, step by step."""
    w = Valley(n, rules, seed, DEV)
    obs = w.reset() if fresh_layout else w.observe()  # the measures draw the layout twice; the old test once
    pick, h, seen = torch.Generator(device=DEV).manual_seed(seed + 7), core.start(n, DEV), {k: [] for k in ("obs", "a", "r", "ate", "good")}
    for _ in range(rules.life):
        y, h = core(obs[:, None], h)
        a = torch.multinomial(core.act(y[:, 0]).softmax(-1), 1, generator=pick)[:, 0]
        good = w.good
        nxt, r, ate, _ = w.step(a)
        for k, v in zip(seen, (obs, a, r, ate, good)): seen[k].append(v)
        obs = nxt
    return {k: torch.stack(v, 1) for k, v in seen.items()}


def after_change(ate, good):
    """Share of meals 3 to 10 after a change of rule that were the good berry."""
    ate, good = ate.cpu().numpy(), good.cpu().numpy()
    changed = np.zeros_like(ate, dtype=bool)
    changed[:, 1:] = good[:, 1:] != good[:, :-1]
    right = total = 0
    for life in range(len(ate)):
        count = changes = 0
        for t in range(ate.shape[1]):
            if changed[life, t]: changes, count = changes + 1, 0
            if ate[life, t]:
                count += 1
                if changes and 3 <= count <= 10: total, right = total + 1, right + int(ate[life, t] == good[life, t])
    return right / total if total else None


@torch.no_grad()
def measured(core, rules, seed):
    core.eval()
    L = lived(core, rules, CONF["lives"], seed)
    y, _ = core(L["obs"], core.start(CONF["lives"], DEV))
    p = core.foresee(y, L["a"])[1].softmax(-1)
    meal = L["ate"] > 0
    says_fed, fed = (p[..., 2] > p[..., 0])[meal], (L["r"] > 0)[meal]
    outcome = float((says_fed[fed].float().mean() + (~says_fed)[~fed].float().mean()) / 2)
    return dict(energy=float(L["r"].sum(1).mean()), after_change=after_change(L["ate"], L["good"]), outcome=None if np.isnan(outcome) else outcome)


def interval(x):
    x = np.asarray(x, float)
    m, half = x.mean(), T975_4 * x.std(ddof=1) / np.sqrt(len(x))
    return float(m), float(m - half), float(m + half)


def main():
    out, c = ROOT / "results" / "mind_stage3c", CONF
    rehearsal = "--rehearsal" in sys.argv
    if rehearsal:
        out = pathlib.Path(sys.argv[sys.argv.index("--rehearsal") + 1])
        c.update(test_seed=990_000, lives=64, updates=4, snapshot=2)
    checked, off = 0, []

    def compare(name, mine, saved):
        nonlocal checked
        checked += 1
        if (mine is None) != (saved is None) or (mine is not None and abs(mine - saved) > CLOSE): off.append(dict(figure=name, saved=saved, again=mine))

    kept, mirrored, old = {m: [] for m in TAGS}, {m: [] for m in TAGS}, []
    for seed in c["seeds"]:
        path, test = ROOT / c["network"].format(seed=seed), c["test_seed"] + 10 * seed
        if path.exists(): original = learn.load(path, DEV)[0]
        elif rehearsal: torch.manual_seed(seed); original = Core().to(DEV).eval()  # the stand-in of a rehearsal away from the networks
        else: raise FileNotFoundError(path)
        before = {w: measured(original, rules, test) for w, rules in (("first", TRAIN), ("mirrored", MIRROR))}
        for method, tag in TAGS.items():
            saved = json.loads((out / f"{tag}_{seed}.json").read_text())
            for when, at in (("before", None), ("early", c["snapshot"]), ("end", c["updates"])):
                core = original if at is None else learn.load(out / f"{tag}_{seed}_u{at}.pt", DEV)[0]
                for world, rules in (("first", TRAIN), ("mirrored", MIRROR)):
                    mine = before[world] if at is None else measured(core, rules, test)
                    for k, v in mine.items(): compare(f"seed {seed}, {method}, {when}, {world}, {k}", v, saved[when][world][k])
                    if at == c["updates"]:
                        (kept if world == "first" else mirrored)[method].append(mine["energy"] / before["first"]["energy"])
        h = json.loads((out / f"h8_{seed}.json").read_text())
        after = learn.load(out / f"h8_{seed}.pt", DEV)[0]
        energy = lambda core: float(lived(core.eval(), TRAIN, c["lives"], test, fresh_layout=False)["r"].sum(1).mean())
        was, now = energy(original), energy(after)
        compare(f"seed {seed}, H8, before", was, h["before"]); compare(f"seed {seed}, H8, after", now, h["after"])
        old.append(now / was)
        print(f"seed {seed} re-measured: {checked} figures so far, {len(off)} different", flush=True)

    saved = json.loads((out / "summary.json").read_text())
    gain = interval(np.array(kept["rehearsal"]) - np.array(kept["no protection"]))
    mine = [interval(kept["rehearsal"])[0] >= c["criteria"]["kept"], interval(mirrored["rehearsal"])[0] >= c["criteria"]["mirrored"], gain[1] > 0]
    rules_match = ["pass" if x else "fail" for x in mine] == [row["result"] for row in saved["criteria"]] and ("pass" if np.mean(old) >= c["criteria"]["kept"] else "fail") == saved["h8"]["result"]
    for method in TAGS:
        compare(f"{method}, kept", interval(kept[method])[0], saved["measures"][method]["kept_end"]["mean"])
        compare(f"{method}, mirrored", interval(mirrored[method])[0], saved["measures"][method]["mirrored_end"]["mean"])
    compare("gain over no protection, low end", gain[1], saved["gain"]["low"])
    result = dict(figures=checked, agree=checked - len(off), rules_match=rules_match, different=off, device=DEV)
    (out / "verify.json").write_text(json.dumps(result, indent=1))
    print(f"{result['agree']} of {checked} figures agree; pass rules match: {rules_match}")
    for d in off[:20]: print(d)


if __name__ == "__main__": main()
