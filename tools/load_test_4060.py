"""Stage 3e, step 2: is the 4060 fit to train on? The same short training of a throwaway reader runs twice on each card, from the same
data and the same starting weights. Then the 4060 repeats one large multiplication for five minutes. The limits below were written before
the first run. Any crash, or any figure outside them, means the 3060 only.

    python tools/load_test_4060.py

It reads one frozen network and changes nothing else. Writes results/mind_stage3e/load_test/load_test.json.
"""
import json
import os
import pathlib
import sys
import time

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
import torch  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aware_mind import learn  # noqa: E402
from aware_mind.semantic import NO_SWAP, ClaimReader, Claims, evidence, places, rules  # noqa: E402
from aware_mind.stage3 import card_is_free  # noqa: E402
from aware_mind.world import Places  # noqa: E402

SAME_CARD = 1e-3  # largest difference in any update's loss between two runs on one card, as a share of the loss
EARLY = 1e-2  # the same between the cards, over the first 20 updates
LATE = 2e-2  # between the cards: mean loss of the last 20 updates, and the two readers' loss on unseen lives measured on one card
SUM_GAP = 1e-3  # largest gap between the card's product and the processor's in double precision, as a share
UPDATES, MINUTES = 600, 5
OUT = ROOT / "results" / "mind_stage3e" / "load_test"
HP = {**learn.HYPER, "balance_meals": True}


def say(x): print(f"{time.strftime('%H:%M:%S')} {x}", flush=True)


def make(core, seed, dev, regions=64, per=16):
    """Claims from one visit to each place, then lives at new places of the same regions, with what learning needs from them."""
    made = torch.Generator().manual_seed(seed)
    rule = rules(regions, made)
    old, new = places(rule, per, made), places(rule, per, made, balanced=True)
    def visit(where, s):
        w = Places(len(where["good"]), NO_SWAP, s, dev)
        w.born = where["good"].to(dev)
        return learn.live(core, w, rng=torch.Generator(device=dev).manual_seed(s + 7))
    store = Claims(); store.add(old, visit(old, seed + 1))
    x = evidence(store.counts(regions, 2), new["region"], new["traits"])
    B = visit(new, seed + 2)
    adv, last = torch.zeros_like(B["r"]), 0.
    for t in reversed(range(B["r"].shape[1])):
        nv = B["val"][:, t + 1] if t + 1 < B["r"].shape[1] else 0.
        last = B["r"][:, t] + HP["gamma"] * nv - B["val"][:, t] + HP["gamma"] * HP["lam"] * last
        adv[:, t] = last
    B["ret"] = adv + B["val"]
    B["adv"] = (adv - adv.mean()) / (adv.std() + 1e-8)
    return x.cpu(), {k: v.cpu() for k, v in B.items()}


def train(path, dev, x, B, picks):
    core, _ = learn.load(path, dev)
    core.requires_grad_(False).train()  # nothing in the core is updated; a GPU needs this mode to pass gradients back
    torch.manual_seed(1)
    reader = ClaimReader(state=core.size).to(dev)  # made on the processor, so both cards start from the same weights
    opt = torch.optim.Adam(reader.parameters(), lr=HP["lr"], eps=1e-5)
    x, B, curve = x.to(dev), {k: v.to(dev) for k, v in B.items()}, []
    for u, i in enumerate(picks):
        i = i.to(dev)
        total, _ = learn.losses(core, {k: v[i] for k, v in B.items()}, (1., 1.), HP, h=reader(x[i]))
        opt.zero_grad(); total.backward()
        torch.nn.utils.clip_grad_norm_(reader.parameters(), HP["max_grad"])
        opt.step()
        curve.append(float(total.detach()))
        if not (curve[-1] == curve[-1] and abs(curve[-1]) < 1e6): raise RuntimeError(f"loss is {curve[-1]} at update {u + 1}")
    return curve, {k: v.cpu() for k, v in reader.state_dict().items()}


def loss_on(path, dev, weights, x, B):
    core, _ = learn.load(path, dev)
    reader = ClaimReader(state=core.size)
    reader.load_state_dict(weights)
    reader.to(dev)
    with torch.no_grad():
        total, _ = learn.losses(core, {k: v.to(dev) for k, v in B.items()}, (1., 1.), HP, h=reader(x.to(dev)))
    return float(total)


def gap(a, b): return max(abs(x - y) / max(abs(x), 1.) for x, y in zip(a, b))


def arithmetic(dev, minutes, size=4096):
    a = torch.randn(size, size, generator=torch.Generator().manual_seed(5)).to(dev)
    first = a @ a
    ref = a[:256].double().cpu() @ a[:, :256].double().cpu()
    off = float((first[:256, :256].double().cpu() - ref).abs().max() / ref.abs().max())
    bad, done, blocks, t0, told = 0, 0, [], time.time(), 0
    while time.time() - t0 < minutes * 60:
        t = time.time()
        for _ in range(50): bad += not torch.equal(a @ a, first)
        done += 50
        blocks.append(time.time() - t)
        if time.time() - t0 > told + 60:
            told += 60
            say(f"  {told // 60} min: {done} products, {bad} wrong, last 50 took {blocks[-1]:.2f} s")
    tenth = max(1, len(blocks) // 10)
    return dict(products=done, wrong=int(bad), gap_to_processor=off, first_tenth_seconds=sum(blocks[:tenth]) / tenth, last_tenth_seconds=sum(blocks[-tenth:]) / tenth)


def main():
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    cards = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    say(f"torch {torch.__version__}; cards {cards}")
    if len(cards) != 2 or "3060" not in cards[0] or "4060" not in cards[1]: raise SystemExit("expected the 3060 then the 4060; nothing was run")
    if not card_is_free(say): raise SystemExit("the 3060 is busy; nothing was run")
    path = ROOT / "results" / "mind_stage1b" / "B_11.pt"
    core, _ = learn.load(path, "cuda:0")
    say("making the data on the 3060")
    x, B = make(core, 970_000, "cuda:0")
    unseen = make(core, 971_000, "cuda:0")
    g = torch.Generator().manual_seed(9)
    picks = [torch.randperm(len(x), generator=g)[:256] for _ in range(UPDATES)]
    curves, readers = {}, {}
    for name, dev in (("3060", "cuda:0"), ("4060", "cuda:1")):
        for run in (1, 2):
            t = time.time()
            curves[name, run], w = train(path, dev, x, B, picks)
            readers.setdefault(name, w)
            say(f"{name} run {run}: {UPDATES} updates in {time.time() - t:.0f} s, loss {curves[name, run][0]:.4f} to {sum(curves[name, run][-20:]) / 20:.4f}")
    late = {n: sum(curves[n, 1][-20:]) / 20 for n in readers}
    other = {n: loss_on(path, "cuda:0", readers[n], *unseen) for n in readers}
    found = dict(same_card_3060=gap(curves["3060", 1], curves["3060", 2]), same_card_4060=gap(curves["4060", 1], curves["4060", 2]),
                 between_cards_early=gap(curves["3060", 1][:20], curves["4060", 1][:20]), between_cards_late=gap([late["3060"]], [late["4060"]]),
                 between_cards_unseen=gap([other["3060"]], [other["4060"]]))
    say(f"training compared: {({k: f'{v:.2e}' for k, v in found.items()})}")
    say(f"repeated arithmetic on the 4060 for {MINUTES} minutes")
    sums = arithmetic("cuda:1", MINUTES)
    say(f"  {sums}")
    limits = dict(same_card_3060=SAME_CARD, same_card_4060=SAME_CARD, between_cards_early=EARLY, between_cards_late=LATE, between_cards_unseen=LATE)
    failed = [k for k, v in found.items() if v > limits[k]]
    if sums["wrong"]: failed.append("wrong products")
    if sums["gap_to_processor"] > SUM_GAP: failed.append("gap to processor")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "load_test.json").write_text(json.dumps(dict(cards=cards, torch=torch.__version__, updates=UPDATES, minutes=MINUTES, training=found, limits={**limits, "sum_gap": SUM_GAP}, arithmetic=sums, failed=failed, curves={f"{n}_{r}": c for (n, r), c in curves.items()}), indent=1))
    say("PASSED" if not failed else f"FAILED: {failed}")


if __name__ == "__main__": main()
