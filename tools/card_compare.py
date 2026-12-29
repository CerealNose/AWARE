"""Do the two graphics cards compute the same thing? Identical inputs go to both. Trains nothing."""
import os
import pathlib
import sys
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aware_mind import learn  # noqa: E402
from aware_mind.world import TRAIN, Valley  # noqa: E402

N, T = 1024, 200
with torch.no_grad():
    cards = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    print("cards:", [torch.cuda.get_device_name(c) for c in cards])
    moves = torch.randint(0, 5, (T, N), generator=torch.Generator().manual_seed(1))
    seen, probs, draws = [], [], []
    for c in cards:
        w, frames = Valley(N, TRAIN, 7, c), []
        for t in range(T):
            frames.append(w.observe())
            w.step(moves[t].to(c))
        seen.append(torch.stack(frames, 1).float().cpu())
    print("same seed gives the same world on both cards:", torch.equal(*seen))
    inputs = seen[0]
    for c in cards:
        core = learn.load(ROOT / "results" / "mind_stage1b" / "B_11.pt", c)[0]
        x, h, out = inputs.to(c), core.start(N, c), []
        for t in range(T):
            y, h = core(x[:, t:t + 1], h)
            out.append(core.act(y[:, 0]).softmax(-1))
        once = torch.stack(out, 1)
        h, again = core.start(N, c), []
        for t in range(T):
            y, h = core(x[:, t:t + 1], h)
            again.append(core.act(y[:, 0]).softmax(-1))
        print(torch.cuda.get_device_name(c), "gives identical results when repeated:", torch.equal(once, torch.stack(again, 1)))
        probs.append(once.cpu())
        draws.append(torch.multinomial(probs[0].reshape(-1, probs[0].shape[-1]).to(c), 1, generator=torch.Generator(device=c).manual_seed(3)).cpu())
    gap = (probs[0] - probs[1]).abs()
    print(f"network output, largest difference between cards: {float(gap.max()):.2e}; values that differ at all: {float((gap > 0).float().mean()):.1%}")
    print("same seed draws the same moves from the same odds:", torch.equal(*draws))
    a = torch.randn(2048, 2048, generator=torch.Generator().manual_seed(5)).to(cards[1])
    first, bad = a @ a, 0
    for _ in range(1500):
        bad += not torch.equal(a @ a, first)
    print(f"repeated arithmetic on {torch.cuda.get_device_name(cards[1])}: {bad} wrong results in 1500 runs")
print("finished")
