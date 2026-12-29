"""The memory check on the RTX 4060 using the lives that card draws itself. The same seed gives other lives on another card model,
so this is a repeat on new lives, not a re-measure of the RTX 3060 figures. Trains nothing. Writes memory_check_4060.json."""
import json
import pathlib
import sys

sys.argv = [sys.argv[0], "4060"]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import memory_check as mc  # noqa: E402  (picks the card by name and stops if it is in use)
import torch  # noqa: E402

conf = json.loads((mc.ROOT / "configs" / "mind_stage1b.json").read_text())
n, base = conf["lives"], conf["test_seed"]
print("running on", torch.cuda.get_device_name(), flush=True)
out = {"card": torch.cuda.get_device_name(), "runs": {}}
for v in ("A", "B"):
    for s in conf["seeds"]:
        core = mc.learn.load(mc.OUT / f"{v}_{s}.pt", mc.DEV)[0]
        rows = out["runs"][f"{v}_{s}"] = {f"{a}+{b}": mc.spell(core, n, base + s, a, b) for a, b in mc.SPELLS}
        print(v, s, " ".join(f"| {k}: {x['expects_right_had_eaten']:.0%}" for k, x in rows.items()), flush=True)
(mc.OUT / "memory_check_4060.json").write_text(json.dumps(out, indent=1))
print("finished")
