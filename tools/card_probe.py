"""Can the card check of stage 3h see what other programs hold on a card? A second process holds 6 GB on the RTX 3060 while the
first reads the card before, during and after, by PyTorch and by the check's own reading (Windows' counters on Windows)."""
import subprocess
import sys
import time

import torch

from aware_mind import stage3h

card = next(i for i in range(torch.cuda.device_count()) if "3060" in torch.cuda.get_device_name(i))


def both():
    return f"PyTorch {used():.1f} GB, card check {stage3h.used_gib(card):.1f} GB"


def used():
    free, total = torch.cuda.mem_get_info(card)
    return (total - free) / 2 ** 30


if sys.argv[1:] == ["hold"]:
    held = torch.ones(6 * 2 ** 30, dtype=torch.uint8, device=f"cuda:{card}")
    torch.cuda.synchronize()
    print("holding", flush=True)
    time.sleep(60)
else:
    print(f"{torch.cuda.get_device_name(card)} as cuda:{card}; cards seen: {[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}")
    print(f"in use before: {both()}")
    print("nvidia-smi lists:", subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip())
    other = subprocess.Popen([sys.executable, __file__, "hold"], stdout=subprocess.PIPE, text=True)
    assert other.stdout.readline().strip() == "holding"
    print(f"in use while another process holds 6 GB: {both()}")
    try:
        print(f"check let the run start: {stage3h.card('3060', 4)}")
    except SystemExit as stop:
        print(f"check said: {stop}")
    other.kill()  # the process this script started
    other.wait()
    print(f"in use after: {both()}")
