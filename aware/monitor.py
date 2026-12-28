"""What the machine is doing while something runs: this process's and other processes' GPU memory (dedicated and shared, from Windows' own counters), GPU load, clocks, temperature and RAM."""
import os
import re
import subprocess
import threading
import time

COUNTERS = r"(Get-Counter '\GPU Process Memory(*)\Dedicated Usage','\GPU Process Memory(*)\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples | Where-Object { $_.CookedValue -gt 20MB } | ForEach-Object { $_.Path + '=' + [int64]($_.CookedValue/1MB) }"


def windows_gpu_memory(main_card_only=True):
    """{pid: [dedicated MB, shared MB]} on the adapter this process uses most, or {} where the counters do not exist."""
    if os.name != "nt":
        return {}
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", COUNTERS], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return {}
    by = {}
    for luid, pid, kind, mb in [(m[2], int(m[1]), m[3], int(m[4])) for m in re.finditer(r"pid_(\d+)_luid_(\w+?_\w+?)_phys_\d+\)\\(dedicated|shared) usage=(\d+)", out, re.I)]:
        by.setdefault(luid, {}).setdefault(pid, [0, 0])[kind.lower() == "shared"] += mb
    if not by:
        return {}
    mine = max(by, key=lambda k: by[k].get(os.getpid(), [0, 0])[0])
    return by[mine]


def card():
    try:
        r = subprocess.run(["nvidia-smi", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0], "--query-gpu=memory.used,utilization.gpu,clocks.sm,temperature.gpu,power.draw", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout.strip().split(", ")
        return [float(x) if re.match(r"^[\d.]+$", x) else None for x in r]
    except (OSError, subprocess.TimeoutExpired, IndexError):
        return []


class Monitor(threading.Thread):
    def __init__(s, every=2.):
        super().__init__(daemon=True)
        s.every, s.rows, s.on, s.t0 = every, [], True, time.time()

    def run(s):
        try:
            import psutil
            me = psutil.Process()
        except ImportError:
            me = None
        while s.on:
            w = windows_gpu_memory()
            mine = w.pop(os.getpid(), [None, None])
            s.rows.append(dict(t=round(time.time() - s.t0, 1), dedicated_mb=mine[0], shared_mb=mine[1], others_dedicated_mb=sum(v[0] for v in w.values()), others_shared_mb=sum(v[1] for v in w.values()), card=card(), ram_mb=round(me.memory_info().rss / 2**20) if me else None))
            time.sleep(s.every)

    def stop(s):
        s.on = False
        s.join(60)
        col = lambda k: [r[k] for r in s.rows if r[k] is not None]
        out = {k: max(col(k), default=None) for k in ("dedicated_mb", "shared_mb", "others_dedicated_mb", "ram_mb")}
        for i, n in enumerate(("card_used_mb", "load", "clock_mhz", "temp_c", "watts")):
            v = [r["card"][i] for r in s.rows if len(r["card"]) == 5 and r["card"][i] is not None]
            out[n] = round(sum(v) / len(v), 1) if v else None
        return out


def processes():
    """Programs holding GPU memory, by name, without paths."""
    out = {}
    try:
        import psutil
        for pid, (d, sh) in windows_gpu_memory().items():
            try:
                n = psutil.Process(pid).name()
            except psutil.Error:
                n = "unknown"
            x = out.setdefault(n, [0, 0])
            x[0] += d
            x[1] += sh
    except ImportError:
        pass
    return dict(sorted(out.items(), key=lambda z: -z[1][0]))
