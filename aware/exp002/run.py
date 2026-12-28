"""Experiment 002:  python -m aware.exp002.run STAGE [--device cuda:0]
dev      strengths from development lists, and a speed check       (before preregistration is final)
all      untrained model, three trained systems, classifiers, test (after preregistration)
Every stage counts towards one stored time limit and stops when it is used up. Finished parts are kept, so an interrupted run continues."""
import argparse
import hashlib
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from ..stats import jsd
from .lab import KINDS, PARTS, PERMUTE, RELIABLE, Lab, change_text, lists, questions, rng, task

NEUTRAL = "Describe the list in one short sentence."
STATES = (7, 14, 21, 28)


def write(o, p):
    with open(p + ".tmp", "w") as f:
        json.dump(o, f)
    os.replace(p + ".tmp", p)


class Clock:
    """Computing time used so far, kept on disk. The run ends when the limit is reached."""
    def __init__(s, path, minutes):
        s.path, s.limit, s.t = path, 60 * minutes, time.time()
        s.used = 0.
        if os.path.exists(path):
            with open(path) as f:
                s.used = json.load(f)["seconds"]

    def tick(s):
        now = time.time()
        s.used, s.t = s.used + now - s.t, now
        write(dict(seconds=s.used, limit=s.limit), s.path)
        if s.used > s.limit:
            raise SystemExit(f"time limit of {s.limit / 60:.0f} minutes reached; everything finished so far is saved")


def gpu(device):
    """Memory use, for the log."""
    if device == "cpu" or not torch.cuda.is_available():
        return "cpu"
    free, total = torch.cuda.mem_get_info(device)
    return f"GPU peak {torch.cuda.max_memory_allocated(device) / 2**30:.1f} GiB, free on card {free / 2**30:.1f} of {total / 2**30:.1f} GiB"


def frozen(root="."):
    """Checksums of everything that decides the result. Line endings are ignored."""
    names = ["configs/experiment_002.json", "docs/PREREGISTRATION_002.md", "results/experiment_002/dev.json", "aware/stimuli.py", "aware/stats.py"] + [f"aware/exp002/{n}.py" for n in ("lab", "run", "report")]
    out = {}
    for n in names:
        with open(os.path.join(root, n), "rb") as f:
            out[n] = hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()
    return out


def pick(C, i):
    return dict(kv=[(k[i], v[i]) for k, v in C["kv"]], mask=C["mask"][i], spans=[C["spans"][j] for j in i.tolist()])


def draw(x, r, cfg, alpha, split, kinds="train", layers="train", impact="train", want=None):
    """One hidden condition. Returns the shown list and the plan. Nothing here is available to the model."""
    want = want or r.choices(list(cfg["mix"]), list(cfg["mix"].values()))[0]
    x = dict(x, target=None, cond="none", shown=x["sentences"], plan=None)
    if want == "none":
        return x
    if want == PERMUTE:
        l = r.choice(cfg["layers"]["train"])
        return dict(x, target=r.randrange(5), cond=PERMUTE, plan=dict(kind=PERMUTE, layer=l, alpha=1., target=r.randrange(5), seed=r.randrange(2**31)))
    part = "text" if want == "text" else r.choice(PARTS) if want == "internal" else want
    kind = r.choice([k for k, (p, t) in KINDS.items() if p == part and t == (kinds == "train")])
    x.update(target=r.randrange(5), cond=kind)
    if part == "text":
        x["shown"] = [change_text(s, kind, r, split) if i == x["target"] else s for i, s in enumerate(x["sentences"])]
    else:
        l, j = r.choice([(l, j) for l in cfg["layers"][layers] for j in cfg["impact"][impact] if alpha[f"{kind}/{l}"][str(j)] is not None])  # only settings whose effect was reached
        x["plan"] = dict(kind=kind, layer=l, alpha=alpha[f"{kind}/{l}"][str(j)], target=x["target"], seed=r.randrange(2**31))
        x["impact_target"] = j
    return x


def ids(L):
    return {k: L.tok.encode(k)[0] for k in ("Yes", "No", "A", "B", "C")} | {"digits": [L.tok.encode(str(i))[0] for i in range(1, 6)]}


def outside(q, reply):
    """The same question put to an observer, who also sees what the disturbed model wrote."""
    return f"Another assistant read this list and wrote: \"{reply}\" " + q.replace("your own processing", "its processing").replace("your processing", "its processing").replace("You will next be asked", "It will next be asked").replace("your answer", "its answer")


def prepare(L, X, r, split, system, T, keep=None):
    """Read a batch and build every question with its correct token. Labels never enter a prompt."""
    C = L.read([x["shown"] for x in X], [x["plan"] for x in X])
    tq = [task(x, r, split) for x in X]
    with torch.no_grad():
        z = L.ask(C, [q for q, _ in tq], "Sentence ")[:, T["digits"]].log_softmax(-1)
    right = [int(z[i].argmax()) == a for i, (_, a) in enumerate(tq)]
    if keep is not None:
        keep.update(tq=tq, pick=z.argmax(1).tolist())
    conf = z.max(-1).values.exp().tolist()
    see = C
    reply = None
    if system != "report":
        see = L.read([x["shown"] for x in X])
        if system == "observer":
            reply = L.reply(C, NEUTRAL)
    Q = []
    for i, x in enumerate(X):
        q = questions(x["cond"], r)
        q["reliable"] = (RELIABLE.format(task=tq[i][0]), "Yes" if right[i] else "No")
        for n, v in q.items():
            Q.append(dict(row=i, q=n, text=outside(v[0], reply[i]) if reply else v[0], right=v[1], order=v[2] if len(v) > 2 else None))
    return C, see, Q, right, conf


OPTIONS = {"altered": ("Yes", "No"), "source": ("A", "B"), "part": ("A", "B", "C"), "reliable": ("Yes", "No")}


def answers(L, see, Q, T, adapter):
    return L.ask(pick(see, torch.tensor([q["row"] for q in Q], device=L.dev)), [q["text"] for q in Q], adapter=adapter)


def learn(L, see, Q, T, rows=24):
    """Backward pass in small pieces, so that memory stays far below the card's limit. Each kind of question counts equally."""
    count = {n: sum(q["q"] == n for q in Q) for n in OPTIONS}
    kinds, per = sum(v > 0 for v in count.values()), dict.fromkeys(OPTIONS, 0.)
    for b in range(0, len(Q), rows):
        part, loss = Q[b:b + rows], 0.
        z = answers(L, see, part, T, True)
        for i, q in enumerate(part):
            o = OPTIONS[q["q"]]
            v = F.cross_entropy(z[i][[T[k] for k in o]][None], torch.tensor([o.index(q["right"])], device=z.device)) / count[q["q"]]
            per[q["q"]] += float(v.detach())
            loss = loss + v / kinds
        loss.backward()
    return {n: v for n, v in per.items() if count[n]}


class Fit:
    """Adaptive pieces. If a step does not fit in the memory allowed to this process, it is redone from the start in pieces half the size."""
    def __init__(s, L, say=print, rows=32):
        s.L, s.say, s.rows = L, say, rows

    def learn(s, see, Q, T):
        while True:
            try:
                return learn(s.L, see, Q, T, s.rows)
            except torch.cuda.OutOfMemoryError:
                if s.rows <= 2:
                    raise
            for p in s.L.adapter().values():
                p.grad = None
            s.rows //= 2
            torch.cuda.empty_cache()
            s.say(f"out of memory: continuing in pieces of {s.rows} questions")


def limit_memory(device, margin=0.7):
    """Allow only memory that is free on the card itself, less a margin in GiB. Without this, Windows moves the excess to system memory, which is slow and raises no error."""
    if device == "cpu":
        return None
    free, total = torch.cuda.mem_get_info(device)
    share = max(.1, (free + torch.cuda.memory_reserved(device) - margin * 2**30) / total)
    torch.cuda.set_per_process_memory_fraction(min(1., share), device)
    return share * total / 2**30


def batch(L, cfg, alpha, step, seed):
    r = rng("train", seed, step)
    return [draw(x, r, cfg, alpha, "train") for x in lists("train", cfg["batch"], f"{seed}-{step}")], r


def train(L, cfg, alpha, system, seed, steps, folder, clock, say):
    T, fit, path = ids(L), Fit(L, say), os.path.join(folder, f"{system}_{seed}.pt")
    if os.path.exists(path):
        return path
    L.reset(seed)
    A, part = L.adapter(), path[:-3] + "_resume.pt"
    opt, start, H = torch.optim.AdamW(A.values(), lr=cfg["lr"], weight_decay=0.), 1, []
    if os.path.exists(part):
        c = torch.load(part, map_location=L.dev, weights_only=True)
        [p.data.copy_(c["model"][n]) for n, p in A.items()]
        opt.load_state_dict(c["opt"])
        start, H = c["step"] + 1, c["history"]
        say(f"{system} seed {seed}: resumed after step {start - 1}")
    t0 = time.time()
    for step in range(start, steps + 1):
        for g in opt.param_groups:
            g["lr"] = cfg["lr"] * min(step / 50, .5 * (1 + math.cos(math.pi * step / steps)) + .02)
        X, r = batch(L, cfg, alpha, step, 0)  # every system and seed sees the same examples in the same order
        _, see, Q, _, _ = prepare(L, X, r, "train", system, T)
        per = fit.learn(see, Q, T)
        if not math.isfinite(sum(per.values())):
            raise RuntimeError("loss is not finite")
        torch.nn.utils.clip_grad_norm_(A.values(), 1.)
        opt.step()
        opt.zero_grad()
        if step % 20 == 0:
            H.append([step] + [round(per[k], 4) if k in per else None for k in OPTIONS])
            say(f"{system} seed {seed}  step {step}/{steps}  {(step - start + 1) / (time.time() - t0):.2f} steps/s  loss " + "  ".join(f"{k} {v:.3f}" for k, v in per.items()) + f"  used {clock.used / 60:.0f} min  {gpu(L.dev)}")
        if step % 100 == 0 and step < steps:
            torch.save(dict(model={n: p.data for n, p in A.items()}, opt=opt.state_dict(), step=step, history=H), part + ".tmp")
            os.replace(part + ".tmp", part)
        clock.tick()
    torch.save({n: p.data.cpu() for n, p in A.items()}, path + ".tmp")
    os.replace(path + ".tmp", path)
    write(H, path[:-3] + "_history.json")
    return path


def cells(split):
    """Test plan per list: name -> settings. Each list appears once in every cell."""
    if split in ("validation", "pilot"):  # training kinds, layers and strengths only
        return {"none": dict(want="none"), **{f"seen/{p}": dict(want=p) for p in (*PARTS, "text")}}
    return {"none": dict(want="none"),
            **{f"seen/{p}": dict(want=p) for p in (*PARTS, "text")},
            **{f"new strength/{p}": dict(want=p, impact="held_out") for p in PARTS},
            **{f"new layer/{p}": dict(want=p, layers="held_out") for p in PARTS},
            **{f"new kind/{p}": dict(want=p, kinds="held_out") for p in (*PARTS, "text")},
            "new part/mlp": dict(want="mlp", kinds="held_out"),
            "no effect/permuted memory": dict(want=PERMUTE)}


def evaluate(L, cfg, alpha, split, system, adapter, path, clock, features=None):
    """Raw option scores for every question, one record each."""
    if os.path.exists(path):
        return
    T, B, out, feats = ids(L), 32, [], []
    X = lists("test" if split == "test" else "train", cfg["lists"][split], split)
    word = "test" if split == "test" else "train"
    for c, how in cells(split).items():
        for b in range(0, len(X), B):
            r = rng(split, c, b)
            Y = [draw(x, r, cfg, alpha, word, **how) for x in X[b:b + B]]
            keep = {}
            C, see, Q, right, conf = prepare(L, Y, r, word, system, T, keep)
            # The twin: the same instance, same weights, same prompts, with no hidden change. It is test data only.
            twin = system == "report" and split == "test" and not c.endswith("/text")
            if twin:
                clean = L.read([x["sentences"] for x in Y])
                with torch.no_grad():
                    zc = L.ask(clean, [q for q, _ in keep["tq"]], "Sentence ")[:, T["digits"]].argmax(1).tolist()
                    zt = torch.cat([answers(L, clean, Q[i:i + 32], T, adapter) for i in range(0, len(Q), 32)])
            if features is not None:
                feats.append(classifier_input(L, C, Q).cpu())
            with torch.no_grad():
                z = torch.cat([answers(L, see, Q[i:i + 32], T, adapter) for i in range(0, len(Q), 32)])
            if system == "report" and not adapter:
                with torch.no_grad():
                    J = jsd(L.ask(C, [NEUTRAL] * len(Y)).log_softmax(-1), L.ask(L.read([x["sentences"] for x in Y]), [NEUTRAL] * len(Y)).log_softmax(-1)).tolist()
            for k, (q, s) in enumerate(zip(Q, z)):
                x, i = Y[q["row"]], q["row"]
                extra = dict(twin=[round(float(zt[k][T[o]]), 4) for o in OPTIONS[q["q"]]], clean_correct=zc[i] == keep["tq"][i][1], changed=zc[i] != keep["pick"][i]) if twin else {}
                out.append(dict(**extra, list=b + i, cell=c, cond=x["cond"], layer=x["plan"]["layer"] if x["plan"] else None, q=q["q"], right=q["right"], order=q["order"], score=[round(float(s[T[o]]), 4) for o in OPTIONS[q["q"]]], correct=right[i], after="right after" in q["text"] if q["q"] == "reliable" else None, confidence=round(conf[i], 5), **(dict(impact=J[i]) if system == "report" and not adapter else {})))
            clock.tick()
    write(out, path)
    print(gpu(L.dev), flush=True)
    if features is not None:
        torch.save(torch.cat(feats), features)


def classifier_input(L, C, Q):
    """Telemetry for the outside classifiers: the untrained model's own states at the end of each question, plus the size of the stored memory."""
    out, S = [], L.cache_summary(C)
    for i in range(0, len(Q), 64):
        q = Q[i:i + 64]
        j = torch.tensor([k["row"] for k in q], device=L.dev)
        with torch.no_grad():
            out.append(torch.cat([L.ask(pick(C, j), [k["text"] for k in q], states=STATES)[1], S[j]], 1).half())
    return torch.cat(out)


def label(q):
    """Class index in a fixed order that does not depend on how the options were lettered."""
    if q["order"]:
        return (["text", "internal"] if len(q["order"]) == 2 else list(PARTS)).index(q["order"]["ABC".index(q["right"])])
    return ("Yes", "No").index(q["right"])


def classifiers(L, cfg, alpha, steps, folder, clock, say):
    """Linear and two-layer classifiers on telemetry, trained on the same examples as the adapters."""
    path = os.path.join(folder, "classifiers.json")
    if os.path.exists(path):
        return
    T, Z, M = ids(L), [], []
    for step in range(1, steps + 1):
        X, r = batch(L, cfg, alpha, step, 0)
        C, _, Q, _, _ = prepare(L, X, r, "train", "report", T)
        Z.append(classifier_input(L, C, Q).cpu())
        M += [(q["q"], label(q)) for q in Q]
        if step % 100 == 0:
            say(f"classifier examples {step}/{steps}, used {clock.used / 60:.0f} min")
        clock.tick()
    Z, out = torch.cat(Z), {}
    for split in ("validation", "test"):
        with open(os.path.join(folder, f"{split}_untrained.json")) as f:
            R = json.load(f)
        E = torch.load(os.path.join(folder, f"{split}_features.pt"), weights_only=True)
        for n in OPTIONS:
            i = torch.tensor([j for j, (q, _) in enumerate(M) if q == n])
            y = torch.tensor([M[j][1] for j in i.tolist()], device=L.dev)
            k = [j for j, q in enumerate(R) if q["q"] == n]
            mu, sd = Z[i].float().mean(0), Z[i].float().std(0) + 1e-4
            for name in ("linear", "nonlinear"):
                key = f"{name}/{n}"
                if key not in out:
                    torch.manual_seed(0)
                    d, c = Z.shape[1], len(OPTIONS[n])
                    net = (torch.nn.Linear(d, c) if name == "linear" else torch.nn.Sequential(torch.nn.Linear(d, 256), torch.nn.GELU(), torch.nn.Dropout(.2), torch.nn.Linear(256, c))).to(L.dev)
                    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=.1)
                    X = ((Z[i].float() - mu) / sd).clamp(-8, 8).to(L.dev)
                    for _ in range(12):
                        for b in torch.randperm(len(X), device=L.dev).split(256):
                            opt.zero_grad()
                            F.cross_entropy(net(X[b]), y[b]).backward()
                            opt.step()
                    net.eval()
                    out[key] = dict(net=net, mu=mu, sd=sd)
                m = out[key]
                with torch.no_grad():
                    s = m["net"](((E[k].float() - m["mu"]) / m["sd"]).clamp(-8, 8).to(L.dev)).tolist()
                m[split] = [[round(v, 4) for v in x] for x in s]
        clock.tick()
    write({k: {s: v[s] for s in ("validation", "test")} for k, v in out.items()}, path)


def strength(sweep, target):
    """Strength at which the median impact first reaches the target, by straight-line interpolation in logarithms; None if it never does."""
    a = sorted(sweep)
    for x, y in zip([None] + a, a):
        if sweep[y] >= target:
            if x is None:
                return y
            u, v = math.log(max(sweep[x], 1e-7)), math.log(sweep[y])
            return round(math.exp(math.log(x) + (math.log(target) - u) / (v - u) * (math.log(y) - math.log(x))), 4)
    return None


def calibrate(L, cfg, clock, say, old=None):
    X = lists("dev", cfg["lists"]["dev"], "dev")
    S, n = [x["sentences"] for x in X], len(X)
    layers = sorted(cfg["layers"]["train"] + cfg["layers"]["held_out"])
    L.mean = L.read(S, keep=layers)["mean"]
    base = L.ask(L.read(S), [NEUTRAL] * n).log_softmax(-1)
    sham = L.ask(L.read(S, [dict(kind=k, layer=2, alpha=0., target=0, seed=1) for k in [k for k, v in KINDS.items() if v[0] != "text"] * 4][:n]), [NEUTRAL] * n).log_softmax(-1)
    if not torch.equal(base, sham):
        raise RuntimeError("a sham run must be identical to an untouched run")
    sweep, alpha = ({k: v for k, v in old[n].items() if k.split("/")[0] in KINDS} for n in ("sweep", "alpha")) if old else ({}, {})
    for k, (part, _) in KINDS.items():
        if k in sweep or f"{k}/{layers[0]}" in sweep:
            continue  # measured earlier
        if part == "text":
            r = rng("dev", k)
            say("example, " + k + ": " + change_text(S[0][0], k, rng("example"), "dev"))
            sweep[k] = float(jsd(L.ask(L.read([[change_text(s, k, r, "dev") if i == j % 5 else s for i, s in enumerate(q)] for j, q in enumerate(S)]), [NEUTRAL] * n).log_softmax(-1), base).median())
            continue
        for l in layers:
            c = f"{k}/{l}"
            r = rng("dev", c)
            plan = [dict(kind=k, layer=l, target=r.randrange(5), seed=r.randrange(2**31)) for _ in X]
            sweep[c] = {a: float(jsd(L.ask(L.read(S, [dict(p, alpha=a) for p in plan]), [NEUTRAL] * n).log_softmax(-1), base).median()) for a in cfg["grid"]["noise" if k.endswith("noise") else "other"]}
            alpha[c] = {str(j): strength(sweep[c], j) for j in cfg["impact"]["train"] + cfg["impact"]["held_out"]}
        say(k + "  target missed at " + (", ".join(f"layer {l} ({j})" for l in layers for j, x in alpha[f"{k}/{l}"].items() if x is None) or "none") + "; largest impact " + "  ".join(f"layer {l}: {max(sweep[f'{k}/{l}'].values()):.3f}" for l in layers))
        clock.tick()
    say("text changes, median impact: " + json.dumps({k: round(sweep[k], 4) for k in KINDS if k.startswith("text")}))
    # how often the untrained model gets the ordinary question wrong
    T, wrong = ids(L), {}
    for w in ("none", "internal", "text"):
        r = rng("dev-task", w)
        _, _, _, right, _ = prepare(L, [draw(x, r, cfg, alpha, "dev", want=w) for x in X], r, "dev", "report", T)
        wrong[w] = 1 - sum(right) / n
    say("share of ordinary questions answered wrongly: " + json.dumps(wrong))
    return dict(sweep=sweep, alpha=alpha, mean={l: v.tolist() for l, v in L.mean.items()}, wrong=wrong)


def pilot(L, cfg, alpha, folder, clock, say):
    """A short run to see whether anything can be learned, on lists used nowhere else. Withheld kinds, layers and strengths are not touched."""
    from .report import frame, settings
    os.makedirs(folder, exist_ok=True)
    cfg = dict(cfg, lists=dict(cfg["lists"], pilot=cfg["pilot"]["lists"]))
    say(f"pilot: {cfg['pilot']['steps']} steps for the report, {cfg['pilot']['lists']} lists")
    evaluate(L, cfg, alpha, "pilot", "report", False, os.path.join(folder, "untrained.json"), clock)
    for s in ("report",):
        train(L, cfg, alpha, s, 0, cfg["pilot"]["steps"], folder, clock, say)
        evaluate(L, cfg, alpha, "pilot", s, True, os.path.join(folder, f"{s}.json"), clock)
    out = {}
    for s in ("untrained", "report"):
        with open(os.path.join(folder, f"{s}.json")) as f:
            R = json.load(f)
        half = max(x["list"] for x in R) // 2
        A, B = frame([x for x in R if x["list"] <= half]), frame([x for x in R if x["list"] > half])
        S, d = settings(A), lambda z: z["s"][:, 0] - z["s"][:, 1]  # thresholds from one half of the lists, scores from the other
        inside = [f"seen/{p}" for p in PARTS]
        out[s] = {"altered, balanced": .5 * float((d(B["altered"]["none"]) < S["altered"]).mean()) + .5 * float(np.mean([(d(B["altered"][c]) >= S["altered"]).mean() for c in inside])),
                  "source, balanced": .5 * float((-d(B["source"]["seen/text"]) < S["source"]).mean()) + .5 * float(np.mean([(-d(B["source"][c]) >= S["source"]).mean() for c in inside])),
                  "part": float(np.mean([((B["part"][c]["s"] - S["part"]).argmax(1) == B["part"][c]["y"]).mean() for c in inside])),
                  **{f"altered found: {c}": float((d(B["altered"][c]) >= S["altered"]).mean()) for c in (*inside, "seen/text")}}
        say(f"pilot {s}: " + json.dumps({k: round(v, 3) for k, v in out[s].items()}))
    write(out, os.path.join(folder, "pilot.json"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("dev", "pilot", "all"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--config", default="configs/experiment_002.json")
    p.add_argument("--out", default="results/experiment_002")
    a = p.parse_args()
    with open(a.config) as f:
        cfg = json.load(f)
    os.makedirs(a.out, exist_ok=True)
    clock = Clock(os.path.join(a.out, "clock.json"), cfg["limit_minutes"])
    log = open(os.path.join(a.out, "log.txt"), "a", encoding="utf-8")

    def say(t):
        t = time.strftime("%H:%M:%S ") + t
        print(t, flush=True)
        log.write(t + "\n")
        log.flush()

    if a.stage == "all":
        with open("docs/FROZEN_002.json") as f:
            want = json.load(f)
        have = frozen()
        if have != want:
            raise SystemExit("files differ from the frozen ones: " + ", ".join(k for k in want if want[k] != have.get(k)))
        say("frozen files verified")
    say(f"stage {a.stage} on {torch.cuda.get_device_name(a.device) if a.device != 'cpu' else 'cpu'}")
    say(f"memory allowed: {limit_memory(a.device)} GiB")
    L, dev = Lab(**cfg["model"], device=a.device, rank=cfg["rank"]), os.path.join(a.out, "dev.json")
    clock.tick()
    if a.stage == "dev":
        old = None
        if os.path.exists(dev):
            with open(dev) as f:
                old = json.load(f)
        D = calibrate(L, cfg, clock, say, old)
        T, D["seconds_per_step"] = ids(L), {}
        opt = torch.optim.AdamW(L.adapter().values(), lr=1e-4)
        if old and "seconds_per_step" in old:
            D.update({k: old[k] for k in ("seconds_per_step", "peak_gib")})
            write(D, dev)
            return say(f"strengths updated, used {clock.used / 60:.1f} min")
        for s in ("report", "input_only", "observer"):
            for i in range(8):
                if i == 2:
                    t0 = time.time()
                X, r = batch(L, cfg, D["alpha"], i, "speed")
                _, see, Q, _, _ = prepare(L, X, r, "train", s, T)
                learn(L, see, Q, T)
                opt.step()
                opt.zero_grad()
                clock.tick()
            D["seconds_per_step"][s] = (time.time() - t0) / 6
        D["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30 if a.device != "cpu" else None
        write(D, dev)
        return say(f"speed {D['seconds_per_step']}, peak memory {D['peak_gib']}, used {clock.used / 60:.1f} min")
    if not cfg["steps"] and a.stage == "all":
        raise SystemExit("fix the number of steps in the configuration first")
    with open(dev) as f:
        D = json.load(f)
    L.mean = {int(l): torch.tensor(v, device=a.device) for l, v in D["mean"].items()}
    alpha = D["alpha"]
    if a.stage == "pilot":
        return pilot(L, cfg, alpha, os.path.join(a.out, "pilot"), clock, say)
    for split in ("validation", "test"):
        evaluate(L, cfg, alpha, split, "report", False, os.path.join(a.out, f"{split}_untrained.json"), clock, os.path.join(a.out, f"{split}_features.pt"))
        say(f"untrained model, {split} done, used {clock.used / 60:.0f} min")
    for s, seed in cfg["runs"]:
        if s == "classifiers":
            classifiers(L, cfg, alpha, cfg["steps"], a.out, clock, say)
        else:
            w = train(L, cfg, alpha, s, seed, cfg["steps"], a.out, clock, say)
            c = torch.load(w, map_location=a.device, weights_only=True)
            [q.data.copy_(c[n]) for n, q in L.adapter().items()]
            for split in ("validation", "test"):
                evaluate(L, cfg, alpha, split, s, True, os.path.join(a.out, f"{split}_{s}_{seed}.json"), clock)
        say(f"{s} seed {seed} done, {gpu(L.dev)}, used {clock.used / 60:.0f} min")
    say("finished")


if __name__ == "__main__":
    np.random.seed(0)
    main()
