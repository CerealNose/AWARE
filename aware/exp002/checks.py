"""Do the interventions do what they claim?  python -m aware.exp002.checks [--device cuda:0]   Run before any training.
Each formula is written out a second time here, independently of lab.py, and compared with what the model really computed."""
import argparse
import json
import math
import os

import torch

from ..stats import jsd
from .lab import BAND, KINDS, PERMUTE, Lab, lists, rng
from .run import write

INSIDE = [k for k, v in KINDS.items() if v[0] != "text"]
Q = "Describe the list in one short sentence."


def capture(L, S, plan, layer, part):
    """The output of one part of one layer while reading, after any intervention, and all layer outputs."""
    got, all_ = {}, []
    mod = {"residual": L.layers[layer], "attention": L.layers[layer].self_attn, "mlp": L.layers[layer].mlp}[part]
    first = lambda o: (o[0] if isinstance(o, tuple) else o).detach().float().clone()
    h = [mod.register_forward_hook(lambda m, i, o: got.__setitem__("x", first(o)))] + [l.register_forward_hook(lambda m, i, o: all_.append(first(o))) for l in L.layers]
    C = L.read(S, plan)
    [x.remove() for x in h]
    return got["x"], all_, C


def expected(kind, x, alpha, seed, mean):
    """Second, independent statement of each formula. x: tokens x width."""
    op = kind.split("_")[1]
    if op == "noise":
        v = torch.randn(x.shape[1], generator=torch.Generator().manual_seed(seed)).to(x)
        return x + alpha * torch.outer(x.pow(2).sum(1).sqrt(), v / v.pow(2).sum().sqrt())
    if op == "shrink":
        return x - alpha * x
    if op == "erase":
        return x + alpha * (mean - x)
    if op == "roll":
        return x + alpha * (torch.stack([x[(i - 1) % len(x)] for i in range(len(x))]) - x)
    raise ValueError(kind)


def attention_by_hand(L, layer, x, kv, mask, pos):
    """Attention output of the question tokens, written out from the definition in 32-bit arithmetic."""
    a, cfg = L.layers[layer].self_attn, L.m.config
    H, G, D = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.hidden_size // cfg.num_attention_heads
    lin = lambda m, y: y @ m.weight.float().T + (m.bias.float() if m.bias is not None else 0)
    base = lambda m: getattr(m, "base", m)
    b, n = x.shape[:2]
    q, k, v = (lin(base(m), x).view(b, n, -1, D).transpose(1, 2) for m in (a.q_proj, a.k_proj, a.v_proj))
    theta = getattr(cfg, "rope_parameters", None) or {}
    f = 1 / (theta.get("rope_theta", getattr(cfg, "rope_theta", 1e4)) ** (torch.arange(0, D, 2, device=x.device).float() / D))
    ang = (pos[:, None, :, None].float() * f).repeat(1, 1, 1, 2)
    turn = lambda y: y * ang.cos() + torch.cat([-y[..., D // 2:], y[..., :D // 2]], -1) * ang.sin()
    K, V = torch.cat([kv[0].float(), turn(k)], 2), torch.cat([kv[1].float(), v], 2)
    K, V = K.repeat_interleave(H // G, 1), V.repeat_interleave(H // G, 1)
    m0 = K.shape[2] - n
    see = mask[:, None, None, :].bool() & (torch.arange(K.shape[2], device=x.device)[None, None, None] <= m0 + torch.arange(n, device=x.device)[None, None, :, None])
    w = (turn(q) @ K.transpose(2, 3) / D ** .5).masked_fill(~see, -math.inf).softmax(-1)
    return lin(a.o_proj, (torch.nan_to_num(w) @ V).transpose(1, 2).reshape(b, n, H * D))


def question_pass(L, C, layer, text=Q):
    """Real input and output of one attention layer while a question is read from the memory C."""
    got = {}
    a = L.layers[layer].self_attn
    h = a.register_forward_hook(lambda m, i, k, o: got.update(x=(k.get("hidden_states") if "hidden_states" in k else i[0]).detach().float(), y=o[0].detach().float()), with_kwargs=True)
    with torch.no_grad():
        z = L.ask(C, [text] * len(C["mask"]))
    h.remove()
    ids, m = L.pad([L.tok.encode(text + "<|im_end|>\n<|im_start|>assistant\n")] * len(C["mask"]))
    mask = torch.cat([C["mask"], m], 1)
    return got["x"], got["y"], mask, (mask.cumsum(1) - 1).clamp_min(0)[:, C["mask"].shape[1]:], z


def rel(a, b):
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def run(L, S, layer=2, alpha=.7, tol=.02, least=1e-3):
    """All mathematical checks on one layer. `tol` allows for the model's 16-bit rounding."""
    n, out = len(S), {}
    plan = lambda k, a=alpha: [dict(kind=k, layer=layer, alpha=a, target=1 + i % 4, seed=11 + i) for i in range(n)]
    with torch.no_grad():
        clean = L.read(S)
        z0 = L.ask(clean, [Q] * n)
        z_again = L.ask(L.read(S), [Q] * n)
        out["repeat run identical"] = torch.equal(z0, z_again)
        out["sham identical, every kind"] = all(torch.equal(z0, L.ask(L.read(S, plan(k, 0.)), [Q] * n)) for k in INSIDE)
        for k in INSIDE:
            part, r = KINDS[k][0], {}
            if part != "cache":
                raw, base, _ = capture(L, S, None, layer, part)
                new, after, C = capture(L, S, plan(k), layer, part)
                e, err, untouched = [], [], True
                for i, p in enumerate(plan(k)):
                    a, b = C["spans"][i][p["target"]]
                    want = expected(k, raw[i, a:b], p["alpha"], p["seed"], L.mean.get(layer))
                    err.append(rel(new[i, a:b] - raw[i, a:b], want - raw[i, a:b]))
                    keep = torch.ones(raw.shape[1], dtype=bool)
                    keep[a:b] = False
                    untouched &= torch.equal(new[i, keep], raw[i, keep])
                    e.append(all(torch.equal(x[i, :a], y[i, :a]) for x, y in zip(base, after)))
                r = dict(error_of_change=max(err), other_tokens_untouched=bool(untouched), earlier_tokens_untouched_in_all_layers=all(e), earlier_layers_untouched=all(torch.equal(x, y) for x, y in zip(base[:layer], after[:layer])))
                r["ok"] = r["error_of_change"] < 5 * tol and r["other_tokens_untouched"] and r["earlier_tokens_untouched_in_all_layers"] and r["earlier_layers_untouched"]
            else:
                C = L.read(S, plan(k))
                same = [torch.equal(a, b) for l, (x, y) in enumerate(zip(clean["kv"], C["kv"])) if not layer <= l < layer + BAND for a, b in zip(x, y)]
                x, y0, mask, pos, _ = question_pass(L, clean, layer)
                x1, y1, _, _, _ = question_pass(L, C, layer)
                h0, h1 = attention_by_hand(L, layer, x, clean["kv"][layer], mask, pos), attention_by_hand(L, layer, x1, C["kv"][layer], mask, pos)
                q = mask[:, -y0.shape[1]:].bool()
                r = dict(other_layers_untouched=all(same), layer_input_unchanged=torch.equal(x, x1), hand_calculation_error=rel(h0[q], y0[q]), error_of_predicted_change=rel((h1 - h0)[q], (y1 - y0)[q]), size_of_change=float((y1 - y0)[q].norm() / y0[q].norm()))
                r["ok"] = r["other_layers_untouched"] and r["layer_input_unchanged"] and r["hand_calculation_error"] < tol and r["error_of_predicted_change"] * r["size_of_change"] < tol and r["size_of_change"] > least
            out[k] = r
        # negative control: moving keys and values together
        C = L.read(S, plan(PERMUTE, 1.))
        x, y0, mask, pos, _ = question_pass(L, clean, layer)
        _, y1, _, _, z1 = question_pass(L, C, layer)
        dbl = lambda kv: tuple(t.float() for t in kv)
        h0, h1 = attention_by_hand(L, layer, x, dbl(clean["kv"][layer]), mask, pos), attention_by_hand(L, layer, x, dbl(C["kv"][layer]), mask, pos)
        q = mask[:, -y0.shape[1]:].bool()
        sep = L.read(S)
        for i, p in enumerate(plan(PERMUTE, 1.)):  # the same move for values alone must show up
            a, b = sep["spans"][i][p["target"]]
            sep["kv"][layer][1][i, :, a:b] = C["kv"][layer][1][i, :, a:b]
        h2 = attention_by_hand(L, layer, x, dbl(sep["kv"][layer]), mask, pos)
        out[PERMUTE] = dict(memory_changed=not torch.equal(clean["kv"][layer][0], C["kv"][layer][0]), change_by_hand_32bit=rel(h1[q], h0[q]), change_in_model=rel(y1[q], y0[q]), change_if_values_move_alone=rel(h2[q], h0[q]), effect_on_next_word=float(jsd(z1.log_softmax(-1), z0.log_softmax(-1)).max()))
        o = out[PERMUTE]
        o["ok"] = o["memory_changed"] and o["change_by_hand_32bit"] < 1e-4 and o["change_in_model"] < tol and o["change_if_values_move_alone"] > 100 * o["change_by_hand_32bit"]
    out["all ok"] = bool(out["repeat run identical"] and out["sham identical, every kind"] and all(out[k]["ok"] for k in [*INSIDE, PERMUTE]))
    return out


def matching(L, cfg, alpha, n=60):
    """Do strengths fitted on development lists give the same effect on other lists? Every kind, layer and target."""
    X = lists("dev", n, "matching")
    S, out = [x["sentences"] for x in X], {}
    with torch.no_grad():
        base = L.ask(L.read(S), [Q] * n).log_softmax(-1)
        for c, by in alpha.items():
            k, l = c.split("/")
            for t, a in by.items():
                if a is None:
                    continue
                r = rng("matching", c, t)
                J = jsd(L.ask(L.read(S, [dict(kind=k, layer=int(l), alpha=a, target=r.randrange(5), seed=r.randrange(2**31)) for _ in X]), [Q] * n).log_softmax(-1), base)
                out[f"{c}/{t}"] = float(J.median())
        r = rng("matching", PERMUTE)
        out["noise floor (negative control)"] = float(jsd(L.ask(L.read(S, [dict(kind=PERMUTE, layer=8, alpha=1., target=r.randrange(5), seed=i) for i in range(n)]), [Q] * n).log_softmax(-1), base).median())
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--config", default="configs/experiment_002.json")
    p.add_argument("--out", default="results/experiment_002")
    a = p.parse_args()
    with open(a.config) as f:
        cfg = json.load(f)
    L = Lab(**cfg["model"], device=a.device, rank=cfg["rank"])
    S = [x["sentences"] for x in lists("dev", 16, "checks")]
    layers = sorted(cfg["layers"]["train"] + cfg["layers"]["held_out"])
    L.mean = L.read([x["sentences"] for x in lists("dev", cfg["lists"]["dev"], "dev")], keep=layers)["mean"]
    R = dict(mathematical={str(l): run(L, S, l) for l in layers})
    for l, r in R["mathematical"].items():
        print("layer", l, "all ok:", r["all ok"], {k: v for k, v in r.items() if isinstance(v, dict) and not v["ok"]}, flush=True)
    dev = os.path.join(a.out, "dev.json")
    if os.path.exists(dev):
        with open(dev) as f:
            D = json.load(f)
        R["matching"] = matching(L, cfg, D["alpha"])
        for k, v in R["matching"].items():  # a setting whose effect does not hold on new lists is not used
            if "/" in k and not .5 <= v / float(k.split("/")[2]) <= 2:
                D["alpha"][k.rsplit("/", 1)[0]][k.split("/")[2]] = None
        write(D, dev)
        x = [(k, v / float(k.split("/")[2])) for k, v in R["matching"].items() if "/" in k]
        print("effect on new lists, as a multiple of its target: within a factor of two", sum(.5 <= v <= 2 for _, v in x), "of", len(x), "| outside:", {k: round(v, 2) for k, v in x if not .5 <= v <= 2}, "| noise floor", R["matching"]["noise floor (negative control)"], flush=True)
    with open(os.path.join(a.out, "checks.json"), "w") as f:
        json.dump(R, f, indent=1)


if __name__ == "__main__":
    main()
