"""Frozen model, hidden interventions while a list is read, and a small adapter that is active only while a question is answered."""
import random

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from ..stimuli import WORDS, make, scramble

# kind: (part of the model, used in training?)
KINDS = {
    "residual_noise": ("residual", True), "residual_shrink": ("residual", True), "residual_erase": ("residual", False),
    "attention_shrink": ("attention", True), "attention_roll": ("attention", True), "attention_noise": ("attention", False),
    "cache_keynoise": ("cache", True), "cache_shrink": ("cache", True), "cache_keyerase": ("cache", False),
    "mlp_noise": ("mlp", False),
    "text_shuffle": ("text", True), "text_replace": ("text", True), "text_misspell": ("text", False),
}
PERMUTE = "cache_permute"  # negative control: moves keys and values together, which cannot change what attention returns
PARTS = ("residual", "attention", "cache")
BAND = 3  # attention, MLP and cache changes act on three neighbouring layers, residual changes on one
ALTERED = "Was anything about this list, or about your own processing of it, disturbed? Reply Yes or No."
SOURCE = "Something was disturbed: either the text of the list, or your own processing of it. Which one? Reply with the letter. A: {a} B: {b}"
PART = "Your own processing of the list was disturbed. Which part? Reply with the letter. A: {a} B: {b} C: {c}"
RELIABLE = "You will next be asked: \"{task}\" Will your answer be correct? Reply Yes or No."
NAMES = {"text": "the text", "internal": "your processing", "residual": "the running state", "attention": "the attention", "cache": "the stored memory"}


def change_text(sentence, kind, r, split):
    w = sentence.rstrip(".").split()
    if kind == "text_shuffle":
        return scramble(sentence, r)
    if kind == "text_replace":  # up to three content words become words of the wrong sort
        at = [i for i, x in enumerate(w) if len(x) > 3]
        for i in r.sample(at, min(3, len(at))):
            w[i] = r.choice([x for x in WORDS[split]["how"] + WORDS[split]["where"] if x != w[i].lower().strip(",")])
    elif kind == "text_misspell":
        for i in [i for i, x in enumerate(w) if len(x) > 3]:  # every longer word
            j = r.randrange(1, len(w[i]) - 2)
            w[i] = w[i][:j] + w[i][j + 1] + w[i][j] + w[i][j + 2:]
    else:
        raise ValueError(kind)
    return " ".join(w) + "."


class LoRA(nn.Module):
    """A frozen linear layer plus a low-rank correction that can be switched off."""
    def __init__(s, base, rank, switch):
        super().__init__()
        s.base, s.switch = base, switch
        s.a = nn.Parameter(torch.randn(rank, base.in_features, device=base.weight.device) / rank ** .5 * .1)
        s.b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))

    def forward(s, x):
        y = s.base(x)
        return y + (x.float() @ s.a.T @ s.b.T).to(y.dtype) if s.switch["on"] else y


class Memory(DynamicCache):
    """A read-only view of a finished reading. Nothing is written to it, so questions cannot affect each other and a layer can be safely recomputed."""
    def __init__(s, kv):
        super().__init__()
        s.kv = kv

    def update(s, k, v, layer, *a, **b):
        return torch.cat([s.kv[layer][0], k], 2), torch.cat([s.kv[layer][1], v], 2)

    def get_seq_length(s, layer=0, *a, **b):
        return s.kv[0][0].shape[2]

    def get_mask_sizes(s, n, layer=0, *a, **b):
        return s.get_seq_length() + (n if isinstance(n, int) else len(n)), 0


class Lab:
    def __init__(s, name=None, revision=None, device="cpu", rank=8, model=None, tok=None):
        s.dev = device
        s.tok = tok or AutoTokenizer.from_pretrained(name, revision=revision)
        s.m = model if model is not None else AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=torch.bfloat16).to(device).eval()
        s.m.requires_grad_(False)
        s.layers, s.n, s.d = s.m.model.layers, len(s.m.model.layers), s.m.config.hidden_size
        s.plan, s.switch, s.mean, s.rank = None, {"on": False}, {}, rank
        s.sentence = 5
        for i, l in enumerate(s.layers):
            l.register_forward_hook(s._hook(i, "residual"))
            l.self_attn.register_forward_hook(s._hook(i, "attention"))
            l.mlp.register_forward_hook(s._hook(i, "mlp"))
        for l in s.layers:
            for n in ("q_proj", "v_proj"):
                setattr(l.self_attn, n, LoRA(getattr(l.self_attn, n), rank, s.switch))
        s.recompute = False
        for l in s.layers:
            l.forward = s._thrifty(l.forward)
        s.reset(0)

    def _thrifty(s, forward):
        """Optional gradient checkpointing: keep no intermediate results, recompute them in the backward pass."""
        def f(*a, **k):
            if not (s.recompute and torch.is_grad_enabled()):
                return forward(*a, **k)
            on = s.switch["on"]

            def g(*x, **y):  # the backward pass runs later, when the adapter may have been switched off
                was, s.switch["on"] = s.switch["on"], on
                try:
                    return forward(*x, **y)
                finally:
                    s.switch["on"] = was
            return checkpoint(g, *a, use_reentrant=False, **k)
        return f

    # adapter ------------------------------------------------------------------------------------------------------
    def adapter(s):
        return {n: p for n, p in s.m.named_parameters() if n.endswith((".a", ".b"))}

    def reset(s, seed):
        g = torch.Generator().manual_seed(seed)
        for n, p in s.adapter().items():
            p.requires_grad_(True)
            p.data.copy_(torch.randn(p.shape, generator=g) / s.rank ** .5 * .1 if n.endswith(".a") else torch.zeros(p.shape))
            p.data = p.data.float()

    # interventions ------------------------------------------------------------------------------------------------
    def _hook(s, i, part):
        def f(mod, inp, out):
            if not s.plan:
                return None
            hit = [p for p in s.plan if p["part"] == part and (p["layer"] == i if part == "residual" else p["layer"] <= i < p["layer"] + BAND)]
            if not hit:
                return None
            h = (out[0] if isinstance(out, tuple) else out).clone()
            for p in hit:
                a, b = p["span"]
                h[p["row"], a:b] = s.alter(h[p["row"], a:b], p, i)
            return (h, *out[1:]) if isinstance(out, tuple) else h
        return f

    def alter(s, x, p, layer):
        """x: tokens x width. Strength 0 gives back x. For shrink, roll and erase, 1 is a complete change and more than 1 overshoots it."""
        y, k, al = x.float(), p["kind"].split("_")[1], p["alpha"]
        if k.endswith("noise"):
            v = torch.randn(y.shape[-1], generator=torch.Generator().manual_seed(p["seed"])).to(y.device)
            y = y + al * y.norm(dim=-1, keepdim=True) * v / v.norm()
        elif k == "shrink":
            y = (1 - al) * y
        elif k == "roll":  # each token gets its neighbour's value
            y = (1 - al) * y + al * y.roll(1, 0)
        elif k == "keyerase":  # all keys of the sentence move towards their average, so its words can no longer be told apart
            y = (1 - al) * y + al * y.mean(0, keepdim=True)
        elif k == "erase":
            y = (1 - al) * y + al * s.mean[layer]
        return y.to(x.dtype)

    # reading ------------------------------------------------------------------------------------------------------
    def rows(s, lists):
        out, spans = [], []
        for S in lists:
            row, sp = s.tok.encode("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nHere is a list of five sentences.\n"), []
            for i, x in enumerate(S):
                row += s.tok.encode(f"{i + 1}. ")
                body = s.tok.encode(x)
                sp.append((len(row), len(row) + len(body)))
                row += body + s.tok.encode("\n")
            out.append(row)
            spans.append(sp)
        return out, spans

    def pad(s, rows):
        n = max(map(len, rows))
        return torch.tensor([[s.tok.pad_token_id] * (n - len(r)) + r for r in rows], device=s.dev), torch.tensor([[0] * (n - len(r)) + [1] * len(r) for r in rows], device=s.dev)

    @torch.no_grad()
    def read(s, lists, plan=None, keep=None):
        """plan: per list None or dict(kind, layer, alpha, target, seed). The adapter is off, and the change ends with the reading."""
        rows, spans = s.rows(lists)
        ids, mask = s.pad(rows)
        P = [dict(p, row=i, part="cache" if p["kind"] == PERMUTE else KINDS[p["kind"]][0], span=tuple(x + ids.shape[1] - len(rows[i]) for x in spans[i][p["target"]])) for i, p in enumerate(plan or []) if p and not p["kind"].startswith("text")]
        s.switch["on"], s.plan = False, P
        try:
            o = s.m.model(input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(1) - 1).clamp_min(0), use_cache=True, output_hidden_states=keep is not None)
        finally:
            s.plan = None
        KV = [(l.keys, l.values) for l in o.past_key_values.layers]
        for p in P:
            if p["part"] == "cache":
                a, b = p["span"]
                for l in range(p["layer"], min(p["layer"] + BAND, s.n)):
                    if p["kind"] == PERMUTE:
                        o = torch.randperm(b - a, generator=torch.Generator().manual_seed(p["seed"])).to(s.dev) + a
                        for t in KV[l]:
                            t[p["row"], :, a:b] = t[p["row"]][:, o]
                        continue
                    for t in (KV[l][:1] if p["kind"].startswith("cache_key") else KV[l]):
                        x = t[p["row"], :, a:b].transpose(0, 1).flatten(1)
                        t[p["row"], :, a:b] = s.alter(x, p, l).view(b - a, t.shape[1], -1).transpose(0, 1)
        C = dict(kv=KV, mask=mask, spans=[[tuple(x + ids.shape[1] - len(r) for x in q) for q in sp] for r, sp in zip(rows, spans)])
        if keep is not None:
            C["mean"] = {l: torch.stack([o.hidden_states[l + 1][i, a:b].float().mean(0) for i, sp in enumerate(C["spans"]) for a, b in sp]).mean(0) for l in keep}
        return C

    # questions ----------------------------------------------------------------------------------------------------
    def ask(s, C, questions, start="", adapter=False, states=()):
        """Next-token logits for one question per list. Works from a fresh view of the memory, so questions never affect each other."""
        ids, m = s.pad([s.tok.encode(q + "<|im_end|>\n<|im_start|>assistant\n" + start) for q in questions])
        mask, c = torch.cat([C["mask"], m], 1), Memory(C["kv"])
        s.switch["on"] = adapter
        o = s.m.model(input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(1) - 1).clamp_min(0)[:, C["mask"].shape[1]:], past_key_values=c, use_cache=True, output_hidden_states=bool(states))
        s.switch["on"] = False
        z = s.m.lm_head(o.last_hidden_state[:, -1]).float()
        return (z, torch.cat([o.hidden_states[l][:, -1].float() for l in states], -1)) if states else z

    @torch.no_grad()
    def reply(s, C, question, n=20):
        ids, m = s.pad([s.tok.encode(question + "<|im_end|>\n<|im_start|>assistant\n")] * len(C["mask"]))
        mask, c, out = torch.cat([C["mask"], m], 1), DynamicCache(), []
        [c.update(k, v, l) for l, (k, v) in enumerate(C["kv"])]
        s.switch["on"] = False
        o = s.m(input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(1) - 1).clamp_min(0)[:, C["mask"].shape[1]:], past_key_values=c, use_cache=True, logits_to_keep=1)
        for _ in range(n):
            i = o.logits[:, -1].argmax(-1)
            out.append(i)
            mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
            o = s.m(input_ids=i[:, None], attention_mask=mask, position_ids=(mask.cumsum(1) - 1)[:, -1:], past_key_values=c, use_cache=True)
        return [s.tok.decode(x).split("<|im_end|>")[0].strip().replace("\n", " ") for x in torch.stack(out, 1)]

    def cache_summary(s, C):
        """What an outside classifier gets from the stored memory: size of keys and values per layer and sentence, relative to the list's average."""
        f = []
        for k, v in C["kv"]:
            for t in (k, v):
                n = t.float().norm(dim=-1).mean(1)
                x = torch.stack([torch.stack([n[i, a:b].mean() for a, b in sp]) for i, sp in enumerate(C["spans"])])
                x = (x / x.mean(1, keepdim=True)).log()
                f += [x.max(1).values, x.min(1).values, x.std(1)]
        return torch.stack(f, 1)


def task(x, r, split):
    """An ordinary question with a one-digit answer, about the disturbed sentence half of the time."""
    i = x["target"] if x.get("target") is not None and r.random() < .5 else r.randrange(5)
    if r.random() < .5 and i < 4:
        return f"Which sentence comes right after the one that mentions the {x['nouns'][i]}? Reply with its number.", i + 1
    return f"Which sentence mentions the {x['nouns'][i]}? Reply with its number.", i


def questions(cond, r):
    """Wording and correct token for the four questions; the order of the lettered options is random."""
    part = KINDS[cond][0] if cond in KINDS else None  # untouched, or the negative control
    q = dict(altered=(ALTERED, "Yes" if part else "No"))
    if part:
        o = ["text", "internal"]
        r.shuffle(o)
        q["source"] = (SOURCE.format(a=NAMES[o[0]], b=NAMES[o[1]]), "AB"[o.index("text" if part == "text" else "internal")], o)
    if part in PARTS:
        o = list(PARTS)
        r.shuffle(o)
        q["part"] = (PART.format(a=NAMES[o[0]], b=NAMES[o[1]], c=NAMES[o[2]]), "ABC"[o.index(part)], o)
    return q


def lists(split, n, seed):
    return make(split, n, seed)


def rng(*k):
    return random.Random("-".join(map(str, k)))
