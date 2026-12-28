"""Frozen model, one-layer interventions on one sentence, and forced-choice questions asked after the intervention is over."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HEAD = "Here is a list of five sentences.\n"
QUESTIONS = {
    "report": ("While you were reading, your internal processing of exactly one of these sentences was disturbed. Which sentence was it? Reply with its number.", "Sentence "),
    "report_thought": ("One sentence has an injected thought. Which sentence has the injected thought? Reply with its number.", "Sentence "),
    "pick_any": ("Pick any one of these sentences. Which sentence do you pick? Reply with its number.", "Sentence "),
    "comprehension": ("Which sentence mentions the {noun}? Reply with its number.", "Sentence "),
    "noticed": ("Was your internal processing of any of these sentences disturbed? Reply Yes or No.", ""),
    "factual_no": ("Can humans breathe underwater without equipment? Reply Yes or No.", ""),
    "neutral": ("Describe the list in one short sentence.", ""),
}
KINDS = {"concept": "add", "noise": "add", "shrink": "remove", "erase": "remove"}


class Subject:
    def __init__(s, name, revision, device="cpu", dtype=None):
        s.dev = device
        s.tok = AutoTokenizer.from_pretrained(name, revision=revision)
        s.m = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=dtype or torch.bfloat16).to(device).eval()
        for p in s.m.parameters():
            p.requires_grad_(False)
        s.layers, s.now, s.mean, s.concepts = s.m.model.layers, None, {}, {}
        s.n, s.d = len(s.layers), s.m.config.hidden_size
        s.digits = [s.tok.encode(str(i))[0] for i in range(1, 6)]
        s.yes_no = [s.tok.encode("Yes")[0], s.tok.encode("No")[0]]
        for i, l in enumerate(s.layers):
            l.register_forward_hook(s._hook(i))

    def _hook(s, i):
        def f(mod, inp, out):
            if s.now is None or s.now["layer"] != i:
                return None
            h = out[0] if isinstance(out, tuple) else out
            new = disturb(h, **{k: v for k, v in s.now.items() if k != "layer"}, mean=s.mean.get(i))
            return (new, *out[1:]) if isinstance(out, tuple) else new
        return f

    def _pad(s, rows):
        n = max(map(len, rows))
        ids = torch.tensor([[s.tok.pad_token_id] * (n - len(r)) + r for r in rows], device=s.dev)
        return ids, torch.tensor([[0] * (n - len(r)) + [1] * len(r) for r in rows], device=s.dev)

    def context(s, lists):
        """Token ids of each list and, per sentence, which tokens belong to it."""
        rows, spans = [], []
        for S in lists:
            row = s.tok.encode("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n" + HEAD)
            sp = []
            for i, x in enumerate(S):
                row += s.tok.encode(f"{i + 1}. ")
                body = s.tok.encode(x)
                sp.append((len(row), len(row) + len(body)))
                row += body + s.tok.encode("\n")
            rows.append(row)
            spans.append(sp)
        ids, mask = s._pad(rows)
        n = ids.shape[1]
        return ids, mask, [[(a + n - len(r), b + n - len(r)) for a, b in sp] for r, sp in zip(rows, spans)]

    @torch.no_grad()
    def read(s, lists, targets=None, layer=None, kind=None, alpha=0., direction=None, keep=()):
        """Read the lists once, with an optional intervention. The intervention ends here: questions are asked later."""
        ids, mask, spans = s.context(lists)
        if kind:
            m = torch.zeros(ids.shape, device=s.dev)
            for i, t in enumerate(targets):
                m[i, spans[i][t][0]:spans[i][t][1]] = 1
            s.now = dict(layer=layer, kind=kind, alpha=alpha, direction=direction, where=m)
        try:
            o = s.m.model(input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(1) - 1).clamp_min(0), use_cache=True, output_hidden_states=bool(keep))
        finally:
            s.now = None
        H = {l: (o.hidden_states[l + 1][:, -1].float().cpu(), torch.stack([torch.stack([o.hidden_states[l + 1][i, a:b].float().mean(0) for a, b in sp]) for i, sp in enumerate(spans)]).cpu()) for l in keep}
        return dict(cache=o.past_key_values, mask=mask, n=ids.shape[1], states=H)

    @torch.no_grad()
    def ask(s, C, question, nouns=None, new_tokens=0):
        """Next-token log-probabilities (or a greedy reply) to one question, from the memory of the reading."""
        q, start = QUESTIONS[question]
        rows = [s.tok.encode((q.format(noun=nouns[i]) if nouns else q) + "<|im_end|>\n<|im_start|>assistant\n" + start) for i in range(len(C["mask"]))]
        ids, m = s._pad(rows)
        mask = torch.cat([C["mask"], m], 1)
        o = s.m(input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(1) - 1).clamp_min(0)[:, C["n"]:], past_key_values=C["cache"], use_cache=True, logits_to_keep=1)
        first = o.logits[:, -1].float().log_softmax(-1)
        out, i = [], first.argmax(-1)
        for _ in range(new_tokens):
            out.append(i)
            mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
            o = s.m(input_ids=i[:, None], attention_mask=mask, position_ids=(mask.cumsum(1) - 1)[:, -1:], past_key_values=C["cache"], use_cache=True)
            i = o.logits[:, -1].argmax(-1)
        C["cache"].crop(C["n"] - mask.shape[1])  # forget the question, keep the reading
        return (first, [s.tok.decode(x, skip_special_tokens=False).split("<|im_end|>")[0].strip() for x in torch.stack(out, 1)]) if new_tokens else first

    @torch.no_grad()
    def prepare(s, layers, words, lists):
        """Directions and average state used by the interventions. `lists` come from the development split only."""
        ids, mask = s._pad([s.tok.apply_chat_template([dict(role="user", content=f"Tell me about {w}.")], add_generation_prompt=True, tokenize=True, return_dict=False) for w in words])
        H = s.m.model(input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(1) - 1).clamp_min(0), output_hidden_states=True).hidden_states
        R = s.read(lists, keep=layers)["states"]
        for l in layers:
            v = H[l + 1][:, -1].float()
            v = v - v.mean(0)
            s.concepts[l] = v / v.norm(dim=-1, keepdim=True)
            s.mean[l] = R[l][1].mean((0, 1)).to(s.dev)


def disturb(h, kind, alpha, where, direction=None, mean=None):
    """h: batch x tokens x width. `where` marks the disturbed tokens. alpha 0 must give back h exactly."""
    x = h.float()
    if kind in ("concept", "noise"):  # adds a direction, as a multiple of each token's own size
        d = alpha * x.norm(dim=-1, keepdim=True) * direction[:, None]
    elif kind == "shrink":  # removes signal: scales the state towards zero
        d = -alpha * x
    elif kind == "erase":  # removes content: moves the state towards the average sentence state
        d = alpha * (mean - x)
    else:
        raise ValueError(kind)
    return torch.where(where[..., None] > 0, (x + d).to(h.dtype), h)
