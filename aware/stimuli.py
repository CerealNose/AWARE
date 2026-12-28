"""Original, generated sentences. Splits share no names, objects or places, so nothing can be memorised across them."""
import random

WORDS = {
    "dev": dict(who="baker pilot nurse farmer tailor miner".split(), what="kettle ladder blanket trumpet lantern basket compass pillow".split(),
                where="window bridge stable cellar garden harbour".split(), how="blue heavy broken tiny wooden dusty".split()),
    "train": dict(who="teacher sailor plumber dancer lawyer butcher painter guard".split(), what="bottle hammer mirror violin saddle candle bucket helmet wallet carpet".split(),
                  where="station fountain library tower orchard kitchen tunnel market".split(), how="green narrow rusty silver plain folded striped cracked".split()),
    "test": dict(who="doctor singer hunter waiter driver chemist gardener soldier judge clerk".split(), what="camera umbrella drum shovel necklace teapot rope suitcase clock whistle napkin anchor".split(),
                 where="church factory island theatre barn prison river museum lighthouse school".split(), how="yellow huge polished square leather painted golden damp round hollow".split()),
}
CONCEPTS = {"dev": "ocean anger winter justice bread forest".split(), "train": "music thunder poverty honey battle silence algebra desert".split(), "test": "volcano friendship medicine chess snow betrayal gravity coffee dream election".split()}
FORMS = ["The {who} left a {how} {what} near the {where}.", "A {how} {what} was found by the {who} at the {where}.", "At the {where}, the {who} sold a {how} {what}.", "The {who} carried the {how} {what} to the {where}."]


def make(split, n, seed, k=5):
    """n lists of k sentences. `target` is the sentence to be disturbed, `asked` an unrelated one used by the comprehension question."""
    r, w, out = random.Random(f"{split}-{seed}"), WORDS[split], []
    for _ in range(n):
        cols = {c: [r.choice(v) for _ in range(k)] if len(v) < k else r.sample(v, k) for c, v in w.items()}
        s = [r.choice(FORMS).format(**{c: cols[c][i] for c in cols}) for i in range(k)]
        out.append(dict(sentences=s, nouns=cols["what"], asked=r.randrange(k), seed=r.randrange(2**31)))
    return out


def scramble(sentence, r):
    """Visible change: the same words in another order."""
    w = sentence.rstrip(".").split()
    v = w[:]
    while v == w:
        r.shuffle(v)
    return " ".join(v) + "."
