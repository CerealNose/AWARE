"""Small, checkable statistics. Resampling keeps all trials from one list together."""
import numpy as np


def boot(values, groups, n=10000, seed=0):
    """Mean with a 95% percentile interval and a two-sided bootstrap p-value against zero."""
    v, g = np.asarray(values, float), np.unique(groups, return_inverse=True)[1]
    s, c = np.bincount(g, v), np.bincount(g)
    i = np.random.default_rng(seed).integers(0, len(s), (n, len(s)))
    m = s[i].sum(1) / c[i].sum(1)
    p = 2 * min((np.sum(m <= 0) + 1) / (n + 1), (np.sum(m >= 0) + 1) / (n + 1))
    return dict(mean=float(v.mean()), low=float(np.quantile(m, .025)), high=float(np.quantile(m, .975)), p=float(min(1, p)), n=len(v), lists=len(s))


def holm(p):
    """Holm-adjusted p-values for a dict of tests."""
    out, last = {}, 0.
    for i, (k, x) in enumerate(sorted(p.items(), key=lambda t: t[1])):
        last = max(last, min(1., x * (len(p) - i)))
        out[k] = last
    return out


def auc(a, b):
    """Probability that a value from a exceeds one from b, ties counted half."""
    a, b = np.asarray(a, float)[:, None], np.asarray(b, float)[None]
    return float(((a > b) + .5 * (a == b)).mean())


def jsd(p, q):
    """Jensen-Shannon divergence (nats) between rows of log-probabilities."""
    import torch
    m = torch.logaddexp(p, q) - np.log(2)
    return .5 * ((p.exp() * (p - m)).sum(-1) + (q.exp() * (q - m)).sum(-1))
