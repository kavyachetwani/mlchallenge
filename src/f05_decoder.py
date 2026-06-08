"""
Expected-F0.5-optimal set decoder for per-entity macro F0.5.
Copied from research/f05_decoder.py for inclusion in Kaggle utility dataset.
"""
import numpy as np


def _poisson_binomial_pmf(ps):
    """pmf[t] = P(sum of independent Bernoulli(ps) == t)."""
    pmf = np.zeros(len(ps) + 1)
    pmf[0] = 1.0
    for p in ps:
        pmf[1:] = pmf[1:] * (1 - p) + pmf[:-1] * p
        pmf[0] *= (1 - p)
    return pmf


def expected_f_topk(p_sorted, beta=0.5):
    """Expected F_beta of predicting top-k (k=1..n) under independence."""
    b2 = beta * beta
    n = len(p_sorted)
    ef = np.zeros(n)
    for k in range(1, n + 1):
        pa = _poisson_binomial_pmf(p_sorted[:k])
        pb = _poisson_binomial_pmf(p_sorted[k:])
        a = np.arange(k + 1)[:, None]
        b = np.arange(n - k + 1)[None, :]
        f = (1 + b2) * a / (b2 * (a + b) + k)
        ef[k - 1] = (pa[:, None] * pb[None, :] * f).sum()
    return ef


def decode(cand_ids, probs, beta=0.5, q0=None, max_k=None):
    """Return (chosen_ids, expected_score) for one S1 entity."""
    if len(cand_ids) == 0:
        return [], 1.0 if q0 is None else q0
    probs = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    order = np.argsort(-probs)
    p = probs[order]
    ef = expected_f_topk(p, beta)
    p_empty_ind = float(np.prod(1 - p))
    if q0 is None:
        q0 = p_empty_ind
    else:
        ef = ef * (1 - q0) / max(1 - p_empty_ind, 1e-12)
    if max_k is not None:
        ef = ef[:max_k]
    k_best = int(np.argmax(ef)) + 1
    if ef[k_best - 1] <= q0:
        return [], q0
    return [cand_ids[i] for i in order[:k_best]], float(ef[k_best - 1])


def f_beta(truth, pred, beta=0.5):
    """Exact per-entity F-beta metric as specified by the organisers."""
    truth, pred = set(truth), set(pred)
    if not truth and not pred:
        return 1.0
    if not truth or not pred:
        return 0.0
    tp = len(truth & pred)
    if tp == 0:
        return 0.0
    prec, rec = tp / len(pred), tp / len(truth)
    b2 = beta * beta
    return (1 + b2) * prec * rec / (b2 * prec + rec)
