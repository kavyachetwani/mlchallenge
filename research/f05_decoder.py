"""
Expected-F0.5-optimal set decoder for per-entity macro F0.5 (Amazon ML Challenge 2026 ER).

For one Source-1 entity with calibrated candidate probabilities p_1..p_n, pick the
prediction set (EMPTY or top-k by probability) that maximises expected F_beta,
where the metric scores an entity 1.0 if truth and prediction are both empty,
0.0 if exactly one is empty.

Theory: Ye, Chai, Lee, Chieu (ICML 2012), "Optimizing F-measures: a tale of two
approaches" - under independence the optimal set is a top-k set (Thm. 9).
Dembczynski et al. (NeurIPS 2011) GFM handles P(empty) explicitly.

Optional q0 = P(entity has NO match) from a separate entity-level (NIL) model.
If given, we use "independence conditioned on non-empty", rescaled so that
P(empty) = q0. Since the empty outcome contributes F=0 to any non-empty
prediction, E_q0[F(top-k)] = (1 - q0) / (1 - prod(1-p)) * E_ind[F(top-k)].

Complexity: O(n^2) per k, O(n^3) total; trivial for n <= 100.
"""
from itertools import product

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
    """Expected F_beta of predicting top-k (k=1..n) under independence.
    Returns array ef where ef[k-1] = E[F(top-k)]."""
    b2 = beta * beta
    n = len(p_sorted)
    ef = np.zeros(n)
    for k in range(1, n + 1):
        pa = _poisson_binomial_pmf(p_sorted[:k])       # true positives inside prediction
        pb = _poisson_binomial_pmf(p_sorted[k:])       # true positives outside prediction
        a = np.arange(k + 1)[:, None]
        b = np.arange(n - k + 1)[None, :]
        f = (1 + b2) * a / (b2 * (a + b) + k)          # a=0 -> 0
        ef[k - 1] = (pa[:, None] * pb[None, :] * f).sum()
    return ef


def decode(cand_ids, probs, beta=0.5, q0=None, max_k=None):
    """Return (chosen_ids, expected_score) for one S1 entity.

    cand_ids : list of candidate entity ids
    probs    : calibrated match probabilities (same order)
    q0       : optional calibrated P(no true match); default = prod(1-p)
    max_k    : optional cap on predicted set size
    """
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
    """Exact per-entity metric as specified by the organisers."""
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


# ----------------------------------------------------------------------------- tests
def _brute_force_best(p, beta=0.5):
    """Enumerate every subset & every outcome (independence) -> best expected F."""
    n = len(p)
    best = -1
    for mask in product([0, 1], repeat=n):
        pred = {i for i in range(n) if mask[i]}
        ev = 0.0
        for y in product([0, 1], repeat=n):
            pr = np.prod([p[i] if y[i] else 1 - p[i] for i in range(n)])
            ev += pr * f_beta({i for i in range(n) if y[i]}, pred, beta)
        best = max(best, ev)
    return best


if __name__ == "__main__":
    # organiser example: pred 3, truth 2 (both correct) -> 0.714
    assert abs(f_beta({"S2-00047", "S3-00812"}, {"S2-00047", "S2-00193", "S3-00812"}) - 0.7142857) < 1e-6
    assert f_beta(set(), set()) == 1.0 and f_beta(set(), {"x"}) == 0.0 and f_beta({"x"}, set()) == 0.0

    rng = np.random.default_rng(0)
    for _ in range(300):
        n = rng.integers(1, 7)
        p = rng.beta(0.5, 0.8, size=n)
        ids = list(range(n))
        _, score = decode(ids, p)
        assert abs(score - _brute_force_best(p)) < 1e-9, (p, score)

    # intuition checks
    print("single cand p=0.40 ->", decode(["a"], [0.40]))   # empty (0.6 > 0.4)
    print("single cand p=0.55 ->", decode(["a"], [0.55]))   # predict a
    print("p=(0.9,0.3)        ->", decode(["a", "b"], [0.9, 0.3]))
    print("p=(0.9,0.8)        ->", decode(["a", "b"], [0.9, 0.8]))
    print("p=(0.9,) q0=0.5    ->", decode(["a"], [0.9], q0=0.5))
    print("ALL TESTS PASSED (decoder == brute-force optimum over all subsets)")
