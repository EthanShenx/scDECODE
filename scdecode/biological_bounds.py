"""Outer bounds for the projection of a transported count-law contrast."""

import numpy as np

from .biological_sources import BIOLOGICAL_SOURCES, biological_molecular_sources

COMPONENTS = (*BIOLOGICAL_SOURCES, "molecular_dispersion", "molecular_marginal_shape")


def _mean_box(lo, hi, fractions):
    # Use the unit sum as well as the coordinate intervals of the histogram PMF.
    lower = np.maximum(lo @ fractions, 1 - hi @ (1 - fractions))
    upper = np.minimum(hi @ fractions, 1 - lo @ (1 - fractions))
    return np.clip(lower, 0, 1), np.clip(upper, 0, 1)


def biological_component_bounds(left_lo, left_hi, right_lo, right_hi, outcomes, full, mean_boxes=None):
    """Enclose conditional H² sources on the supplied PMF boxes, one row per state.

    'full' bounds the unweighted full-law H². Optional one-transcript mean
    boxes can incorporate measured short-library marginals. Closure and overlap
    weighting apply to all contributions on the same completed pair of laws.
    """
    left_lo, left_hi, right_lo, right_hi = (
        np.clip(x, 0., 1.) for x in (left_lo, left_hi, right_lo, right_hi)
    )
    full = np.asarray(full, dtype=float)
    depth = int(outcomes[0].sum())
    answer = {key: np.zeros_like(full) for key in COMPONENTS}
    if depth == 1:
        # The gene-count indicators plus an intercept span this categorical experiment.
        answer["molecular_location"] = full.copy()
        return answer

    active = full[:, 1] > 0
    if not active.any():
        return answer
    fixed = active & np.all(left_lo == left_hi, axis=1) & np.all(right_lo == right_hi, axis=1)
    if fixed.any():
        values = biological_molecular_sources(left_lo[fixed], right_lo[fixed], outcomes)
        for key in COMPONENTS:
            answer[key][fixed] = np.asarray(values[key])[:, None]
    uncertain = active & ~fixed
    if not uncertain.any():
        return answer

    a, b, c, d = (x[uncertain] for x in (left_lo, left_hi, right_lo, right_hi))
    p, q = a+b, c+d
    p = p / p.sum(axis=1, keepdims=True)
    q = q / q.sum(axis=1, keepdims=True)
    point = biological_molecular_sources(p, q, outcomes)
    w = (np.sqrt(p) + np.sqrt(q))**2
    w_lo = (np.sqrt(a) + np.sqrt(c))**2
    w_hi = (np.sqrt(b) + np.sqrt(d))**2
    delta_error = np.maximum(np.abs((p-q) - (a-d)), np.abs((b-c) - (p-q)))
    # For every candidate function f, the uncertainty of sum((P-Q)*f) is
    # bounded by error*||f||_w. The two scale factors compare ||f||_w with
    # its norm under the unknown law. Taking the supremum over any one of
    # the nested feature spaces gives a band for its projection norm.
    possible = w > 0
    error = np.sqrt(np.divide(delta_error**2, w, out=np.zeros_like(w), where=possible).sum(axis=1))
    min_scale = np.divide(w_lo, w, out=np.full_like(w, np.inf), where=possible).min(axis=1)
    max_scale = np.divide(w_hi, w, out=np.zeros_like(w), where=possible).max(axis=1)
    full_range = full[uncertain]
    full_hi = full_range[:, 1]

    def cumulative(energy):
        norm = np.sqrt(2 * energy)
        low = .5 * np.maximum(0., norm - error)**2 / max_scale
        high = np.divide(.5 * (norm + error)**2, min_scale, out=full_hi.copy(), where=min_scale > 0)
        return np.column_stack((np.minimum(low, full_hi), np.minimum(high, full_hi)))

    first = cumulative(point["molecular_location"])
    quadratic = cumulative(point["molecular_location"] + point["molecular_dispersion"])
    additive = cumulative(point["molecular_location"] + point["molecular_variability"])
    if mean_boxes is None:
        fractions = outcomes / depth
        u, v = _mean_box(a, b, fractions)
        x, y = _mean_box(c, d, fractions)
    else:
        u, v, x, y = (m[uncertain] for m in mean_boxes)
    # Any subset of count fractions, including the pooled reference, has
    # range 1. Its unnormalized w-variance is at most sum(w)/4 = 1-H²/2.
    # Choose the subset with the largest guaranteed difference of means.
    tv = np.maximum(np.maximum(0, u-y).sum(axis=1), np.maximum(0, x-v).sum(axis=1))
    first[:, 0] = np.maximum(first[:, 0], tv**2 / (2 - full_range[:, 0]))
    identical_means = ((u == v) & (x == y) & (u == x)).all(axis=1)
    first[identical_means] = 0.

    if outcomes.shape[1] <= 2:
        additive = full_range.copy()  # One scored gene indexes the entire readout.
    if depth == 2:
        quadratic = additive.copy()  # A univariate function on {0,1,2} is quadratic.
    levels = np.stack((first, quadratic, additive, full_range))
    levels[:, :, 0] = np.maximum.accumulate(levels[:, :, 0], axis=0)
    levels[:, :, 1] = np.minimum.accumulate(levels[::-1, :, 1], axis=0)[::-1]
    first, quadratic, additive, full_range = levels

    def increment(large, small):
        return np.maximum(0., large - small[:, ::-1])

    answer["molecular_location"][uncertain] = first
    answer["molecular_variability"][uncertain] = increment(additive, first)
    answer["molecular_dispersion"][uncertain] = increment(quadratic, first)
    if depth > 2:
        answer["molecular_marginal_shape"][uncertain] = increment(additive, quadratic)
    if outcomes.shape[1] > 2:
        answer["molecular_dependence"][uncertain] = increment(full_range, additive)
    return answer
