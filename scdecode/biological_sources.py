"""Mean, marginal variability and joint expression in a finite-depth Hellinger contrast."""

import numpy as np
from scipy.linalg import qr


BIOLOGICAL_SOURCES = ("molecular_location", "molecular_variability", "molecular_dependence")
_TERMS = (*BIOLOGICAL_SOURCES, "molecular_dispersion", "molecular_marginal_shape")


def _projection_block(features, root_weight, basis):
    """Orthonormalize a feature block against the previously fitted effects."""
    if not features.size or basis.shape[1] == len(root_weight):
        return basis[:, :0]
    weighted = root_weight[:, None] * features
    norms = np.linalg.norm(weighted, axis=0)
    weighted = weighted[:, norms > 0] / norms[norms > 0]
    # A second pass removes rounding left by nearly collinear lower-order effects.
    for _ in range(2):
        weighted -= basis @ (basis.T @ weighted)
    vectors, triangular, _ = qr(weighted, mode="economic", pivoting=True, check_finite=False)
    tolerance = max(weighted.shape) * np.finfo(float).eps
    rank = min(len(root_weight) - basis.shape[1], np.count_nonzero(np.abs(triangular.diagonal()) > tolerance))
    return vectors[:, :rank]


def _single_pair(left, right, outcomes, depth):
    support = (left > 0) | (right > 0)
    a, b = np.sqrt(left[support]), np.sqrt(right[support])
    contrast = a - b
    total = float(contrast @ contrast) / 2
    if total == 0 or depth == 1:
        return total, 0.0, 0.0, 0.0, 0.0

    counts = outcomes[support, :-1]
    counts = counts[:, np.ptp(counts, axis=0) > 0]
    # With only one or two distinct outcomes, a linear function of the counts
    # spans every centered score on the supported points.
    if len(contrast) <= 2:
        return total, 0.0, 0.0, 0.0, 0.0
    root_weight = a + b
    weight = root_weight**2
    weight /= weight.sum()
    basis = (root_weight / np.linalg.norm(root_weight))[:, None]
    residual = contrast.copy()

    def fit_block(features):
        nonlocal residual, basis
        added = _projection_block(features, root_weight, basis)
        coefficients = added.T @ residual
        residual -= added @ coefficients
        basis = np.column_stack((basis, added))
        return float(coefficients @ coefficients) / 2

    # Center and scale for conditioning. With the intercept, these span the
    # same spaces as raw transcript counts and within-gene factorial squares.
    x = (counts - weight @ counts) / np.ptp(counts, axis=0)
    location = fit_block(x)
    levels = [np.unique(col, return_inverse=True) for col in counts.T]
    quadratic = x[:, [len(values) >= 3 for values, _ in levels]] ** 2
    dispersion = fit_block(quadratic)

    # Each gene already has a constant, linear and quadratic contrast up to
    # its number of levels. Indicators supply its remaining marginal contrasts.
    saturated = any(len(values) == len(contrast) for values, _ in levels)
    if saturated:
        shape = float(residual @ residual) / 2 if any(len(v) > 3 for v, _ in levels) else 0.0
        dependence = 0.0
    else:
        indicators = []
        for values, codes in levels:
            if len(values) > 3:
                # Leave three distinct levels for the degree-two polynomial.
                # Spread these levels across the range for numerical stability.
                keep = np.ones(len(values), dtype=bool)
                keep[[0, len(values) // 2, -1]] = False
                indicators.append(codes[:, None] == np.flatnonzero(keep))
        shape = fit_block(np.column_stack(indicators)) if indicators else 0.0
        dependence = float(residual @ residual) / 2 if basis.shape[1] < len(contrast) else 0.0

    # Preserve even very small resolved energies; charge roundoff in the sum
    # to the largest component on the same squared Hellinger scale.
    energies = np.array([location, dispersion, shape, dependence])
    energies[energies.argmax()] += total - energies.sum()
    location, dispersion, shape, dependence = energies
    return location, dispersion + shape, dependence, dispersion, shape


def biological_molecular_sources(left, right, outcomes):
    """Split H² between complete within-state endpoint laws on count histograms.

    Over their pooled support, put w=(√p+√q)² and h=(√p−√q)/(√p+√q).
    Half the squared w-norm of h is H². Successive orthogonal projections onto
    the scored genes' linear counts, their additive marginal functions, and the
    full joint outcome give three nonnegative contributions. The pooled last
    category defines the reference and does not enter as a scored gene. The
    intercept has zero projection for probability laws.

    Variability includes marginal shape beyond second moments. Its quadratic
    (dispersion) and remaining marginal-shape contributions are returned as
    diagnostics that add up to variability. Dependence is the remaining joint
    score requiring nonadditive gene functions, including higher-order ones.
    This hierarchy attributes statistical contrasts on the measured readout.

    Leading batch axes are preserved. Input rows must be normalized. Missing
    conditionals require separate completion bounds at the population level.
    """
    left, right, outcomes = np.asarray(left, float), np.asarray(right, float), np.asarray(outcomes)
    if (outcomes.ndim != 2 or not outcomes.size or outcomes.dtype.kind not in "iu"
            or (outcomes < 0).any() or outcomes[0].sum() < 1
            or (outcomes.sum(axis=1) != outcomes[0].sum()).any()):
        raise ValueError("Supply integer count histograms sharing one positive depth.")
    depth = int(outcomes[0].sum())
    unique = (len(np.unique(outcomes.argmax(axis=1))) if depth == 1 else len(np.unique(outcomes, axis=0)))
    if unique != len(outcomes):
        raise ValueError("Expression outcomes must be unique count histograms.")
    if left.shape != right.shape or left.ndim < 1 or left.shape[-1] != len(outcomes):
        raise ValueError("Both laws must share the supplied expression outcome axis.")
    for law in (left, right):
        if (not np.isfinite(law).all() or (law < 0).any()
                or not np.allclose(law.sum(axis=-1), 1.0, atol=1e-10, rtol=0)):
            raise ValueError("Biological expression sources require normalized, finite, nonnegative laws.")

    rows = np.empty((left.reshape(-1, len(outcomes)).shape[0], len(_TERMS)))
    for i, (p, q) in enumerate(zip(left.reshape(-1, len(outcomes)), right.reshape(-1, len(outcomes)), strict=True)):
        rows[i] = _single_pair(p, q, outcomes, depth)
    return {key: rows[:, j].reshape(left.shape[:-1]) for j, key in enumerate(_TERMS)}
