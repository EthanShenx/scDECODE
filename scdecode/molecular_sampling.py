"""Sampling-aware finite-depth expression laws for raw UMI libraries.

A cell is sampled uniformly and contributes its exact conditional distribution of
a fixed-size draw of transcripts without replacement. One row of a law is thus
a probability vector even when cell library sizes differ. Given multinomial UMI
sampling at a cell-specific relative expression vector, the marginal law of the
draw is multinomial at the common depth. Low-depth cells retain their known
labels. Their available singleton and pair observations constrain the
common-depth law within native state and library-depth groups.
"""
from dataclasses import dataclass, fields
from itertools import combinations, combinations_with_replacement
from math import comb
from numbers import Integral

import numpy as np
from scipy import sparse
from scipy.special import betaln


def _outcomes(categories, depth, max_outcomes):
    count = comb(depth + categories - 1, depth)
    if count > max_outcomes:
        raise ValueError(
            f"The molecular panel at depth {depth} requires {count} outcomes "
            f"(limit {max_outcomes}). Use a smaller declared panel or depth."
        )
    outcomes = np.zeros((count, categories), dtype=np.int64)
    if depth < categories:
        for row, indices in enumerate(combinations_with_replacement(range(categories), depth)):
            np.add.at(outcomes[row], list(indices), 1)
    else:
        for row, cuts in enumerate(combinations(range(depth + categories - 1), categories - 1)):
            outcomes[row] = np.diff((-1, *cuts, depth + categories - 1)) - 1
    return outcomes


def _columns(columns, width):
    columns = np.asarray(columns)
    if (columns.ndim != 1 or columns.size == 0 or columns.dtype.kind not in "iu"
            or len(np.unique(columns)) != len(columns)
            or columns.min() < 0 or columns.max() >= width):
        raise ValueError("Feature columns must be distinct in-range integer indices.")
    return columns


def _checked_counts(matrix):
    values = matrix.data if sparse.issparse(matrix) else np.asarray(matrix)
    if (values.dtype.kind not in "fiu" or not np.isfinite(values).all()
            or (values < 0).any() or (values > 2**53 - 1).any()
            or (values.dtype.kind == "f" and (values != np.floor(values)).any())):
        raise ValueError("Transcript sampling requires nonnegative, finite integer UMI counts.")
    return matrix.astype(np.float64, copy=False)


def _log_choose(n, k):
    # beta(n-k+1, k+1) = 1/[(n+1) * binom(n,k)]. Impossible draws have log mass -inf.
    out = np.full(n.shape, -np.inf)
    possible = n >= k
    valid = n[possible]
    out[possible] = -np.log1p(valid) - betaln(valid - k + 1, k + 1)
    return out


@dataclass(frozen=True)
class TranscriptLaw:
    """The last outcome column pools the normalization features.

    Ineligible rows have all-zero probability and must be accounted for when
    defining the population. They are retained here so callers can report them.
    """
    outcomes: np.ndarray
    probabilities: np.ndarray
    eligible: np.ndarray
    library_sizes: np.ndarray
    category_counts: np.ndarray

    def subset(self, indices):
        return TranscriptLaw(self.outcomes, self.probabilities[indices], self.eligible[indices],
                             self.library_sizes[indices], self.category_counts[indices])


def transcript_law(counts, gene_columns, *, depth=3, normalization_columns=None, max_outcomes=4096):
    """Compute exact multivariate hypergeometric probabilities per cell.

    If normalization_columns is supplied, the denominator includes only the
    selected molecular genes and those reserved features. Otherwise it includes
    the entire library. With either choice the pooled remainder is a category.
    Input may be a dense or sparse block of cells. Callers with backed matrices
    can read blocks and accumulate the probabilities without storing all cells.
    """
    if (not isinstance(depth, Integral) or isinstance(depth, bool) or depth < 1
            or not isinstance(max_outcomes, Integral) or isinstance(max_outcomes, bool) or max_outcomes < 1):
        raise ValueError("depth and max_outcomes must be positive integers.")
    if sparse.issparse(counts):
        counts = counts.tocsr()
    else:
        counts = np.asarray(counts)
    if counts.ndim != 2:
        raise ValueError("A cell-by-feature count matrix is required.")
    genes = _columns(gene_columns, counts.shape[1])
    outcomes = _outcomes(len(genes) + 1, int(depth), int(max_outcomes))
    measured = _checked_counts(counts[:, genes])
    measured = measured.toarray() if sparse.issparse(measured) else measured
    if normalization_columns is None:
        library_sizes = np.asarray(_checked_counts(counts).sum(axis=1)).reshape(-1)
        other = library_sizes - measured.sum(axis=1)
    else:
        reserved = _columns(normalization_columns, counts.shape[1])
        if np.intersect1d(genes, reserved).size:
            raise ValueError("Molecular and reserved normalization columns must be disjoint.")
        other = np.asarray(_checked_counts(counts[:, reserved]).sum(axis=1)).reshape(-1)
        library_sizes = measured.sum(axis=1) + other
    if (library_sizes > 2**53 - 1).any():
        raise ValueError("Library sizes exceed the exact integer range.")
    category_counts = np.column_stack((measured, other)).astype(np.int64)
    library_sizes = library_sizes.astype(np.int64)
    eligible = library_sizes >= depth
    probabilities = np.zeros((len(library_sizes), len(outcomes)))
    levels = np.flatnonzero(eligible)
    totals = library_sizes[levels]
    if levels.size:
        denominator = _log_choose(totals, depth)
        cell_counts = category_counts[levels]
        choices = {}
        for index, outcome in enumerate(outcomes):
            log_probability = -denominator
            for category in np.flatnonzero(outcome):
                key = (category, outcome[category])
                if key not in choices:
                    choices[key] = _log_choose(cell_counts[:, category], outcome[category])
                log_probability = log_probability + choices[key]
            probabilities[levels, index] = np.exp(log_probability)
        # Normalize roundoff in binomial coefficients without giving mass to impossible draws.
        probabilities[levels] /= probabilities[levels].sum(axis=1, keepdims=True)
    return TranscriptLaw(outcomes, probabilities, eligible, library_sizes, category_counts)


@dataclass(frozen=True)
class DonorMolecularSummary:
    """Gene coordinates exclude the pooled remainder. Unestimated coordinates are NaN.

    Cell-based standard errors describe sampling within this donor and state.
    Donors remain the independent units for group comparisons.
    """
    n_cells: int
    n_eligible: int
    probabilities: np.ndarray
    probability_se: np.ndarray
    mean: np.ndarray
    mean_se: np.ndarray
    sampling_covariance: np.ndarray
    residual_covariance: np.ndarray
    residual_covariance_se: np.ndarray
    residual_dispersion: np.ndarray
    residual_dispersion_se: np.ndarray
    correlation: np.ndarray
    correlation_se: np.ndarray

    def to_dict(self):
        """Represent nonestimable values as null in JSON."""
        result = {}
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, np.ndarray):
                value = np.where(np.isfinite(value), value, None).tolist()
            result[item.name] = value
        return result


def _residual_moments(sum_mean, sum_factorial, sum_outer, n):
    mean = sum_mean / n
    residual = sum_factorial / n - (
        sum_mean[..., :, None] * sum_mean[..., None, :] - sum_outer
    ) / (n * (n - 1))
    dispersion, correlation = _dispersion_correlation(mean, residual)
    return residual, dispersion, correlation


def _dispersion_correlation(mean, residual):
    variance = np.diagonal(residual, axis1=-2, axis2=-1)
    denominator = mean * (1 - mean)
    dispersion = np.divide(variance, denominator, where=denominator > 0,
                           out=np.full_like(variance, np.nan))
    # Subtracting the square of the mean can lose precision at zero variance.
    # Preserve the estimated covariance; abstain from ratios on this boundary.
    positive = variance > 64 * np.finfo(float).eps * np.square(mean)
    sd = np.sqrt(np.where(positive, variance, 0))
    scale = sd[..., :, None] * sd[..., None, :]
    correlation = np.divide(residual, scale, where=scale > 0, out=np.full_like(residual, np.nan))
    correlation[np.abs(correlation) > 1 + 1e-10] = np.nan
    return dispersion, np.clip(correlation, -1, 1)


def donor_molecular_summary(law):
    """Estimate latent relative-expression moments under conditional multinomial sampling.

    Factorial pair frequencies estimate E[p_j p_k] without the within-cell
    sampling covariance. Cross-cell pairs estimate E[p_j] E[p_k] without the
    finite-cell bias of squaring an estimated mean. Sampling covariance refers
    to a normalized draw at the target depth. Residual dispersion divides the
    corrected latent variance by its Bernoulli mean-dependent ceiling, mu(1-mu).
    Uncertainty uses independent cells and delete-one-cell jackknives for the
    nonlinear moments. At a boundary, consult uncertainty on the full law.
    """
    probabilities = law.probabilities[law.eligible]
    size = law.library_sizes[law.eligible].astype(float)
    counts = law.category_counts[law.eligible, :-1].astype(float)
    depth = int(law.outcomes[0].sum())
    n, g = counts.shape
    law_mean = probabilities.mean(axis=0) if n else np.full(len(law.outcomes), np.nan)
    law_se = probabilities.std(axis=0, ddof=1) / np.sqrt(n) if n >= 2 else np.full_like(law_mean, np.nan)
    cell_mean = counts / size[:, None]
    mean = cell_mean.mean(axis=0) if n else np.full(g, np.nan)
    mean_se = cell_mean.std(axis=0, ddof=1) / np.sqrt(n) if n >= 2 else np.full(g, np.nan)
    missing = np.full((g, g), np.nan)
    technical, residual, residual_se, correlation, correlation_se = (missing.copy() for _ in range(5))
    dispersion, dispersion_se = np.full(g, np.nan), np.full(g, np.nan)
    if n and np.all(size >= 2):
        # Weighted cross-products avoid a cells-by-genes-by-genes allocation.
        weight = 1 / (size * (size - 1))
        sum_factorial = (counts * weight[:, None]).T @ counts - np.diag(weight @ counts)
        sum_outer = cell_mean.T @ cell_mean
        sum_mean = cell_mean.sum(axis=0)
        technical = (np.diag(mean) - sum_factorial / n) / depth
        if n >= 2:
            residual, dispersion, correlation = _residual_moments(sum_mean, sum_factorial, sum_outer, n)
        if n >= 3:
            # Accumulate centered jackknife moments in bounded blocks.
            estimates = (residual, dispersion, correlation)
            sums = [np.zeros_like(value) for value in estimates]
            squares = [np.zeros_like(value) for value in estimates]
            block_size = max(1, min(n, 250000 // (g * g)))
            gene_index = np.arange(g)
            for start in range(0, n, block_size):
                rows = slice(start, start + block_size)
                x, p = counts[rows], cell_mean[rows]
                factorial = x[:, :, None] * x[:, None, :]
                factorial[:, gene_index, gene_index] -= x
                factorial *= weight[rows, None, None]
                leave_one = _residual_moments(
                    sum_mean - p, sum_factorial - factorial, sum_outer - p[:, :, None] * p[:, None, :], n - 1,
                )
                for j, (loo, estimate) in enumerate(zip(leave_one, estimates, strict=True)):
                    displacement = loo - estimate
                    sums[j] += displacement.sum(axis=0)
                    squares[j] += np.square(displacement).sum(axis=0)
            residual_se, dispersion_se, correlation_se = (
                np.sqrt((n - 1) / n * np.maximum(square - total**2 / n, 0))
                for total, square in zip(sums, squares, strict=True)
            )
    return DonorMolecularSummary(len(law.eligible), n, law_mean, law_se, mean, mean_se, technical,
                                 residual, residual_se, dispersion, dispersion_se, correlation, correlation_se)


def thinning_kernel(outcomes, depth):
    """Return a sparse kernel from full histograms to one gene label or an unordered pair.

    Pair columns follow combinations_with_replacement(range(categories), 2).
    """
    outcomes = np.asarray(outcomes)
    if (outcomes.ndim != 2 or not outcomes.size or outcomes.dtype.kind not in "iu"
            or outcomes.min() < 0 or np.any(outcomes.sum(axis=1) != outcomes[0].sum())):
        raise ValueError("outcomes must be integer histograms sharing one depth.")
    full_depth = int(outcomes[0].sum())
    if depth not in (1, 2) or depth > full_depth:
        raise ValueError("Thinning depth must be 1 or 2 and at most the full depth.")
    if depth == 1:
        return sparse.csr_matrix(outcomes / full_depth)
    rows, cols, weights = [], [], []
    categories = outcomes.shape[1]
    for index, histogram in enumerate(outcomes):
        occupied = np.flatnonzero(histogram)
        for a, b in combinations_with_replacement(occupied, 2):
            ordered = int(histogram[a]) * (int(histogram[b]) - int(a == b))
            if ordered:
                rows.append(index)
                cols.append(a * categories - a * (a + 1) // 2 + b)
                weights.append(ordered * (1 if a == b else 2) / (full_depth * (full_depth - 1)))
    return sparse.csr_matrix((weights, (rows, cols)), shape=(len(outcomes), comb(categories + 1, 2)))


def molecular_resolution(left, right, outcomes):
    """Resolve squared Hellinger distinguishability by transcript depth.

    Uniformly subsampling a histogram is a common Markov kernel. Squared
    Hellinger distance therefore increases from one to two to all transcripts.
    The three increments sum to the full distance. For equal means and pair
    moments, any remaining distinguishability enters the higher-order term.
    Arrays may contain multiple PMFs or subprobability rows on their final axis.
    For subprobabilities the one-transcript term includes the mass discrepancy.
    """
    left, right, outcomes = np.asarray(left, float), np.asarray(right, float), np.asarray(outcomes)
    if (outcomes.ndim != 2 or not outcomes.size or outcomes.dtype.kind not in "iu"
            or outcomes.min() < 0 or np.any(outcomes.sum(axis=1) != outcomes[0].sum()) or outcomes[0].sum() < 1):
        raise ValueError("outcomes must be integer histograms sharing one positive depth.")
    if (left.shape != right.shape or left.ndim < 1 or left.shape[-1] != len(outcomes)
            or not np.isfinite(left).all() or not np.isfinite(right).all() or left.min() < 0 or right.min() < 0):
        raise ValueError("Both laws must have the same finite nonnegative coordinates for the supplied outcomes.")
    if np.unique(outcomes, axis=0).shape[0] != outcomes.shape[0]:
        raise ValueError("outcomes must be unique count histograms.")
    depth = int(outcomes[0].sum())
    def distance(p, q):
        return 0.5 * np.square(np.sqrt(p) - np.sqrt(q)).sum(axis=-1)
    full = distance(left, right)
    first = distance(left @ (outcomes / depth), right @ (outcomes / depth)) if depth > 1 else full
    if depth > 2:
        kernel = thinning_kernel(outcomes, 2)
        second = distance((left.reshape(-1, len(outcomes)) @ kernel).reshape(*left.shape[:-1], -1),
                          (right.reshape(-1, len(outcomes)) @ kernel).reshape(*right.shape[:-1], -1))
    else:
        second = full
    # Monotonicity can fail by machine roundoff near exact equality.
    second = np.minimum(second, full)
    first = np.minimum(first, second)
    return {"one_transcript": first, "second_transcript": second - first,
            "higher_order": full - second, "total": full}


def transported_moment_contrast(fa, fb, outcomes):
    """Moments of transported finite-depth laws and their signed left-minus-right contrasts.

    The last outcome column is the pooled remainder. Leading axes (e.g. states)
    are retained. A fully missing row represents an unsupported conditional law.
    At depth >=2, normalized ordered distinct-transcript counts give the
    factorial second moment F. Under conditional multinomial sampling F
    estimates E[p p']. Technical variance is (mu - diag(F))/depth. The
    residual covariance F - mu mu' need not be positive semidefinite for an
    estimated histogram. Keep its signed entries and return NaN for undefined
    correlations. Depth one identifies only the mean.
    """
    hist = np.asarray(outcomes)
    if (hist.ndim != 2 or not hist.size or hist.shape[1] < 1 or hist.dtype.kind not in "iu"
            or (hist < 0).any() or hist[0].sum() < 1 or (hist.sum(axis=1) != hist[0].sum()).any()):
        raise ValueError("Supply count histograms on a common positive depth.")
    left, right = np.asarray(fa, dtype=float), np.asarray(fb, dtype=float)
    if left.shape != right.shape or not left.ndim or left.shape[-1] != len(hist):
        raise ValueError("Both endpoint laws must use the same supplied outcome axis.")
    laws = np.stack((left, right))
    missing = np.isnan(laws).all(axis=-1)
    valid = laws[~missing]
    if not np.isfinite(valid).all() or (valid < 0).any() or not np.allclose(valid.sum(axis=-1), 1., rtol=0, atol=1e-10):
        raise ValueError("Each conditional law must be normalized or completely missing.")
    depth = int(hist[0].sum())
    genes = hist[:, :-1].astype(float)
    mean = laws @ (genes / depth)
    g = genes.shape[1]
    shape = (*laws.shape[:-1], g, g)
    if depth >= 2:
        # Remove same-transcript products on the diagonal before normalizing.
        second = np.einsum("...k,ki,kj->...ij", laws, genes, genes, optimize=True)
        diagonal = np.arange(g)
        second[..., diagonal, diagonal] -= mean * depth
        second /= depth * (depth - 1)
        residual = second - mean[..., :, None] * mean[..., None, :]
        technical = (mean - np.diagonal(second, axis1=-2, axis2=-1)) / depth
        dispersion, correlation = _dispersion_correlation(mean, residual)
    else:
        second, residual, correlation = (np.full(shape, np.nan) for _ in range(3))
        technical, dispersion = np.full_like(mean, np.nan), np.full_like(mean, np.nan)
    values = {"mean": mean, "factorial_second": second, "sampling_variance": technical,
              "residual_covariance": residual, "residual_dispersion": dispersion, "correlation": correlation}
    return {"left": {k: v[0] for k, v in values.items()}, "right": {k: v[1] for k, v in values.items()},
            "left_minus_right": {k: v[0] - v[1] for k, v in values.items()}}


def resampled_moment_contrast_se(contrasts, point):
    """Coordinatewise within-donor resampling SE of signed moment contrasts.

    Supply one left-minus-right dictionary per complete cell resample and
    the point-estimate dictionary. A nonestimable point or any missing draw
    makes that coordinate's SE unavailable; valid_draws counts finite values.
    """
    if len(contrasts) < 2:
        raise ValueError("At least two cell resamples are required for contrast SEs.")
    se, valid = {}, {}
    for name, estimate in point.items():
        values = np.asarray([draw[name] for draw in contrasts], dtype=float)
        valid[name] = np.isfinite(values).sum(axis=0)
        complete = (valid[name] == len(contrasts)) & np.isfinite(np.asarray(estimate, dtype=float))
        se[name] = np.where(complete, np.std(values, axis=0, ddof=1), np.nan)
    return {"contrast_se": se, "valid_draws": valid}
