"""State correspondence sensitivity for labelled joint population laws.

A fixed map is a pair of Markov kernels. They re-label states without looking
at disease status or molecular outcome. Unassigned mass receives a separate
label for each side and native state. Apply the same map to both arms before
estimating a transported response.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist


def _kernel(values):
    result = np.array(values, dtype=float, copy=True)
    if result.ndim != 2 or not np.isfinite(result).all() or (result < 0).any():
        raise ValueError("State kernels must be finite, nonnegative matrices")
    sums = result.sum(axis=1)
    if (sums > 1 + 1e-12).any():
        raise ValueError("State kernel rows must sum to at most one")
    # Remove roundoff in unit-sum rows so that it cannot create a private label.
    complete = np.abs(sums - 1) <= 1e-14
    over = sums > 1
    result[complete | over] /= sums[complete | over, None]
    result.setflags(write=False)
    return result


def _types(values, length):
    if len(values) != length or any(not isinstance(x, str) or not x.strip() for x in values):
        raise ValueError("Provide one nonempty parent type name per state")
    return tuple(values)


def _deficits(kernel):
    missing = 1 - kernel.sum(axis=1)
    return np.where(missing > 1e-14, missing, 0.0)


@dataclass(frozen=True, eq=False)
class StateMapping:
    """A prespecified partial, many-to-many state correspondence.

    Rows of `left` and `right` are native states, columns are shared labels.
    A positive entry is the probability of assigning a cell in that native
    state to that label. A row sum below one leaves mass without a counterpart.
    Columns can pool several states or divide one state among several labels.
    Conditional on the native state, random re-labelling is independent of
    expression, covariates, and arm. Supply another candidate if that
    assumption should be tested at a different resolution.
    """

    name: str
    left: np.ndarray
    right: np.ndarray
    shared_types: Sequence[str]

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Give each state mapping a nonempty name")
        left = _kernel(self.left)
        right = _kernel(self.right)
        if left.shape[1] != right.shape[1]:
            raise ValueError("Both state kernels must have the same shared labels")
        if (left.sum(axis=0) == 0).any() or (right.sum(axis=0) == 0).any():
            raise ValueError("Each shared label needs a counterpart on both sides")
        object.__setattr__(self, "left", left)
        object.__setattr__(self, "right", right)
        object.__setattr__(self, "shared_types", _types(self.shared_types, left.shape[1]))

    @property
    def column_sides(self) -> tuple[str, ...]:
        """Aligned labels in order. Left and right labels contain unmatched mass."""
        return (("shared",) * len(self.shared_types)
                + ("left",) * np.count_nonzero(_deficits(self.left))
                + ("right",) * np.count_nonzero(_deficits(self.right)))

    def expanded_kernels(self, *, left_types, right_types):
        """Complete the kernels to row-stochastic maps and return aligned types."""
        native_types = (_types(left_types, len(self.left)), _types(right_types, len(self.right)))
        deficits = (_deficits(self.left), _deficits(self.right))
        size = len(self.column_sides)
        offset = len(self.shared_types)
        aligned_types = list(self.shared_types)
        completed = []
        for kernel, names, missing in zip((self.left, self.right), native_types, deficits):
            rows, cols = np.nonzero(kernel)
            if any(names[r] != self.shared_types[c] for r, c in zip(rows, cols)):
                raise ValueError("Correspondence cannot move cells between parent types")
            full = np.zeros((len(names), size))
            full[:, :len(self.shared_types)] = kernel
            rows = np.flatnonzero(missing)
            full[rows, offset + np.arange(len(rows))] = missing[rows]
            offset += len(rows)
            aligned_types.extend(names[i] for i in rows)
            completed.append(full)
        return *completed, tuple(aligned_types)

    def align(self, left_joint, right_joint, *, left_types, right_types):
        """Push forward [..., native state, molecular atom] donor masses.

        Species may have different numbers of native states and donors. Each
        retains its own leading axes. The atom alphabet must be shared.
        """
        left, right, aligned_types = self.expanded_kernels(
            left_types=left_types, right_types=right_types
        )
        output = []
        for joint, kernel in ((left_joint, left), (right_joint, right)):
            joint = np.asarray(joint, dtype=float)
            if joint.ndim < 2 or joint.shape[-2] != len(kernel):
                raise ValueError("Expected a native state axis before the final molecular axis")
            if not np.isfinite(joint).all() or (joint < 0).any():
                raise ValueError("Joint masses must be nonnegative and finite")
            output.append(kernel.T @ joint)
        if output[0].shape[-1] != output[1].shape[-1]:
            raise ValueError("The two joint laws require the same molecular atom alphabet")
        return *output, aligned_types


def _state_keys(values):
    keys = []
    for value in values:
        if isinstance(value, str) or len(value) != 2:
            raise ValueError("Native states require (parent type, state label) pairs")
        keys.append(_types(value, 2))
    if len(set(keys)) != len(keys):
        raise ValueError("Native (parent type, state label) pairs must be unique")
    return tuple(keys)


def identity_state_mapping(left_states, right_states, *, unmatched_states=()) -> StateMapping:
    """Match equal annotated (type, state) keys, retaining unmatched mass.

    scDECODE's unresolved and discovery-unmatched labels stay private.
    Additional annotation categories can be excluded via `unmatched_states`.
    """
    left_states, right_states = _state_keys(left_states), _state_keys(right_states)
    excluded = set(_state_keys(unmatched_states))
    shared = []
    common = set(left_states).intersection(right_states) - excluded
    reserved = {"unresolved", "__unresolved__", "unmatched", "healthy_unmatched", "novel_unmatched"}
    for key in left_states:
        fields = key[1].split("::")
        kind = fields[1] if len(fields) > 1 else fields[0]
        if key in common and key[0] != "__unresolved_type__" and kind not in reserved:
            shared.append(key)
    columns = {s: i for i, s in enumerate(shared)}
    kernels = []
    for keys in (left_states, right_states):
        kernel = np.zeros((len(keys), len(shared)))
        for row, key in enumerate(keys):
            if key in columns:
                kernel[row, columns[key]] = 1
        kernels.append(kernel)
    return StateMapping("annotated", *kernels, tuple(s[0] for s in shared))


@dataclass(frozen=True, eq=False)
class AnchorGrouping(StateMapping):
    """The finest common deterministic grouping compatible with every discovery edge."""

    edges: tuple[tuple[int, int], ...]
    allow_unmatched: bool
    max_distance: float
    tie_tolerance: float | None


def anchor_state_mappings(
    left_anchors,
    right_anchors,
    *,
    left_types,
    right_types,
    max_distance: float,
    tie_tolerance: float | None = None,
    allow_unmatched: bool = False,
    max_maps: int = 256,
    left_eligible=None,
    right_eligible=None,
) -> tuple[AnchorGrouping, ...]:
    """Fit the finest common partition supported by a frozen bipartite anchor graph.

    All same-type pairs within the absolute distance cutoff are admissible on
    the shared, externally scaled feature axes. An explicitly supplied numeric
    tie_tolerance additionally requires both distances from the endpoint
    minima to fall within that tolerance. Every retained edge requires its
    endpoints to share the common label.
    Transitivity then forces precisely its connected component to be pooled.
    Isolated or ineligible native states keep distinct species-private labels.

    Pass the returned grouping to compare_donor_populations to fit this
    resolution and bound finer attributions. Refinements may distribute each
    native state across incident edges differently in each arm and expression
    atom. allow_unmatched also permits a private fine label for every state.
    max_maps is retained for configuration compatibility. The connected
    component construction always returns one grouping without enumerating
    edge covers.
    """
    left, right = np.asarray(left_anchors, dtype=float), np.asarray(right_anchors, dtype=float)
    if (left.ndim != 2 or right.ndim != 2 or left.shape[1] == 0
            or left.shape[1] != right.shape[1] or not np.isfinite(left).all()
            or not np.isfinite(right).all()):
        raise ValueError("Use finite native state by conserved feature matrices of equal width")
    left_types = _types(left_types, len(left))
    right_types = _types(right_types, len(right))
    if (not np.isfinite(max_distance) or max_distance < 0
            or (tie_tolerance is not None and (not np.isfinite(tie_tolerance) or tie_tolerance < 0))):
        raise ValueError("Anchor distance cutoff and tie tolerance must be finite and nonnegative")
    if isinstance(max_maps, bool) or not isinstance(max_maps, (int, np.integer)) or max_maps < 1:
        raise ValueError("max_maps must be a positive integer")
    if not isinstance(allow_unmatched, (bool, np.bool_)):
        raise ValueError("allow_unmatched must be boolean")
    dist = cdist(left, right)
    dist[np.not_equal.outer(np.asarray(left_types, dtype=str),
                            np.asarray(right_types, dtype=str))] = np.inf
    for axis, mask in enumerate((left_eligible, right_eligible)):
        if mask is not None:
            mask = np.asarray(mask)
            if mask.dtype != bool or mask.shape != (dist.shape[axis],):
                raise ValueError("Anchor eligibility must be a Boolean vector on each native state axis")
            if axis == 0:
                dist[~mask, :] = np.inf
            else:
                dist[:, ~mask] = np.inf
    eligible = dist <= max_distance
    if tie_tolerance is not None:
        eligible &= ((dist <= dist.min(axis=0, initial=np.inf) + tie_tolerance)
                     & (dist <= dist.min(axis=1, initial=np.inf)[:, None] + tie_tolerance))
    rows, cols = np.nonzero(eligible)
    n = len(left) + len(right)
    graph = csr_matrix((np.ones(len(rows), dtype=bool), (rows, len(left) + cols)), shape=(n, n))
    _, groups = connected_components(graph, directed=False)
    shared = np.unique(groups[rows])
    left_kernel = np.zeros((len(left), len(shared)))
    right_kernel = np.zeros((len(right), len(shared)))
    columns = np.searchsorted(shared, groups[rows])
    left_kernel[rows, columns] = 1
    right_kernel[cols, columns] = 1
    kinds = tuple(left_types[i] for i in np.argmax(left_kernel, axis=0)) if len(shared) else ()
    edges = tuple(zip(rows.tolist(), cols.tolist(), strict=True))
    return (AnchorGrouping("anchor_common", left_kernel, right_kernel, kinds, edges, bool(allow_unmatched),
                           float(max_distance), None if tie_tolerance is None else float(tie_tolerance)),)


def summarize_mapping_bounds(mapping_values: Mapping[str, Mapping[str, float | Sequence[float] | np.ndarray]]) -> dict:
    """Componentwise extrema with witnesses over *all* supplied finite candidates.

    Supply point estimates or ordered (lower, upper) endpoint pairs per
    component. Evaluate all sources within a map first. Different components
    can reach their extrema at different maps. These sensitivity ranges do
    not include donor sampling uncertainty.
    """
    if not mapping_values:
        raise ValueError("Provide at least one candidate mapping")
    sources = tuple(next(iter(mapping_values.values())))
    if not sources or any(set(row) != set(sources) for row in mapping_values.values()):
        raise ValueError("Each mapping must report the same nonempty set of sources")
    output = {}
    for source in sources:
        intervals = []
        for row in mapping_values.values():
            value = np.asarray(row[source], dtype=float)
            if value.ndim == 0:
                value = np.repeat(value, 2)
            if value.shape != (2,) or not np.isfinite(value).all() or value[0] > value[1]:
                raise ValueError("Finite point estimates or ordered endpoint pairs are required for every mapping")
            intervals.append(value)
        lower = float(min(v[0] for v in intervals))
        upper = float(max(v[1] for v in intervals))
        output[source] = {
            "lower": lower, "upper": upper,
            "lower_mappings": [m for m, v in zip(mapping_values, intervals) if v[0] == lower],
            "upper_mappings": [m for m, v in zip(mapping_values, intervals) if v[1] == upper],
            "resolved": bool(np.isclose(lower, upper, rtol=1e-12, atol=1e-14)),
        }
    return output
