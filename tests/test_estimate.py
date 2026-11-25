from dataclasses import replace

import numpy as np
import pandas as pd
from scipy import sparse
import pytest

from scdecode.core import Schema
from scdecode.estimate import adjusted_design, bootstrap, fit, resample_donors, UnsupportedDesign, zero_detection_upper
from scdecode.simulate import simulate_cells
from scdecode.summaries import DonorSummaries, summarize


def test_adjustment_removes_shared_sex_effect_and_study_confounding_refuses():
    obs = pd.DataFrame({
        "condition": [0] * 6 + [1] * 6,
        "donor_id": list(range(12)),
        "study": ["a"] * 12,
        "sex": ["F", "F", "F", "F", "M", "M", "F", "F", "M", "M", "M", "M"],
    })
    values = 2.5 * obs.condition + 8 * obs.sex.eq("M")
    result = adjusted_design(obs, covariates=("sex",))
    estimates = result.weights @ values[result.rows]
    assert estimates[1] - estimates[0] == pytest.approx(2.5)
    with pytest.raises(UnsupportedDesign):
        adjusted_design(obs.assign(study=obs.condition), covariates=("sex",))


def test_paired_units_remain_together_under_cluster_resampling():
    data = simulate_cells("mixed", donors=5, cells=120)
    obs = data.obs.assign(donor_id=data.obs.donor_id.str.replace(r"-[01]-", "-", regex=True))
    summary = summarize(data.matrix, obs, data.schema)
    sample = resample_donors(summary, np.random.default_rng(147))
    assert len(sample.obs) == len(summary.obs)
    assert sample.obs.groupby(["species", "donor_id"]).condition.nunique().eq(2).all()
    fitted = fit(summary, data.schema, references=(.5,))
    assert fitted.support["A"]["paired"] == 5


def test_dense_sparse_and_nonmonotonic_ortholog_column_parity():
    s = simulate_cells("mixed", donors=4, cells=120)
    order = [2, 0, 5, 3, 4, 1]
    matrix = s.matrix[:, order]
    options = {"gene_columns": np.argsort(order), "chunk_size": 97, "min_cells": 5}
    dense = summarize(matrix, s.obs, s.schema, **options)
    csr = summarize(sparse.csr_matrix(matrix), s.obs, s.schema, **options)
    for array in ("counts", "mean", "log_sd", "dependence"):
        np.testing.assert_allclose(getattr(dense, array), getattr(csr, array), equal_nan=True, atol=2e-12)
    np.testing.assert_allclose(fit(dense, s.schema).primary.delta, fit(csr, s.schema).primary.delta, atol=1e-11)
    shifted = summarize(sparse.csr_matrix(matrix + 1e8), s.obs, s.schema, **options)
    np.testing.assert_allclose(dense.log_sd, shifted.log_sd, equal_nan=True, atol=5e-7)
    np.testing.assert_allclose(dense.dependence, shifted.dependence, equal_nan=True, atol=5e-7)


def test_one_sided_emergence_is_retained_in_occupancy():
    s = simulate_cells("unilateral_emergence", donors=12, cells=300)
    summary = summarize(s.matrix, s.obs, s.schema)
    result = fit(summary, s.schema, references=(.5,))
    idx = s.schema.flat_states.index(("epithelial", "emergent"))
    assert not result.schema.supported[idx]
    assert result.metric.owners[idx] == ()
    assert result.primary.source_vectors["state"][idx] > 0
    assert bootstrap(summary, result).status == "boundary_use_occupancy_bounds"
    assert zero_detection_upper(3) == pytest.approx(.63159685)


def test_frozen_covariance_support_refuses_missing_validation_stratum():
    s = simulate_cells("mean", donors=5, cells=240)
    donor = summarize(s.matrix, s.obs, s.schema)
    discovery = fit(donor, s.schema, references=(.5,))
    first = donor.mean.copy()
    first[donor.obs.species.eq("A"), 0] = np.nan
    with pytest.raises(UnsupportedDesign, match="frozen molecular"):
        fit(replace(donor, mean=first), discovery.schema, metric=discovery.metric, references=(.5,))


def test_bootstrap_requires_the_fitted_covariate_design():
    s = simulate_cells("dependence", donors=12, cells=220)
    unit = summarize(s.matrix, s.obs, s.schema, covariates=("study", "sex"))
    model = fit(unit, s.schema, covariates=("sex",), references=(.5,))
    with pytest.raises(ValueError, match="fitted adjustment"):
        bootstrap(unit, model, covariates=())


def test_boundary_at_sensitivity_reference_preserves_primary_interior_test():
    schema = Schema(("type1", "type2"), (("state",), ("state",)), (), (), (False, False))
    obs = pd.DataFrame([(sp, arm, i) for sp in ("A", "B") for arm in (0, 1) for i in range(12)],
                       columns=["species", "condition", "donor_id"])
    counts = np.repeat([[80, 20], [60, 40], [20, 80], [25, 75]], 12, axis=0)
    empty = np.empty((len(obs), 2, 0))
    unit = DonorSummaries(obs, counts, empty, empty, empty)
    point = fit(unit, schema, study=None)
    uncertainty = bootstrap(unit, point, iterations=21)
    assert uncertainty.status == "interior"
    assert 0.5 in uncertainty.reference_intervals
    assert 0.0 not in uncertainty.reference_intervals
