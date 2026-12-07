"""Additive source reporting, localized energies and joint positive-total shares."""

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linprog

from scdecode.correspondence import StateMapping, identity_state_mapping
from scdecode.population import DonorPopulation, compare_donor_populations
from scdecode.population_decomposition import _percentages, build_population_decomposition


def _bounds(o, m):
    return {
        "total": [sum(x) for x in zip(o, m)],
        "occupancy": o,
        "molecular": m,
        "type": o,
        "within_type": [0, 0],
    }


def _key(rows):
    return {x["key"]: x for x in rows}


def test_shares_respect_mapping_dependence_and_separate_donor_families():
    first, second = _bounds([0.1, 0.1], [0.1, 0.1]), _bounds([0.45, 0.45], [0.45, 0.45])
    finite = _bounds([0.25, 0.4], [0.05, 0.12])
    direct = _bounds([0.33, 0.37], [0.08, 0.11])
    finite2 = _bounds([0.0, 0.19], [0.0, 0.9])
    direct2 = _bounds([0.12, 0.37], [0.01, 0.5])
    report = {
        "mappings": {
            "reported": {"bounds": first, "inference": {"confidence": 0.95, "energy_intervals": finite}},
            "other": {"bounds": second, "inference": {"confidence": 0.95, "energy_intervals": finite2}},
        },
        "simultaneous_intervals": finite2,
        "direct_inference": {
            "confidence": 0.95,
            "coverage": "pointwise_asymptotic_with_finite_sample_mass_protection",
            "mappings": {"reported": {"intervals": direct}, "other": {"intervals": direct2}},
        },
    }
    dec = build_population_decomposition(report)
    row = _key(dec["rows"])["occupancy"]
    assert row["estimate"] is None and row["fitted_bounds"] == [0.1, 0.45]
    assert row["percent_of_total_bounds"] == pytest.approx([50, 50]) and row["percent_of_total"] == 50
    assert row["finite_sample_percent_bounds"] is None and row["direct_percent_bounds"] is not None
    first_row = _key(dec["by_mapping"]["reported"]["rows"])["occupancy"]
    assert first_row["finite_sample_interval"] == finite["occupancy"]
    assert first_row["finite_sample_percent_bounds"] == pytest.approx([100 * 0.25 / 0.37, 100 * 0.4 / 0.45])
    assert first_row["direct_interval"] == direct["occupancy"]


def test_zero_total_and_legacy_compact_or_absent_donor_intervals():
    zero = {"bounds": _bounds([0, 0.3], [0, 0.1])}
    yes = {"bounds": _bounds([0.2, 0.2], [0.1, 0.1])}
    data = build_population_decomposition({"mappings": {"A": zero, "B": yes}})
    assert all(row["percent_of_total_bounds"] is None for row in data["rows"])
    assert _key(data["by_mapping"]["B"]["rows"])["occupancy"]["percent_of_total"] == pytest.approx(200 / 3)
    assert all(
        row["finite_sample_interval"] is None and row["direct_interval"] is None for row in data["rows"]
    )
    compact = build_population_decomposition(
        {"mapping_bounds": yes["bounds"], "simultaneous_intervals": zero["bounds"]}
    )
    assert compact["cell_type_response"] == []
    assert compact["by_mapping"] == {} and not _key(compact["rows"])["occupancy"]["percent_of_total_bounds"]
    assert _key(compact["rows"])["occupancy"]["finite_sample_interval"] == [0, 0.3]


def test_tree_share_projection_matches_fractional_linear_program():
    # Charnes-Cooper transform: y=x/T and h=1/T. Fitted interval bounds on x
    # become lo*h <= y <= hi*h, with y_total=1 and homogeneous sum identities.
    keys = [
        "total",
        "occupancy",
        "molecular",
        "type",
        "within_type",
        "molecular_mean",
        "molecular_second_order",
        "molecular_higher_order",
    ]
    rng = np.random.default_rng(721)
    for _ in range(6):
        leaves = rng.uniform(0.0001, 0.07, 5)
        values = np.r_[leaves.sum(), leaves[:2].sum(), leaves[2:].sum(), leaves]
        lo = values * rng.uniform(0.2, 0.99, len(values))
        hi = values * rng.uniform(1.01, 2.0, len(values))
        bounds = dict(zip(keys, zip(lo, hi)))
        shares = _percentages(bounds)
        eq = np.zeros((4, 9))
        eq[0, 0] = 1
        for i, (parent, children) in enumerate(((0, [1, 2]), (1, [3, 4]), (2, [5, 6, 7])), 1):
            eq[i, parent] = 1
            eq[i, children] = -1
        inequality = np.block([[np.eye(8), -hi[:, None]], [-np.eye(8), lo[:, None]]])
        for i, key in enumerate(keys):
            model = dict(A_eq=eq, b_eq=[1, 0, 0, 0], A_ub=inequality, b_ub=np.zeros(16), method="highs")
            obj = np.eye(9)[i]
            expected = [linprog(obj, **model).fun, -linprog(-obj, **model).fun]
            assert shares[key] == pytest.approx(np.asarray(expected) * 100, abs=1e-7)


def test_weighted_state_and_type_localization_across_strata_with_repeated_subtype_names():
    n = 3
    obs = pd.DataFrame(
        {
            "donor_id": np.arange(4 * n),
            "condition": np.tile(np.repeat([0, 1], n), 2),
            "age": np.repeat(["young", "old"], 2 * n),
        }
    )
    labels = (("X", "shared name"), ("X", "second"), ("Y", "shared name"))
    rng = np.random.default_rng(8)
    pops = [
        DonorPopulation(s, obs, labels, rng.dirichlet(np.ones(9), len(obs)).reshape(-1, 3, 3))
        for s in ("A", "B")
    ]
    out = compare_donor_populations(
        *pops,
        confidence=None,
        covariates=("age",),
        target=[{"age": "old", "weight": 0.8}, {"age": "young", "weight": 0.2}],
    )
    dec = out["decomposition"]
    mapped = dec["by_mapping"]["annotated"]
    rows = _key(dec["rows"])
    assert set(rows) == {"total", "occupancy", "molecular", "type", "within_type"}
    for level in ("by_type", "by_state"):
        for source in ("molecular", "occupancy", "total"):
            assert sum(x["energies"][source]["estimate"] for x in mapped[level]) == pytest.approx(
                rows[source]["estimate"]
            )
    assert len(set(x["label"] for x in mapped["by_state"])) == 3
    owner = mapped["by_type"][0]["type"]
    e = mapped["by_type"][0]["energies"]
    assert e["type"]["estimate"] + e["within_type"]["estimate"] == pytest.approx(e["occupancy"]["estimate"])
    input_strata = out["mappings"]["annotated"]["strata"]
    assert e["within_type"]["estimate"] == pytest.approx(
        sum(s["weight"] * s["by_type"][owner]["within_type"] for s in input_strata)
    )


def test_model_relaxation_unavailable_fine_terms_and_depth_limited_increments():
    fit = _bounds([0.1, 0.1], [0.2, 0.2])
    fit.update(molecular_mean=[0.2, 0.2], molecular_second_order=[0, 0], molecular_higher_order=[0, 0])
    fine = _bounds([0.1, 0.15], [0.2, 0.3])
    fine.update(total=None, molecular=None)
    source = {
        "depth": 1,
        "mappings": {
            "registered": {"bounds": fit, "strata": [{"shallow_model_status": "first_moment_relaxation"}]}
        },
        "resolution_analysis": {
            "registered": {
                "fine_bounds": fine,
                "ambiguous_common_columns": [0],
                "resolution_optimization": {
                    "decomposition_optimization_status": "no_verified_shallow_completion",
                    "objectives": {"occupancy": {}},
                },
            }
        },
    }
    d = build_population_decomposition(source)
    r = _key(d["rows"])
    m = d["by_mapping"]["registered"]
    f = _key(m["fine_rows"])
    assert m["shallow_model_status"] == "first_moment_relaxation"
    assert m["fine_optimization_status"] == "no_verified_shallow_completion"
    assert f["total"]["estimate"] is None and f["total"]["fitted_bounds"] is None
    assert all(v["percent_of_total_bounds"] is None for v in f.values())
    assert f["occupancy"]["certificate_path"][-1] == "occupancy"
    assert r["molecular_second_order"]["component_status"] == "outside_measured_depth"
    assert r["molecular_higher_order"]["component_status"] == "outside_measured_depth"
    assert r["molecular_mean"]["component_status"] == "included"
    assert sum(r[k]["percent_of_total"] for k in d["identities"]["molecular"]) == pytest.approx(
        r["molecular"]["percent_of_total"]
    )


def test_numerically_tiny_component_survives_subtraction_and_zero_total_is_withheld():
    b = _bounds([1e-22, 1e-22], [0.5, 0.5])
    b["occupancy_minus_molecular"] = [-0.5, -0.5]
    out = _percentages(b)
    np.testing.assert_allclose(out["occupancy"], [2e-20, 2e-20], rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(out["molecular"], [100, 100])
    assert all(v is None for v in _percentages(_bounds([1e-32, 1e-32], [0.0, 0.0])).values())


def test_fine_donor_rows_keep_gap_and_common_components_in_their_own_confidence_family():
    common_fit = _bounds([0.27, 0.27], [0.2, 0.2])
    common_fit.update(type=[0.08, 0.08], within_type=[0.19, 0.19])
    fine_fit = dict(common_fit, occupancy=[0.4, 0.4], within_type=[0.32, 0.32], total=[0.6, 0.6])
    finite = dict(occupancy=[0.25, 0.3], type=[0.04, 0.12], within_type=[0.18, 0.24])
    report = {
        "mappings": {"anchored": {"bounds": common_fit, "inference": {"energy_intervals": finite}}},
        "direct_inference": {"mappings": {"anchored": {"intervals": {"occupancy": [0.1, 0.27]}}}},
        "resolution_analysis": {
            "anchored": {
                "fine_bounds": fine_fit,
                "ambiguous_common_columns": [0],
                "fine_occupancy_confidence_lowers": {
                    "finite_sample": {"lower": 0.25, "coverage": "finite_sample"},
                    "direct": {"lower": 0.1, "coverage": "pointwise_asymptotic"},
                },
                "fine_gap_confidence_intervals": {
                    "finite_sample": {"interval": [0.1, 0.4]},
                    "direct": {"interval": [-0.4, 0.3]},
                },
            }
        },
    }
    group = build_population_decomposition(report)["by_mapping"]["anchored"]
    rows = _key(group["fine_rows"])
    assert group["fine_donor_coverage"] == {
        "finite_sample": "finite_sample",
        "direct": "pointwise_asymptotic",
    }
    expected = {
        "type": [0.04, 0.12],
        "within_type": [0.18, 0.66],
        "occupancy": [0.25, 0.7],
        "molecular": [0, 0.45],
        "total": [0.25, 1],
    }
    for k, interval in expected.items():
        assert rows[k]["finite_sample_interval"] == pytest.approx(interval)
    assert rows["occupancy"]["finite_sample_percent_bounds"] == pytest.approx([55, 100])
    assert rows["molecular"]["finite_sample_percent_bounds"] == pytest.approx([0, 45])
    assert rows["occupancy"]["direct_interval"] == pytest.approx([0.1, 0.65])
    assert rows["type"]["direct_interval"] is None and rows["within_type"]["direct_interval"] is None
    assert rows["occupancy"]["direct_percent_bounds"] == pytest.approx([100 / 6, 100])
    assert rows["occupancy"]["fitted_bounds"] == [0.4, 0.4]


@pytest.mark.parametrize("lower", [0, 0.12])
def test_fine_singleton_outcome_only_permits_percentages_at_positive_total(lower):
    fit = _bounds([0.2, 0.2], [0, 0])
    data = {
        "mappings": {
            "map": {
                "bounds": fit,
                "strata": [{"arm_conditional_floor": np.ones((4, 1, 1))}],
                "inference": {"energy_intervals": {"occupancy": [lower, 1]}},
            }
        },
        "resolution_analysis": {
            "map": {
                "ambiguous_common_columns": [0],
                "fine_bounds": fit,
                "fine_gap_confidence_intervals": {"finite_sample": {"interval": [lower, 0.8]}},
            }
        },
    }
    rows = _key(build_population_decomposition(data)["by_mapping"]["map"]["fine_rows"])
    assert rows["molecular"]["finite_sample_interval"] == [0, 0]
    assert (
        rows["occupancy"]["finite_sample_interval"] == rows["total"]["finite_sample_interval"] == [lower, 0.8]
    )
    assert rows["occupancy"]["finite_sample_percent_bounds"] == ([100, 100] if lower > 0 else None)
    assert rows["molecular"]["finite_sample_percent_bounds"] == ([0, 0] if lower > 0 else None)


def test_count_fit_reports_biological_partition_and_keeps_depth_diagnostic():
    from scdecode.biological_sources import BIOLOGICAL_SOURCES

    rng = np.random.default_rng(141)
    obs = pd.DataFrame({"donor_id": np.arange(16), "condition": np.repeat([0, 1], 8)})
    outcomes = np.array([[2, 0, 0], [0, 2, 0], [1, 1, 0], [0, 0, 2], [1, 0, 1], [0, 1, 1]])
    pops = [DonorPopulation(species, obs, (("T", "s"),), rng.dirichlet(np.ones(6), 16)[:, None, :])
            for species in ("A", "B")]
    result = compare_donor_populations(*pops, outcomes=outcomes, split_repeats=0)
    decomposition = result["decomposition"]
    rows = _key(decomposition["rows"])
    mapped = decomposition["by_mapping"]["annotated"]
    for source in BIOLOGICAL_SOURCES:
        assert mapped["by_state"][0]["energies"][source]["estimate"] == pytest.approx(rows[source]["estimate"])
        assert mapped["by_type"][0]["energies"][source]["estimate"] == pytest.approx(rows[source]["estimate"])
        assert rows[source]["direct_interval"] == pytest.approx([0, rows["molecular"]["direct_interval"][1]])
    assert tuple(decomposition["identities"]["molecular"]) == BIOLOGICAL_SOURCES
    assert sum(rows[k]["estimate"] for k in BIOLOGICAL_SOURCES) == pytest.approx(rows["total"]["estimate"])
    assert sum(rows[k]["percent_of_total"] for k in BIOLOGICAL_SOURCES) == pytest.approx(100)
    old = _key(decomposition["transcript_resolution_rows"])
    assert "molecular_second_order" not in rows and "molecular_second_order" in old
    assert old["total"]["estimate"] == rows["total"]["estimate"]


@pytest.mark.parametrize("confidence", [None, 0.95])
def test_cell_type_response_in_percentage_points_includes_private_states_and_target_weights(confidence):
    # Rows represent young control, young disease, old control and old disease.
    # Column 2 is a species-specific epithelial state in the annotation mapping.
    arm_masses = {
        "human": [[0.15, 0.05, 0.80], [0.25, 0.15, 0.60], [0.30, 0.10, 0.60], [0.40, 0.40, 0.20]],
        "mouse": [[0.35, 0.15, 0.50], [0.20, 0.10, 0.70], [0.50, 0.10, 0.40], [0.10, 0.10, 0.80]],
    }
    n = 40
    obs = pd.DataFrame({
        "donor_id": np.arange(4 * n),
        "age": np.repeat(["young", "old"], 2 * n),
        "condition": np.tile(np.repeat([0, 1], n), 2),
    })
    pops = []
    for species, masses in arm_masses.items():
        labels = (("Epithelial", "basal"), ("Epithelial", species + " only"), ("Immune", "myeloid"))
        joint = np.repeat(masses, n, axis=0)[:, :, None]
        pops.append(DonorPopulation(species, obs, labels, joint))
    pooled = np.array([[1, 0], [1, 0], [0, 1]])
    maps = [
        identity_state_mapping(pops[0].states, pops[1].states),
        StateMapping("pooled", pooled, pooled, ("Epithelial", "Immune")),
    ]
    report = compare_donor_populations(
        *pops, mappings=maps, confidence=confidence, split_repeats=0, covariates=("age",),
        target=[{"age": "young", "weight": 0.25}, {"age": "old", "weight": 0.75}],
    )
    output = report["decomposition"]["cell_type_response"]
    rows = {(row["species"], row["cell_type"]): row for row in output}
    expected = {
        ("human", "Epithelial"): (35, 70, 35),
        ("human", "Immune"): (65, 30, -35),
        ("mouse", "Epithelial"): (57.5, 22.5, -35),
        ("mouse", "Immune"): (42.5, 77.5, 35),
    }
    assert len(output) == len(rows) == len(expected)
    for key, values in expected.items():
        assert tuple(rows[key][f] for f in ("control_percent", "disease_percent", "change_pp")) == pytest.approx(values)
    if confidence is None:
        assert all(row["finite_sample_interval_pp"] is None for row in rows.values())
        return

    # Read the estimator's bands by biological label. Permute their stored
    # coordinate order for one mapping before rebuilding the report.
    intervals = {key: [] for key in expected}
    for name, mapping in report["mappings"].items():
        inference = mapping["inference"]
        types = inference["type_order"]
        weights = [stratum["weight"] for stratum in mapping["strata"]]
        for key in intervals:
            species, cell_type = key
            side = list(arm_masses).index(species)
            limits = [band["species_response"][side]["type"] for band in inference["response_bands"]]
            intervals[key].append([
                100 * np.dot(weights, [band[end][types.index(cell_type)] for band in limits])
                for end in ("lower", "upper")
            ])
        if name == "annotated":
            inference["type_order"] = types[::-1]
            for band in inference["response_bands"]:
                for side in band["species_response"]:
                    side["type"] = {end: values[::-1] for end, values in side["type"].items()}
    report["mappings"] = dict(reversed(report["mappings"].items()))
    rebuilt = build_population_decomposition(report)["cell_type_response"]
    assert len(rebuilt) == len(expected)
    for row in rebuilt:
        key = row["species"], row["cell_type"]
        lower, upper = np.asarray(intervals[key]).T
        assert row["finite_sample_interval_pp"] == pytest.approx([min(lower), max(upper)])
