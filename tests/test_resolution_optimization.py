from itertools import product

import numpy as np
import pandas as pd
import pytest

from scdecode import DonorPopulation, anchor_state_mappings, compare_donor_populations
from scdecode.molecular_sampling import thinning_kernel


def _fit(left_arms, right_arms, options=None, **kwargs):
    n = len(right_arms[0])
    obs = pd.DataFrame({"donor_id": ["x", "y", "x", "y"], "condition": [0, 0, 1, 1]})
    pops = [
        DonorPopulation(
            name, obs, tuple(("T", str(k)) for k in range(arms.shape[1])), np.repeat(arms, 2, axis=0), **kw
        )
        for name, arms, kw in zip(
            ("A", "B"),
            (left_arms, right_arms),
            (kwargs.pop("left_kwargs", {}), kwargs.pop("right_kwargs", {})),
        )
    ]
    maps = anchor_state_mappings([[0]], [[0]] * n, left_types=["T"], right_types=["T"] * n, max_distance=0)
    return compare_donor_populations(
        *pops, mappings=maps, confidence=None, resolution_options=options, **kwargs
    )["resolution_analysis"]["anchor_common"]


def _gap(joint, absent_laws):
    mass = joint.sum(axis=2)
    conditional = np.divide(joint, mass[:, :, None], out=np.zeros_like(joint), where=mass[:, :, None] > 0)
    for e, overrides in absent_laws.items():
        for h, law in overrides.items():
            assert mass[int(h), e] == 0
            np.testing.assert_allclose(law.sum(), 1)
            conditional[int(h), e] = law
    np.testing.assert_allclose(conditional.sum(axis=2), 1.0)
    a, b = (mass[1] + mass[2]) / 2, (mass[0] + mass[3]) / 2
    f, g = (conditional[1] + conditional[2]) / 2, (conditional[0] + conditional[3]) / 2
    occ = 0.5 * np.square(np.sqrt(a) - np.sqrt(b)).sum()
    mol = 0.5 * np.sum(np.sqrt(a * b) * np.square(np.sqrt(f) - np.sqrt(g)).sum(axis=1))
    left, right = a[:, None] * f, b[:, None] * g
    full = 0.5 * np.square(np.sqrt(left) - np.sqrt(right)).sum()
    np.testing.assert_allclose(full, occ + mol, atol=1e-14)
    return occ, occ - mol


def _check_decomposition(row):
    np.testing.assert_allclose(row["occupancy"], row["type"] + row["within_type"], atol=1e-14)
    np.testing.assert_allclose(row["total"], row["occupancy"] + row["molecular"], atol=1e-14)
    np.testing.assert_allclose(
        row["occupancy_minus_molecular"], row["occupancy"] - row["molecular"], atol=1e-14
    )
    if "by_type" in row:
        for group in row["by_type"].values():
            _check_decomposition(group)
        for key in row.keys() - {"by_type"}:
            np.testing.assert_allclose(row[key], sum(v[key] for v in row["by_type"].values()), atol=1e-14)


def test_biological_components_enclose_and_reproduce_each_fine_witness():
    from scdecode.biological_sources import BIOLOGICAL_SOURCES
    from scdecode.molecular_sampling import transcript_law

    outcomes = transcript_law([[1, 1, 0]], [0, 1], depth=2).outcomes
    rng = np.random.default_rng(214)
    left = rng.dirichlet(np.ones(len(outcomes)), 2)[:, None, :]
    right = rng.dirichlet(np.ones(2 * len(outcomes)), 2).reshape(2, 2, -1)
    fine = _fit(left, right, {"max_nodes": 10}, outcomes=outcomes)
    for objective in fine["resolution_optimization"]["objectives"].values():
        for endpoint in objective["endpoint_decompositions"].values():
            _check_decomposition(endpoint)
            assert sum(endpoint[key] for key in BIOLOGICAL_SOURCES) == pytest.approx(endpoint["molecular"])
            for key in BIOLOGICAL_SOURCES:
                lo, hi = fine["fine_bounds"][key]
                assert lo - 1e-12 <= endpoint[key] <= hi + 1e-12


def test_eight_star_reuses_each_native_cell_once_at_both_attained_extrema():
    left = np.ones((2, 1, 1))
    right = np.full((2, 8, 1), 1 / 8)
    r = _fit(left, right)
    opt = r["resolution_optimization"]
    comp = opt["strata"][0]["components"][0]
    for source, field in (("occupancy", "occupancy"), ("occupancy_minus_molecular", "gap")):
        result = opt["objectives"][source]
        np.testing.assert_allclose(result["certified_range"], [0, 0.25])
        np.testing.assert_allclose(result["attained_range"], [0, 0.25])
        np.testing.assert_allclose(result["endpoint_optimality_gap"], 0)
        np.testing.assert_allclose(r["fine_bounds"][source], [0, 0.25])
        assert comp["occupancy"]["vertices_evaluated"] == 64
        for k, w in enumerate(comp[field]["allocations"]):
            front = w["joint"]
            np.testing.assert_allclose(front[:2].sum(axis=1), 1)
            np.testing.assert_allclose(front[2:], right)
            blank = {x["slot"]: x["arm_conditionals"] for x in w["empty_state_completions"]}
            np.testing.assert_allclose(_gap(front, blank), result["attained_range"][k])
    assert opt["fitted_dominant_source"] is None
    assert opt["decomposition_optimization_status"] == "tolerance_met"
    for key, objective in opt["objectives"].items():
        expected = [0, 0] if key in ("molecular", "type") else [0, 0.25]
        for field in ("attained_range", "certified_range"):
            np.testing.assert_allclose(objective[field], expected, atol=1e-14)
        for k, row in enumerate(objective["endpoint_decompositions"].values()):
            _check_decomposition(row)
            np.testing.assert_allclose(row[key], expected[k], atol=1e-14)


def test_general_gap_bounds_cover_atom_dependent_assignments_and_witnesses_replay():
    left = np.array([[[0.8, 0.2]], [[0.25, 0.75]]])
    right = np.array([[[0.1, 0.25], [0.5, 0.15]], [[0.05, 0.5], [0.35, 0.1]]])
    fit = _fit(left, right, {"max_nodes": 19, "tolerance": 1e-8})
    opt = fit["resolution_optimization"]
    comp = opt["strata"][0]["components"][0]
    result = opt["objectives"]["occupancy_minus_molecular"]
    for k, w in enumerate(comp["gap"]["allocations"]):
        np.testing.assert_allclose(w["joint"][:2].sum(axis=1), left[:, 0])
        np.testing.assert_allclose(w["joint"][2:], right)
        blank = {x["slot"]: x["arm_conditionals"] for x in w["empty_state_completions"]}
        _, v = _gap(w["joint"], blank)
        np.testing.assert_allclose(v, result["attained_range"][k])
    lower, upper = result["certified_range"]
    for name, objective in opt["objectives"].items():
        for k, (row, witness) in enumerate(
            zip(
                objective["endpoint_decompositions"].values(),
                comp[objective["allocation_field"]]["allocations"],
                strict=True,
            )
        ):
            blank = {x["slot"]: x["arm_conditionals"] for x in witness["empty_state_completions"]}
            occ, gap = _gap(witness["joint"], blank)
            _check_decomposition(row)
            np.testing.assert_allclose(
                [row["occupancy"], row["molecular"], row["total"]],
                [occ, occ - gap, 2 * occ - gap],
                atol=1e-13,
            )
            np.testing.assert_allclose(row[name], objective["attained_range"][k], atol=1e-13)
    for fractions in product([0.1, 0.5, 0.9], repeat=4):
        allocation = np.asarray(fractions).reshape(2, 2)
        assigned = np.stack([allocation * left[:, 0], (1 - allocation) * left[:, 0]], axis=1)
        occ, value = _gap(np.concatenate([assigned, right]), {})
        for name, sample in (
            ("occupancy_minus_molecular", value),
            ("occupancy", occ),
            ("molecular", occ - value),
            ("total", 2 * occ - value),
        ):
            lo, hi = opt["objectives"][name]["certified_range"]
            assert lo - 1e-12 <= sample <= hi + 1e-12
    np.testing.assert_allclose(
        result["endpoint_optimality_gap"],
        np.abs(np.asarray(result["certified_range"]) - result["attained_range"]),
    )
    assert comp["nodes_evaluated"] <= 19
    assert comp["status"] == "node_limit" and not result["within_tolerance"]
    precise = _fit(left, right, {"max_nodes": 2000, "tolerance": 1e-5})
    refined = precise["resolution_optimization"]["objectives"]["occupancy_minus_molecular"]
    assert refined["within_tolerance"] and max(refined["endpoint_optimality_gap"]) < 1e-5
    assert (
        refined["certified_range"][0] > lower and refined["attained_range"][0] < result["attained_range"][0]
    )
    optimized = precise["resolution_optimization"]
    assert optimized["optimization_status"] == "tolerance_met"
    assert optimized["decomposition_optimization_status"] == "residual_gap_reported"
    # Even the outer total is smaller than the sum of two separately attained maxima.
    assert optimized["objectives"]["total"]["certified_range"][1] < sum(
        optimized["objectives"][k]["attained_range"][1] for k in ("occupancy", "molecular")
    )


def test_work_limits_keep_a_global_enclosure_and_never_claim_exactness_for_sampled_vertices():
    low = _fit(
        np.ones((2, 1, 1)), np.full((2, 8, 1), 1 / 8), {"max_vertices": 1, "max_nodes": 1, "tolerance": 0}
    )
    o = low["resolution_optimization"]["objectives"]["occupancy"]
    assert o["attained_range"][1] < 0.25 <= o["certified_range"][1]
    assert o["endpoint_optimality_gap"][1] > 0 and not o["within_tolerance"]
    with pytest.raises(ValueError, match="max_nodes"):
        _fit(np.ones((2, 1, 1)), np.ones((2, 1, 1)), {"max_nodes": 0})


def test_disjoint_support_witnesses_complete_the_entire_joint_distribution():
    fit = _fit(
        np.array([[[0.6, 0.4]], [[0.3, 0.7]]]), np.array([[[1.0, 0.0], [0.0, 0.0]], [[0.0, 1.0], [0.0, 0.0]]])
    )
    source = fit["resolution_optimization"]["strata"][0]["components"][0]["occupancy"]
    upper = source["allocations"][1]
    joint = upper["joint"]
    mass = joint.sum(axis=-1)
    a, b = (mass[1] + mass[2]) / 2, (mass[0] + mass[3]) / 2
    assert (np.logical_xor(a > 0, b > 0)).any()
    blank = {x["slot"]: x["arm_conditionals"] for x in upper["empty_state_completions"]}
    o, gap = _gap(joint, blank)
    np.testing.assert_allclose([o, 2 * o - gap], [upper["occupancy"], upper["total"]], atol=1e-14)


def test_shallow_endpoint_witnesses_respect_the_observed_two_transcript_laws():
    outcomes = np.array([[3, 0], [2, 1], [1, 2], [0, 3]])
    kernel = thinning_kernel(outcomes, 2)
    left = np.zeros((2, 1, 4))
    right = np.full((2, 2, 4), 1 / 8)
    deep = np.array([[[0.15, 0.35, 0.25, 0.25]], [[0.4, 0.1, 0.4, 0.1]]])
    q = (deep.reshape(2, 4) @ kernel)[:, None, :]
    kw = dict(missing_mass=np.ones((4, 1)), shallow_laws={2: np.repeat(q, 2, axis=0)})
    fitted = _fit(left, right, {"max_nodes": 5}, left_kwargs=kw, outcomes=outcomes)["resolution_optimization"]
    assert fitted["status"] == "feasible"
    component = fitted["strata"][0]["components"][0]
    for field in ("gap", "molecular", "total", "occupancy"):
        for w in component[field]["allocations"]:
            np.testing.assert_allclose(w["joint"][:2].sum(axis=1) @ kernel, q[:, 0], atol=1e-8)
            np.testing.assert_allclose(w["joint"][2:], right)
            assert {x["depth"] for x in w["shallow_allocations"]} == {2}


def test_incompatible_empirical_depth_law_does_not_get_a_joint_certificate():
    outcomes = np.array([[3, 0], [2, 1], [1, 2], [0, 3]])
    left = np.zeros((2, 1, 4))
    right = np.full((2, 2, 4), 1 / 8)
    # At depth three no deep histogram thins to exclusively mixed pairs.
    kw = dict(missing_mass=np.ones((4, 1)), shallow_laws={2: np.broadcast_to([0.0, 1.0, 0.0], (4, 1, 3))})
    r = _fit(left, right, left_kwargs=kw, outcomes=outcomes)
    opt = r["resolution_optimization"]
    assert opt["status"] == "no_verified_shallow_completion"
    assert opt["objectives"]["occupancy_minus_molecular"]["certified_range"] is None
    assert opt["fitted_dominant_source"] is None
    assert opt["objectives"]["occupancy"]["certified_range"] is not None
    for name in ("molecular", "total", "occupancy_minus_molecular"):
        assert r["fine_bounds"][name] is None
        assert opt["objectives"][name]["attained_range"] is None
        assert opt["objectives"][name]["endpoint_decompositions"] is None
    for name in ("occupancy", "within_type", "type"):
        for i, row in enumerate(opt["objectives"][name]["endpoint_decompositions"].values()):
            assert row["molecular"] is None and row["total"] is None
            np.testing.assert_allclose(row[name], opt["objectives"][name]["attained_range"][i])


def test_small_ambiguous_parent_cannot_reverse_identified_occupancy_dominance():
    obs = pd.DataFrame({"condition": [0, 0, 1, 1], "donor_id": ["a", "b", "a", "b"]})
    left = np.array([[0.75, 0.23, 0.02], [0.23, 0.75, 0.02]])
    right = np.array([[0.23, 0.75, 0.01, 0.01], [0.75, 0.23, 0.01, 0.01]])
    populations = [
        DonorPopulation(
            name,
            obs,
            tuple(("T", str(i)) for i in range(p.shape[1])),
            np.repeat(p[:, :, None] * np.array([0.5, 0.5]), 2, axis=0),
        )
        for name, p in zip(("A", "B"), (left, right))
    ]
    maps = anchor_state_mappings(
        [[0], [2], [4]], [[0], [2], [4], [4]], left_types=["T"] * 3, right_types=["T"] * 4, max_distance=0
    )
    fit = compare_donor_populations(*populations, mappings=maps, confidence=None)
    opt = fit["resolution_analysis"]["anchor_common"]["resolution_optimization"]
    result = opt["objectives"]["occupancy_minus_molecular"]
    assert result["certified_range"][0] > 0.12
    assert opt["fitted_dominant_source"] == "occupancy"
    for record in opt["strata"][0]["components"]:
        for endpoint in record["gap"]["allocations"]:
            assert endpoint["max_linear_constraint_residual"] < 1e-12


def test_target_weighted_two_type_witnesses_sum_over_independent_stratum_allocations():
    left = np.array([[[0.20, 0.55, 0.25], [0.40, 0.20, 0.40]], [[0.60, 0.15, 0.25], [0.30, 0.25, 0.45]]])
    right = np.array(
        [
            [[0.65, 0.10, 0.15, 0.10], [0.25, 0.35, 0.30, 0.10]],
            [[0.25, 0.25, 0.35, 0.15], [0.40, 0.30, 0.20, 0.10]],
        ]
    )
    types = [["B", "T", "T"], ["B", "T", "T", "T"]]
    obs = pd.DataFrame(
        [
            {"age": age, "condition": h, "donor_id": f"{age}-{i}"}
            for age in ("young", "old")
            for h in (0, 1)
            for i in (0, 1)
        ]
    )
    pops = []
    cond = np.array([[[0.2, 0.8], [0.7, 0.3]], [[0.8, 0.2], [0.4, 0.6]]])
    for side, mass in enumerate((left, right)):
        joint = mass[..., None] * (cond if side == 0 else cond[::-1])[:, :, None, :]
        joint = np.repeat(joint.reshape(4, len(types[side]), 2), 2, axis=0)
        pops.append(
            DonorPopulation(str(side), obs, tuple((t, str(i)) for i, t in enumerate(types[side])), joint)
        )
    maps = anchor_state_mappings(
        [[0], [0], [3]], [[0], [0], [3], [3]], left_types=types[0], right_types=types[1], max_distance=0
    )
    fit = compare_donor_populations(
        *pops,
        mappings=maps,
        confidence=None,
        covariates=["age"],
        target=[{"age": "young", "weight": 0.8}, {"age": "old", "weight": 0.2}],
        resolution_options={"max_nodes": 5},
    )
    opt = fit["resolution_analysis"]["anchor_common"]["resolution_optimization"]
    for metric, result in opt["objectives"].items():
        for k, row in enumerate(result["endpoint_decompositions"].values()):
            expected = {t: np.zeros(3) for t in types[0]}
            for stratum in opt["strata"]:
                w = stratum["weight"]
                for t, value in stratum["type_energy_by_type"].items():
                    expected[t][0] += w * value
                for component in stratum["components"]:
                    joint = component[result["allocation_field"]]["allocations"][k]
                    o, m = joint["occupancy"], joint["molecular"]
                    expected[component["type"]][1:] += w * np.array([o, m])
            _check_decomposition(row)
            np.testing.assert_allclose(row[metric], result["attained_range"][k], atol=1e-13)
            for t, reference in expected.items():
                actual = row["by_type"][t]
                np.testing.assert_allclose(
                    [actual["type"], actual["occupancy"], actual["molecular"]], reference, atol=1e-13
                )
            assert row["type"] > 0 and row["within_type"] > 0
