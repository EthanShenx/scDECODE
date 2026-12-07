"""Seeded validation of the labelled population estimator on a small UMI panel.

Run from the project root with
python -m experiments.population_validation --out results/calibration/population_validation.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from scdecode.correspondence import StateMapping, anchor_state_mappings
from scdecode.molecular_sampling import transcript_law
from scdecode.population import DonorPopulation, compare_donor_populations


STATES = (("epithelium", "resting"), ("epithelium", "activated"))
OUTCOMES = transcript_law([[3, 0]], [0], depth=3).outcomes
SOURCES = ("occupancy", "molecular", "total")


def _design(species):
    # Both conditions share the same species-specific age imbalance.
    ages = np.repeat(["young", "old"], [12, 4] if species == "A" else [4, 12])
    return pd.DataFrame({"donor_id": np.arange(2 * len(ages)), "age": np.tile(ages, 2),
                         "condition": np.repeat([0, 1], len(ages))})


def _probabilities(obs):
    old = obs.age.eq("old").to_numpy()
    case = obs.condition.to_numpy()
    occupancy = 0.48 + case * np.where(old, -0.18, 0.20)
    # Identical species-specific response functions change with age and cell state.
    mean = np.column_stack((0.22 + case * np.where(old, -0.08, 0.30),
                            0.60 + case * np.where(old, 0.21, -0.18)))
    return occupancy, mean


def _oracle(species, *, occupancy_only=False):
    obs = _design(species)
    occupancy, mean = _probabilities(obs)
    if occupancy_only:
        occupancy = np.where(obs.condition.eq(1) & (species == "B"), 0.80, 0.40)
        mean[:] = [0.20, 0.65]
    k = OUTCOMES[:, 0]
    binom = np.array([1, 3, 3, 1])[k] * mean[:, :, None]**k * (1 - mean[:, :, None])**(3 - k)
    joint = np.column_stack((1 - occupancy, occupancy))[:, :, None] * binom
    return DonorPopulation(species, obs, STATES, joint)


def _sample(species, rng):
    obs = _design(species)
    occupancy, mean = _probabilities(obs)
    # Both species have the same independent donor-level biological variation.
    occupancy += rng.uniform(-0.10, 0.10, size=len(obs))
    mean += rng.uniform(-0.07, 0.07, size=mean.shape)
    low, high = (12, 48) if species == "A" else (32, 100)
    n_cells = rng.integers(low, high + 1, size=len(obs))
    donor = np.repeat(np.arange(len(obs)), n_cells)
    state = rng.binomial(1, occupancy[donor])
    low, high = (3, 12) if species == "A" else (8, 28)
    size = rng.integers(low, high + 1, size=len(donor))
    gene = rng.binomial(size, mean[donor, state])
    law = transcript_law(np.column_stack((gene, size - gene)), [0], depth=3)
    joint = np.zeros((len(obs), 2, len(OUTCOMES)))
    np.add.at(joint, (donor, state), law.probabilities)
    return DonorPopulation(species, obs, STATES, joint / n_cells[:, None, None])


def _fit(cohorts, *, standardize=True, confidence=None, **kwargs):
    return compare_donor_populations(*cohorts, covariates=("age",) if standardize else (),
                                     confidence=confidence, outcomes=OUTCOMES, **kwargs)


def _point(report):
    # All four arms have positive state mass for the identified scenarios.
    return {name: float(report["mapping_bounds"][name][0]) for name in SOURCES}


def _partial_support_example():
    # An unobserved biological label and an unused schema slot have the same
    # observed counts. Their known constraints on population mass differ.
    states = (*STATES, ("epithelium", "rare"), ("epithelium", "placeholder"))
    cohorts = []
    for species in ("A", "B"):
        arm = np.repeat([0, 1], 256)
        obs = pd.DataFrame({"donor_id": np.arange(len(arm)), "condition": arm})
        common = np.where(arm == 0, 0.1, 0.9)
        if species == "B":
            common = 1 - common
        joint = np.zeros((len(arm), 4, 2))
        joint[:, 0, :] = common[:, None] * np.array([0.8, 0.2])
        joint[:, 1, :] = (1 - common[:, None]) * np.array([0.4, 0.6])
        cohorts.append(DonorPopulation(species, obs, states, joint, bookkeeping_states=(states[-1],)))
    summary = compare_donor_populations(*cohorts, split_repeats=0)
    inference = summary["mappings"]["annotated"]["inference"]
    unresolved = inference["unresolved_states"][0]
    return {"donors_per_species_arm": 256, "unobserved_biological_state_unresolved": 2 in unresolved,
            "bookkeeping_state_unresolved": 3 in unresolved, "occupancy_energy": _point(summary)["occupancy"],
            "occupancy_interval": summary["simultaneous_intervals"]["occupancy"]}


def _oracles():
    cohorts = [_oracle(species) for species in ("A", "B")]
    raw, adjusted = (_fit(cohorts, standardize=adjust) for adjust in (False, True))
    occupancy = _fit([_oracle(species, occupancy_only=True) for species in ("A", "B")])
    maps = anchor_state_mappings(np.zeros((2, 1)), np.zeros((2, 1)), left_types=["epithelium"] * 2,
                                 right_types=["epithelium"] * 2, max_distance=0)
    uncertain = _fit(cohorts, mappings=maps)
    return {
        "age_modified_equal_species_responses": {"unadjusted": _point(raw), "standardized": _point(adjusted)},
        "occupancy_change_with_identical_conditional_expression": _point(occupancy),
        "tied_discovery_anchors": {"candidate_count": len(maps),
                                  "mapping_bounds": {k: uncertain["mapping_bounds"][k] for k in SOURCES}},
    }


def _annotation_resolution_example():
    """The same 90:10 to 10:90 shift labelled at unequal native resolutions."""
    arms = np.repeat([0, 1], 4)
    obs = pd.DataFrame({"donor_id": np.arange(len(arms)), "condition": arms})
    left = DonorPopulation("A", obs, (("T", "coarse"),), np.ones((8, 1, 1)))
    mass = np.where(arms == 0, .9, .1)
    right = DonorPopulation("B", obs, (("T", "first"), ("T", "second")),
                            np.stack((mass, 1-mass), axis=1)[:, :, None])
    options = dict(left_types=["T"], right_types=["T", "T"], max_distance=0.)
    common = anchor_state_mappings([[0.]], [[0.], [0.]], **options)
    fixed = StateMapping("fixed_half", [[.5, .5]], np.eye(2), ["T", "T"])
    identified = compare_donor_populations(left, right, mappings=common, confidence=None)
    assumption = compare_donor_populations(left, right, mappings=[fixed], confidence=None)
    return {"common_group_occupancy": identified["mapping_bounds"]["occupancy"],
            "fixed_half_occupancy": assumption["mapping_bounds"]["occupancy"],
            "refinements": identified["resolution_analysis"]}


def _eight_subtype_example():
    """Attainable sharp bounds on the eight-spoke graph with one molecular outcome."""
    n = 8
    conditions = np.repeat([0, 1], 2)
    obs = pd.DataFrame({"condition": conditions, "donor_id": np.arange(4)})
    left = DonorPopulation("A", obs, (("T", "parent"),), np.ones((4, 1, 1)))
    right = DonorPopulation("B", obs, tuple(("T", str(j)) for j in range(n)), np.full((4, n, 1), 1/n))
    mapping = anchor_state_mappings([[0]], np.zeros((n, 1)), left_types=["T"], right_types=["T"]*n,
                                    max_distance=0)
    fit = compare_donor_populations(left, right, mappings=mapping, confidence=None)
    fine = fit["resolution_analysis"]["anchor_common"]
    # At a maximum, the two coarse arms may be assigned to distinct singletons.
    # Each comparison endpoint still contains half of B's uniform distribution.
    maximum = (np.sqrt((1 + 1/n)/2) - np.sqrt(1/(2*n)))**2
    np.testing.assert_allclose(fine["fine_bounds"]["occupancy_minus_molecular"], [0, maximum], atol=1e-7)
    return {"analytic_bounds": [0., maximum], "common_occupancy": fit["mapping_bounds"]["occupancy"],
            "fine_occupancy": fine["fine_bounds"]["occupancy"], "optimization": fine["resolution_optimization"]}


def _dominance_across_refinements():
    """A small parent may split arbitrarily while two conserved populations swap abundances."""
    n = 512
    arm = np.repeat([0, 1], n)
    ids = np.tile(np.arange(n), 2)
    obs = pd.DataFrame({"donor_id": ids, "condition": arm})
    rng = np.random.default_rng(2203)
    cohorts = []
    for side, species in enumerate(("A", "B")):
        small = .02
        p = np.where(arm == side, .04, .94) + rng.uniform(-.01, .01, n)[ids]
        gene = .5 + rng.uniform(-.035, .035, n)[ids]
        if side:
            labels = ["x", "y", "sub1", "sub2"]
            mass = np.column_stack((p, 1-small-p, np.full(2*n, small/2), np.full(2*n, small/2)))
        else:
            labels = ["x", "y", "parent"]
            mass = np.column_stack((p, 1-small-p, np.full(2*n, small)))
        joint = mass[:, :, None] * np.column_stack((gene, 1-gene))[:, None, :]
        cohorts.append(DonorPopulation(species, obs, tuple(("T", s) for s in labels), joint))
    maps = anchor_state_mappings([[0], [1], [2]], [[0], [1], [2], [2]],
                                 left_types=["T"]*3, right_types=["T"]*4, max_distance=0.)
    fit = compare_donor_populations(*cohorts, mappings=maps, split_repeats=0, resolution_options={"max_nodes": 256})
    fine = fit["resolution_analysis"]["anchor_common"]
    small_cohorts = [DonorPopulation(p.species, p.obs.loc[ids < n//2].reset_index(drop=True),
                                     p.states, p.joint[ids < n//2]) for p in cohorts]
    smaller = compare_donor_populations(*small_cohorts, mappings=maps, split_repeats=0,
                                        resolution_options={"max_nodes": 256})
    small_fine = smaller["resolution_analysis"]["anchor_common"]
    return {"paired_donors_per_species": n, "ambiguous_parent_mass": small,
            "common_decomposition": fit["decomposition"]["rows"],
            "fine_decomposition": fit["decomposition"]["by_mapping"]["anchor_common"]["fine_rows"],
            "common_gap": fit["occupancy_minus_molecular"], "fine_gap": fine["fine_bounds"]["occupancy_minus_molecular"],
            "fine_finite_sample": fine["fine_gap_confidence_intervals"]["finite_sample"],
            "refinement_decision": fit["refinement_decision"],
            "smaller_cohort": {"paired_donors_per_species": n//2,
                               "fine_finite_sample": small_fine["fine_gap_confidence_intervals"]["finite_sample"],
                               "refinement_decision": smaller["refinement_decision"]},
            "optimization": fine["resolution_optimization"]}


def _exceptional_donor_example(seed=2204, repeats=128):
    """Condition on observing eight typical disease donors in a known two-component mixture."""
    n, prevalence = 8, .2
    baseline, exceptional = .001, .98
    a = baseline + prevalence * (exceptional - baseline)/2
    occupancy = 1 - np.sqrt(a*baseline) - np.sqrt((1-a)*(1-baseline))
    true_gap = .0092
    conditional_h2 = (occupancy - true_gap)/(1 - occupancy)
    gene_probability = .5 * (1 + np.sqrt(1 - (1 - conditional_h2)**2))
    # Independent two-point variations in occupancy and expression give the
    # stated population means. These eight typical donors balance both margins.
    x = np.tile([-1, -1, 1, 1], 4)
    y = np.tile([-1, 1, -1, 1], 4)
    arm = np.repeat([0, 1], n)
    obs = pd.DataFrame({"donor_id": np.arange(2*n), "condition": arm})
    def cohort(side, occupancy_noise, expression_noise, rare):
        mass = np.where(rare, exceptional, baseline * (1 + .08*occupancy_noise))
        gene = np.where(arm != side, gene_probability, 1-gene_probability) + .002*expression_noise
        joint = np.column_stack((mass, 1-mass))[:, :, None] * np.column_stack((gene, 1-gene))[:, None, :]
        return DonorPopulation(("A", "B")[side], obs, STATES, joint)
    cohorts = [cohort(side, x, y, np.zeros(len(x), dtype=bool)) for side in (0, 1)]
    fit = compare_donor_populations(*cohorts, split_repeats=0)
    d = fit["direct_inference"]
    rng = np.random.default_rng(seed)
    runs = {"all_typical_in_disease_arm": 0, "nominal_wrong_sign": 0, "guarded_wrong_sign": 0,
            "guarded_positive": 0, "nominal_interval_covered": 0}
    for _ in range(repeats):
        rare = (rng.random(2*n) < prevalence) & (arm == 1)
        samples = [cohort(side, rng.choice([-1, 1], size=2*n), rng.choice([-1, 1], size=2*n),
                          rare if side == 0 else np.zeros_like(rare)) for side in (0, 1)]
        decision = compare_donor_populations(*samples, split_repeats=0,
                                             seed=int(rng.integers(2**31)))["direct_inference"]
        lo, hi = decision["intervals"]["occupancy_minus_molecular"]
        runs["all_typical_in_disease_arm"] += int(not rare.any())
        runs["nominal_wrong_sign"] += int(decision["nominal_dominant_source"] == "molecular")
        runs["guarded_wrong_sign"] += int(decision["dominant_source"] == "molecular")
        runs["guarded_positive"] += int(decision["dominant_source"] == "occupancy")
        runs["nominal_interval_covered"] += int(lo <= true_gap <= hi)
    return {"independent_donors_per_arm": n, "exceptional_prevalence_in_A1": prevalence,
            "typical_state_mass": baseline, "exceptional_state_mass": exceptional,
            "probability_all_typical_in_A1": (1-prevalence)**n, "population_gap": true_gap,
            "nominal_interval": d["intervals"]["occupancy_minus_molecular"],
            "nominal_source": d["nominal_dominant_source"], "guarded_source": d["dominant_source"],
            "finite_sample_interval": d["guarded_decision"]["finite_sample_interval"],
            "sensitivity": d["rare_donor_sensitivity"],
            "unconditional_simulation": {"seed": seed, "replicates": repeats, **runs}}


def _shallow_library_examples():
    """Identical depth-two libraries interpreted at two requested assay depths."""
    from anndata import AnnData
    from scdecode import run_anndata

    genes = ["gene", "ref"]
    registry = pd.DataFrame({key: genes for key in ("ortholog_id", "A", "B")})
    examples = {}
    for name, copies in (("pure", [2]*4), ("binomial_pair", [0, 1, 1, 2]), ("mixed_pair_only", [1]*4)):
        datasets = []
        for side in range(2):
            arm = np.repeat([0, 1], 16)
            target = np.where(arm != side, np.tile(copies, 8), 0)
            obs = pd.DataFrame({"donor_id": np.repeat(np.arange(8), 4), "condition": arm,
                                "cell_type": "T", "state": "s"}, index=list(map(str, range(32))))
            datasets.append(AnnData(np.column_stack((target, 2-target)), obs=obs, var=pd.DataFrame(index=genes)))
        by_depth = {}
        for depth in (2, 3):
            fit = run_anndata(*datasets, registry, species=("A", "B"), state_levels={"T": ["s"]},
                              molecular_genes=["gene"], normalization_genes=["ref"], confidence=None,
                              depth=depth, cell_draws=0, split_repeats=0)
            detail = fit["mappings"]["annotated"]["strata"][0]
            by_depth[str(depth)] = {k: fit["mapping_bounds"][k] for k in
                                    ("occupancy", "molecular_mean", "molecular_second_order",
                                     "molecular_higher_order", "molecular")}
            by_depth[str(depth)]["extension_statuses"] = sorted({q["status"] for q in detail["shallow_depth_groups"]})
            by_depth[str(depth)]["observed_depth_molecular_bounds"] = detail.get("observed_depth_molecular_bounds", {})
        examples[name] = by_depth
    np.testing.assert_allclose(examples["pure"]["3"]["molecular_mean"], [1, 1], atol=1e-8)
    np.testing.assert_allclose(examples["binomial_pair"]["3"]["molecular"], [.5, 1.], atol=1e-8)
    np.testing.assert_allclose(examples["binomial_pair"]["3"]["molecular_second_order"],
                               2**-.5 - .5, atol=1e-8)
    n = 100
    paired = []
    for side in range(2):
        arm = np.repeat([0, 1], n)
        target = 2 * (arm != side).astype(int)
        obs = pd.DataFrame({"donor_id": np.tile(np.arange(n), 2), "condition": arm,
                            "cell_type": "T", "state": "s"}, index=list(map(str, range(2*n))))
        paired.append(AnnData(np.column_stack((target, 2-target)), obs=obs, var=pd.DataFrame(index=genes)))
    fit = run_anndata(*paired, registry, species=("A", "B"), state_levels={"T": ["s"]}, molecular_genes=["gene"],
                      normalization_genes=["ref"], depth=3, confidence=.95, cell_draws=0, split_repeats=0)
    inference = fit["mappings"]["annotated"]["inference"]["observed_shallow_depths"]
    return {"measured_depth": 2, "donors_per_species_arm": 4, "scenarios": examples,
            "pure_paired_design": {"paired_donors_per_species": n,
                                   "unrestricted_finite_sample_gap": fit["occupancy_minus_molecular"]["finite_sample_interval"],
                                   "exchangeable_thinning": inference["implied_deep_contrast"]},
            "binomial_pair_analytic_cumulative": {"1": [1-2**-.5]*2, "2": [.5, .5], "3": [.5, 1.]}}


def _pure_mean_shift(seed):
    """Paired raw-UMI benchmark with zero latent within-arm variance at both native resolutions."""
    from anndata import AnnData
    from scdecode import run_population_anndata

    rng = np.random.default_rng(seed)
    roles = ["gene", "ref", "anchor"]
    registry = pd.DataFrame({key: roles for key in ("ortholog_id", "A", "B")})
    datasets = []
    cells, donors, draws = 80, 12, 32
    for side, species in enumerate(("A", "B")):
        rows, libraries = [], []
        states = np.repeat(["coarse", "coarse"] if side == 0 else ["first", "second"], cells // 2)
        # A separate calibration donor provides tied anchor measurements in both B labels.
        for state in np.unique(states):
            rows.append(("training", 0, "T", state))
            libraries.append([4, 4, 4])
        for donor in range(donors):
            for arm in (0, 1):
                p = .8 if arm != side else .2
                size = rng.integers(12, 49, size=cells)
                count = rng.binomial(size, p)
                rows.extend((str(donor), arm, "T", state) for state in states)
                libraries.extend(np.column_stack((count, size - count, np.ones(cells, dtype=int))))
        obs = pd.DataFrame(rows, columns=["donor_id", "condition", "cell_type", "state"])
        obs.index = obs.index.astype(str)
        datasets.append(AnnData(np.asarray(libraries), obs=obs, var=pd.DataFrame(index=roles)))
    fit = run_population_anndata(
        *datasets, registry, species=("A", "B"), molecular_genes=["gene"], normalization_genes=["ref"],
        native_state_levels={"A": {"T": ["coarse"]}, "B": {"T": ["first", "second"]}},
        anchor_genes=["anchor"], anchor_options={"max_distance": 0.}, discovery_units=[("A", "training"), ("B", "training")],
        depth=3, confidence=None, seed=seed, cell_draws=draws,
    )
    common, = fit["mappings"].values()
    fine, = fit["resolution_analysis"].values()
    sources = ("molecular_mean", "molecular_second_order", "molecular_higher_order")
    # Identical latent p in every cell of each arm. Binomial Hellinger affinity
    # is (sqrt(p q)+sqrt((1-p)(1-q)))**depth = 0.8**depth at these endpoints.
    increments = np.diff(1. - .8 ** np.arange(4))
    measured = np.array([common["bounds"][key][0] for key in sources])
    precision = common["conditional_cell_precision"]["endpoint_se"]
    np.testing.assert_allclose(measured.sum(), common["bounds"]["molecular"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(common["bounds"]["occupancy"], 0., atol=1e-12)
    if len(fine["ambiguous_common_columns"]) != 1 or len(fine["fine_slots"]) != 2:
        raise AssertionError("Independent tied anchors should identify one common group with two candidate substates.")
    return {
        "seed": seed, "paired_donors_per_species": donors, "cells_per_donor_arm": cells,
        "cell_resamples": draws, "arm_mean_proportions_A0_A1_B0_B1": [.2, .8, .8, .2],
        "within_arm_and_transported_latent_variance": 0.,
        "source_order": list(sources), "oracle_depth_increments": increments.tolist(),
        "fitted_depth_increments": measured.tolist(), "conditional_cell_se": [float(precision[s][0]) for s in sources],
        "common_occupancy": common["bounds"]["occupancy"], "common_molecular": common["bounds"]["molecular"],
        "fine_occupancy_outer_bounds": fine["fine_bounds"]["occupancy"],
        "fine_molecular_outer_bounds": fine["fine_bounds"]["molecular"],
        "interpretation": "Each extra transcript distinguishes the two fixed means more accurately. "
                          "The paired and higher-order increments are positive with zero latent variability.",
    }


def _eligibility_example():
    """One arm loses two molecular observations in a state with fixed captured mass."""
    from anndata import AnnData
    from scdecode import run_anndata
    species = ("A", "B")
    datasets, complete_case = [], {}
    for name in species:
        rows = [(d, c, state, cell) for c in (0, 1) for d in range(4)
                for state in ("s", "t") for cell in range(4)]
        obs = pd.DataFrame(rows, columns=["donor_id", "condition", "state", "within_state"])
        obs["donor_id"] = obs.condition.astype(str) + "_" + obs.donor_id.astype(str)
        obs["cell_type"] = "T"
        obs.index = obs.index.astype(str)
        low = (name == "A") & (obs.condition == 1) & (obs.state == "s") & (obs.within_state < 2)
        umi = np.column_stack((np.where(low, 1, 3), np.ones(len(obs), dtype=int)))
        datasets.append(AnnData(umi, obs=obs, var=pd.DataFrame(index=["gene", "ref"])))
        complete_case[name] = obs[umi.sum(axis=1) >= 3].groupby("condition").state.apply(lambda x: x.eq("s").mean()).tolist()
    registry = pd.DataFrame({k: ["gene", "ref"] for k in ("ortholog_id", *species)})
    by_depth = {}
    for depth in (2, 3):
        fit = run_anndata(*datasets, registry, species=species, molecular_genes=["gene"], normalization_genes=["ref"],
                          state_levels={"T": ["s", "t"]}, depth=depth, cell_draws=0, confidence=None)
        stratum = fit["mappings"]["annotated"]["strata"][0]
        by_depth[str(depth)] = {"captured_fraction_s": stratum["arm_state_mass"][:, 0].tolist(),
                                "occupancy": fit["mapping_bounds"]["occupancy"],
                                "molecular": fit["mapping_bounds"]["molecular"]}
    return {"complete_case_s_at_depth_three": complete_case, "captured_target": by_depth}


def _paired_abundance_cohort(species, n, rng, shared_response):
    """X is a coarse label in A and two native substates in B. Each donor supplies both arms."""
    arm = np.repeat([0, 1], n)
    ids = np.tile(np.arange(n), 2)
    obs = pd.DataFrame({"donor_id": ids, "condition": arm})
    reference = (.82, .24) if species == "A" or shared_response else (.30, .74)
    x = np.array(reference)[arm] + rng.uniform(-.12, .12, n)[ids]
    expression = np.array([.38, .63])[None, :] + rng.uniform(-.15, .15, (n, 2))[ids]
    n_cells = rng.integers(32, 81, len(arm))
    donor = np.repeat(np.arange(len(arm)), n_cells)
    is_y = rng.uniform(size=len(donor)) >= x[donor]
    genes = rng.binomial(3, expression[donor, is_y.astype(int)])
    labels = (("T", "X"), ("T", "Y"))
    state = is_y.astype(int)
    if species == "B":
        labels = (("T", "X1"), ("T", "X2"), ("T", "Y"))
        fine = rng.uniform(size=len(donor)) < np.where(arm[donor] == 0, .10, .90)
        state = np.where(is_y, 2, fine.astype(int))
    joint = np.zeros((len(arm), len(labels), 4))
    np.add.at(joint, (donor, state, genes), 1)
    return DonorPopulation(species, obs, labels, joint / n_cells[:, None, None])


def _additive_decomposition_example():
    """Five analytic contributions on a measured two-gene, three-UMI panel."""
    states = (("T", "resting"), ("T", "activated"), ("B", "single"))
    mass = np.array([[.45, .25, .30], [.20, .30, .50]])
    outcomes = transcript_law([[0, 0, 3]], [0, 1], depth=3).outcomes
    lookup = {tuple(y[:2]): i for i, y in enumerate(outcomes)}
    laws = np.zeros((2, 3, len(outcomes)))
    patterns = (
        ([(0, 0), (1, 0)], [.8, .2], [.2, .8]),
        ([(0, 0), (1, 0), (2, 0)], [.4, .2, .4], [.1, .8, .1]),
        ([(0, 0), (0, 1), (1, 0), (1, 1)], [.4, .1, .1, .4], [.1, .4, .4, .1]),
    )
    for state, (counts, first, second) in enumerate(patterns):
        columns = [lookup[pair] for pair in counts]
        laws[0, state, columns], laws[1, state, columns] = first, second
    arm = np.repeat([0, 1], 2)
    obs = pd.DataFrame({"condition": arm, "donor_id": np.arange(len(arm))})
    joint = mass[:, :, None] * laws
    populations = [DonorPopulation(species, obs, states, joint[np.abs(arm - side)])
                   for side, species in enumerate(("A", "B"))]
    fit = compare_donor_populations(*populations, outcomes=outcomes, confidence=None)
    # All three contrasts have affinity .8. The first is binary, the second
    # has identical means and the third has identical scored-gene marginals.
    overlap = np.sqrt(mass[0] * mass[1])
    parents = np.column_stack((mass[:, :2].sum(axis=1), mass[:, 2]))
    top = 1 - np.sqrt(parents[0] * parents[1]).sum()
    expected = {"type": top, "within_type": 1-overlap.sum()-top,
                "molecular_location": .2*overlap[0], "molecular_variability": .2*overlap[1],
                "molecular_dependence": .2*overlap[2]}
    total = sum(expected.values())
    rows = {r["key"]: r for r in fit["decomposition"]["rows"]}
    for key, energy in expected.items():
        np.testing.assert_allclose(rows[key]["estimate"], energy, atol=1e-12)
        np.testing.assert_allclose(rows[key]["percent_of_total"], 100*energy/total, atol=1e-10)
    np.testing.assert_allclose(rows["total"]["estimate"], total, atol=1e-12)
    return {"design": "Two parent types, three states and two scored genes plus pooled reference. "
                      "The three states contain isolated mean, marginal dispersion and joint-pattern changes.",
            "depth": 3, "scored_genes": 2, "outcomes": outcomes, "state_masses_by_pattern": mass,
            "conditional_laws_by_pattern": laws, "analytic_leaf_contributions": expected,
            "rows": fit["decomposition"]["rows"]}


def _transcript_resolution_example():
    """Check all five terms against independent closed forms for a depth-three assay."""
    states = (("T", "resting"), ("T", "activated"), ("B", "single"))
    masses = np.array([[.45, .25, .30], [.20, .30, .50]])
    rates = np.array([[.20, .55, .40], [.70, .30, .65]])
    arm = np.repeat([0, 1], 2)
    obs = pd.DataFrame({"condition": arm, "donor_id": np.arange(len(arm))})
    counts = OUTCOMES[:, 0]
    multiplicity = np.array([1, 3, 3, 1])[counts]
    populations = []
    for side, species in enumerate(("A", "B")):
        pattern = np.abs(arm - side)
        p = rates[pattern, :, None]
        histograms = multiplicity * p**counts * (1-p)**(3-counts)
        populations.append(DonorPopulation(species, obs, states, masses[pattern, :, None] * histograms))
    fit = compare_donor_populations(*populations, outcomes=OUTCOMES, confidence=None)

    parent = np.column_stack((masses[:, :2].sum(axis=1), masses[:, 2]))
    type_energy = 1 - np.sqrt(parent[0] * parent[1]).sum()
    overlap = np.sqrt(masses[0]*masses[1])
    affinity = np.sqrt(rates[0]*rates[1]) + np.sqrt((1-rates[0])*(1-rates[1]))
    cumulative = [overlap @ (1-affinity**order) for order in range(4)]
    expected = {"type": type_energy, "within_type": 1-overlap.sum()-type_energy,
                "molecular_mean": cumulative[1], "molecular_second_order": cumulative[2]-cumulative[1],
                "molecular_higher_order": cumulative[3]-cumulative[2]}
    total = sum(expected.values())
    rows = {r["key"]: r for r in fit["decomposition"]["transcript_resolution_rows"]}
    for key, energy in expected.items():
        np.testing.assert_allclose(rows[key]["estimate"], energy, atol=1e-12)
        np.testing.assert_allclose(rows[key]["percent_of_total"], 100*energy/total, atol=1e-10)
    np.testing.assert_allclose(rows["total"]["estimate"], total, atol=1e-12)
    return {"design": "Two parent types, three labelled states, one target gene and one reference category. "
                      "A control and B disease share the first pattern. A disease and B control share the second.",
            "state_masses_by_pattern": masses, "within_state_gene_probabilities_by_pattern": rates,
            "depth": 3, "analytic_leaf_contributions": expected, "rows": fit["decomposition"]["transcript_resolution_rows"]}


def _shipped_example():
    from scdecode import run_anndata
    from scdecode.cli import _fit_inputs, _load_fit_config

    config = _load_fit_config(Path(__file__).resolve().parents[1] / "examples/demo/population.json")
    with _fit_inputs(config) as (datasets, registry):
        fit = run_anndata(*datasets, registry, species=config.species, **config.analysis)
    return {"donor_arms": len(fit["qc"]),
            "captured_cells": sum(q["occupancy_cells"] for q in fit["qc"]),
            "below_molecular_depth": sum(q["molecular_missing_cells"] for q in fit["qc"]),
            "decomposition": fit["decomposition"]["rows"],
            "fitted": fit["mapping_bounds"], "distribution_free": fit["simultaneous_intervals"],
            "gap": fit["occupancy_minus_molecular"], "decision": fit["direct_inference"]}


def _mean_mcse(values):
    values = np.asarray([v for v in values if v is not None], dtype=float)
    if len(values) < 2:
        return {"usable": len(values), "mean": None, "mcse": None}
    return {"usable": len(values), "mean": float(values.mean()),
            "mcse": float(values.std(ddof=1) / np.sqrt(len(values)))}


ALTERNATIVE_STATES = (*STATES, ("epithelium", "rare"))
RARE_MASS = 0.0002
COMMON_FRACTIONS = np.array([.72, .25, .30, .60])  # Resting among the two common states, A0/A1/B0/B1.
ALTERNATIVE_MEANS = np.array([[.74, .25, .40], [.23, .70, .60], [.30, .73, .40], [.70, .25, .60]])


def _alternative_cohort(species, n, rng=None):
    case = np.repeat([0, 1], n)
    obs = pd.DataFrame({"donor_id": np.arange(2 * n), "condition": case})
    group = 2 * int(species == "B") + case
    common = COMMON_FRACTIONS[group]
    mean = ALTERNATIVE_MEANS[group]
    if rng is None:
        # Two-point Gauss-Legendre integration is exact for a degree-three
        # binomial outcome probability under uniform donor mean variation.
        k = OUTCOMES[:, 0]
        rates = mean[:, :, None, None] + np.array([-.05, .05])[:, None] / np.sqrt(3.)
        pmf = (np.array([1, 3, 3, 1])[k] * rates**k * (1 - rates)**(3 - k)).mean(axis=2)
        mass = np.column_stack(((1 - RARE_MASS) * common, (1 - RARE_MASS) * (1 - common),
                                np.full(len(obs), RARE_MASS)))
        return DonorPopulation(species, obs, ALTERNATIVE_STATES, mass[:, :, None] * pmf)

    common = common + rng.uniform(-.08, .08, len(obs))
    mean = mean + rng.uniform(-.05, .05, mean.shape)
    low, high = (10, 35) if species == "A" else (22, 65)
    n_cells = rng.integers(low, high + 1, size=len(obs))
    donor = np.repeat(np.arange(len(obs)), n_cells)
    draw = rng.uniform(size=len(donor))
    state = np.where(draw < RARE_MASS, 2, (draw >= RARE_MASS + (1 - RARE_MASS) * common[donor]).astype(int))
    low, high = (3, 10) if species == "A" else (8, 24)
    depth = rng.integers(low, high + 1, size=len(donor))
    gene = rng.binomial(depth, mean[donor, state])
    law = transcript_law(np.column_stack((gene, depth - gene)), [0], depth=3)
    joint = np.zeros((len(obs), len(ALTERNATIVE_STATES), len(OUTCOMES)))
    np.add.at(joint, (donor, state), law.probabilities)
    return DonorPopulation(species, obs, ALTERNATIVE_STATES, joint / n_cells[:, None, None])


def _summarize_direct(fits, truth):
    """Compare decision intervals and the distribution-free projection on identical draws."""
    direct, benchmark, regimes = [], [], {}
    decisions = {"occupancy": 0, "molecular": 0, "unresolved": 0}
    for report in fits:
        result = report["direct_inference"]
        direct.append(result["intervals"])
        decisions[result["dominant_source"] or "unresolved"] += 1
        regimes[result["status"]] = regimes.get(result["status"], 0) + 1
        gap = report["occupancy_minus_molecular"]
        benchmark.append({**report["simultaneous_intervals"],
                          "occupancy_minus_molecular": gap.get("finite_sample_interval", gap["simultaneous_interval"])})
    out = {}
    for source, value in truth.items():
        bounds = np.array([b[source] for b in direct])
        old = np.array([b[source] for b in benchmark])
        covered = int(((bounds[:, 0] <= value + 1e-12) & (value <= bounds[:, 1] + 1e-12)).sum())
        ci = binomtest(covered, len(bounds)).proportion_ci(.95)
        out[source] = {"truth": float(value), "covered": covered, "coverage_95_mc": [ci.low, ci.high],
                       "median_endpoints": np.median(bounds, axis=0).tolist(),
                       "median_width": float(np.median(bounds[:, 1] - bounds[:, 0])),
                       "median_finite_sample_width": float(np.median(old[:, 1] - old[:, 0])),
                       "positive_lower_bound": int((bounds[:, 0] > 1e-12).sum()),
                       "negative_upper_bound": int((bounds[:, 1] < -1e-12).sum())}
    return {"replicates": len(fits), "method_counts": regimes, "guarded_source_decisions": decisions,
            "intervals": out}


def _paired_validation(seed, repeats):
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(2,)))
    grouping, = anchor_state_mappings([[0], [1]], [[0], [0], [1]], left_types=["T"]*2,
                                      right_types=["T"]*3, max_distance=0)
    # These replicates calibrate donor inference at the independently fixed common resolution.
    maps = [StateMapping(grouping.name, grouping.left, grouping.right, grouping.shared_types)]
    rows = []
    for shared_response in (True, False):
        a, b = ((.53, .53) if shared_response else (.27, .78))
        distance = 0.5 * ((np.sqrt(a) - np.sqrt(b))**2 + (np.sqrt(1-a) - np.sqrt(1-b))**2)
        for n in (20, 100):
            fits = []
            for _ in range(repeats):
                cohorts = [_paired_abundance_cohort(s, n, rng, shared_response) for s in ("A", "B")]
                result = compare_donor_populations(*cohorts, mappings=maps, outcomes=OUTCOMES,
                                                   split_repeats=0, seed=int(rng.integers(2**31)))
                fits.append(_decision_record(result))
            rows.append({"paired_donors_per_species": n, "shared_response": shared_response,
                         **_summarize_direct(fits, {"total": distance, "occupancy_minus_molecular": distance})})
    return {"design": "Two anchor-supported groups. X is pooled in A and split in B. "
                      "Each donor has both arms, shares random occupancy and expression effects across arms, "
                      "and supplies 32 to 80 cells per arm with three UMIs each.",
            "results": rows}


def _decision_record(fit):
    return {"simultaneous_intervals": fit["simultaneous_intervals"],
            "occupancy_minus_molecular": fit["occupancy_minus_molecular"],
            "direct_inference": {k: fit["direct_inference"][k] for k in ("status", "intervals", "dominant_source")}}


def _alternative_validation(seed, repeats):
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
    oracle = compare_donor_populations(*[_alternative_cohort(s, 2) for s in ("A", "B")],
                                       outcomes=OUTCOMES, confidence=None)
    truth = {k: endpoints[0] for k, endpoints in oracle["mapping_bounds"].items()}
    rows = []
    for n in (20, 100, 500):
        covered = rare_missing = 0
        decision_reports = []
        widths = {k: [] for k in SOURCES}
        rejected_zero = dict.fromkeys(SOURCES, 0)
        for _ in range(repeats):
            cohorts = [_alternative_cohort(s, n, rng) for s in ("A", "B")]
            fit = compare_donor_populations(*cohorts, outcomes=OUTCOMES, confidence=.95, split_repeats=0)
            decision_reports.append(_decision_record(fit))
            bands = fit["simultaneous_intervals"]
            covered += all(low - 1e-12 <= truth[k] <= high + 1e-12 for k, (low, high) in bands.items())
            rare_missing += any(np.any(c.joint[:, 2].sum(axis=1).reshape(2, n).sum(axis=1) == 0) for c in cohorts)
            for k in SOURCES:
                low, high = bands[k]
                widths[k].append(high - low)
                rejected_zero[k] += int(low > 1e-12)
        ci = binomtest(covered, repeats).proportion_ci(.95)
        rows.append({"donors_per_species_arm": n, "replicates": repeats,
                     "rare_state_undetected_in_at_least_one_arm": rare_missing,
                     "simultaneous_coverage_count": covered, "simultaneous_coverage": covered / repeats,
                     "coverage_binomial_95_interval": [ci.low, ci.high],
                     "median_interval_width": {k: float(np.median(x)) for k, x in widths.items()},
                     "lower_bound_above_zero_count": rejected_zero,
                     "power_to_exclude_zero": {k: count / repeats for k, count in rejected_zero.items()},
                     "direct_comparison": _summarize_direct(decision_reports, {
                         "occupancy_minus_molecular": truth["occupancy"] - truth["molecular"], "total": truth["total"]})})
    return {"design": {"strata": 1, "rare_state_probability": RARE_MASS,
                       "resting_fraction_among_common_states_A0_A1_B0_B1": COMMON_FRACTIONS.tolist(),
                       "gene_probabilities_by_arm_and_state": ALTERNATIVE_MEANS.tolist(),
                       "donor_uniform_half_width_common_fraction": .08,
                       "donor_uniform_half_width_gene_probability": .05,
                       "uniform_cell_yield_A": [10, 35], "uniform_cell_yield_B": [22, 65],
                       "uniform_UMI_depth_A": [3, 10], "uniform_UMI_depth_B": [8, 24],
                       "target_molecular_depth": 3, "states": 3},
            "truth": truth, "donor_counts": rows}


def validate(seed=92026, repeats=128, splits=8, alternative_repeats=48):
    if min(repeats, alternative_repeats) < 2 or splits < 1:
        raise ValueError("At least two replicates and one donor split are required.")
    rng = np.random.default_rng(seed)
    samples = {key: {k: [] for k in SOURCES} for key in ("unadjusted_plugin", "adjusted_plugin", "adjusted_split")}
    covered, width, orderings = 0, [], 0
    for _ in range(repeats):
        cohorts = [_sample(species, rng) for species in ("A", "B")]
        raw = _fit(cohorts, standardize=False)
        adjusted = _fit(cohorts, confidence=.95, split_repeats=splits, seed=int(rng.integers(2**31)))
        split = adjusted["mappings"]["annotated"]["inference"]["bias_reduced_energies"]
        for method, estimate in (("unadjusted_plugin", _point(raw)), ("adjusted_plugin", _point(adjusted)),
                                 ("adjusted_split", split)):
            for source in SOURCES:
                samples[method][source].append(estimate[source])
        bands = adjusted["simultaneous_intervals"]
        covered += int(all(low <= 0 <= high for low, high in bands.values()))
        width.append(bands["total"][1] - bands["total"][0])
        orderings += bool(adjusted["supported_orderings"])
    interval = binomtest(covered, repeats).proportion_ci(.95)
    return {
        "seed": seed, "replicates": repeats, "split_repeats": splits, "target_age_weights": [0.5, 0.5],
        "design": {"independent_donors_per_species_arm": 16, "young_old_A": [12, 4], "young_old_B": [4, 12],
                   "uniform_cell_yield_A": [12, 48], "uniform_cell_yield_B": [32, 100],
                   "uniform_UMI_depth_A": [3, 12], "uniform_UMI_depth_B": [8, 28],
                   "target_molecular_depth": 3, "molecular_genes": 1, "states": 2},
        "additive_decomposition": _additive_decomposition_example(),
        "transcript_resolution_decomposition": _transcript_resolution_example(),
        "oracle_examples": _oracles(),
        "partial_support_example": _partial_support_example(),
        "bundled_example": _shipped_example(),
        "unequal_annotation_resolution": _annotation_resolution_example(),
        "eight_subtype_allocation": _eight_subtype_example(),
        "dominance_across_refinements": _dominance_across_refinements(),
        "exceptional_donor_profile": _exceptional_donor_example(seed, repeats),
        "shallow_library_extension": _shallow_library_examples(),
        "molecular_depth_selection": _eligibility_example(),
        "pure_mean_shift_at_common_resolution": _pure_mean_shift(seed),
        "paired_common_resolution": _paired_validation(seed, alternative_repeats),
        "age_modified_equality_monte_carlo": {
            "standardized_truth": {k: 0 for k in SOURCES},
            "energies": {key: {k: _mean_mcse(x) for k, x in row.items()} for key, row in samples.items()},
            "joint_energy_coverage_count": covered, "joint_energy_coverage": covered / repeats,
            "coverage_binomial_95_interval": [float(interval.low), float(interval.high)],
            "mean_total_energy_interval_width": float(np.mean(width)), "replicates_with_supported_ordering": orderings,
        },
        "nonzero_monte_carlo": _alternative_validation(seed, alternative_repeats),
        "limitations": [
            "The age-mix and rare-state simulations use unpaired donors. A separate common-resolution simulation pairs observations within each species. All simulated molecular panels have one gene.",
            "Coverage and exclusion of zero describe these prespecified simulation designs. Exact binomial intervals quantify Monte Carlo uncertainty in coverage.",
            "Signed split products reduce self-product noise. Nonlinear finite-sample bias can remain.",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=92026)
    parser.add_argument("--repeats", type=int, default=128)
    parser.add_argument("--splits", type=int, default=8)
    parser.add_argument("--alternative-repeats", type=int, default=48)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    from scdecode.cli import json_compatible
    result = validate(args.seed, args.repeats, args.splits, args.alternative_repeats)
    output = json.dumps(json_compatible(result), indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(output)
    else:
        print(output, end="")
