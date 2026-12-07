"""Direct inference on joint response vectors, including paired and sparse support."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from scdecode.correspondence import StateMapping
from scdecode.population import DonorPopulation, compare_donor_populations
from scdecode.population_decision import _largest_gap, _mass_upper


def _cohort(species, n, rng, *, scenario='null', paired=False, missing=False):
    states = (('type', 'one'), ('type', 'two'), ('type', 'rare'))
    g = np.repeat([0, 1], n)
    ids = np.tile(np.arange(n), 2) if paired else np.arange(2*n)
    obs = pd.DataFrame({'donor_id': ids, 'condition': g})
    # Shared repeated-donor fluctuations largely cancel when the paired labels
    # are retained. Small independent measurement error leaves positive variance.
    baseline = np.tile(rng.uniform(-.18, .18, n), 2)
    occupancy = .5 + baseline + rng.uniform(-.012, .012, 2*n)
    gene = .5 + .5 * baseline + rng.uniform(-.02, .02, 2*n)
    shift = (1 if species == 'A' else -1) * (g - .5)
    if scenario == 'occupancy':
        occupancy += .53 * shift
    if scenario == 'molecular':
        gene += .74 * shift
    mass = np.column_stack((occupancy, 1-occupancy, np.zeros(2*n)))
    joint = mass[:, :, None] * np.column_stack((gene, 1-gene))[:, None, :]
    if missing:
        return DonorPopulation(species, obs, states, .90 * joint, missing_mass=.10 * mass)
    return DonorPopulation(species, obs, states, joint)


def test_trust_region_bounds_all_perturbations_and_couples_the_two_energies():
    rng = np.random.default_rng(12)
    a, b, r, ra, rb = .32, .48, .10, .09, .085
    upper = _largest_gap(a, b, r, ra, rb)
    angles = np.linspace(0., np.pi/2, 8001)
    x = np.minimum(ra, r*np.cos(angles)); y = np.minimum(rb, r*np.sin(angles))
    np.testing.assert_allclose(upper, np.max((a+x)**2 - (b-y)**2), atol=1e-8)
    assert upper < (a+ra)**2 - (b-rb)**2
    for _ in range(10):
        a, b, r, ra, rb = rng.random(5)
        extremum = _largest_gap(a, b, r, ra, rb)
        x = np.minimum(ra, r*np.cos(angles)); y = np.minimum(np.minimum(rb, b), r*np.sin(angles))
        assert abs(extremum - np.max((a+x)**2 - (b-y)**2)) < 1e-4
    # Pool four independent arms of equal size for an all-undetected group.
    assert _mass_upper(0., 1/80, np.log(20)) == pytest.approx(1-.05**(1/80))


@pytest.mark.parametrize('scenario,dominant', [('occupancy', 'occupancy'), ('molecular', 'molecular'), ('null', None)])
def test_direct_gap_keeps_equality_and_detects_both_orderings_with_an_unseen_state(scenario, dominant):
    rng = np.random.default_rng(2678)
    cohorts = [_cohort(s, 96, rng, scenario=scenario, paired=True) for s in ('A', 'B')]
    result = compare_donor_populations(*cohorts, split_repeats=0)
    direct = result['direct_inference']
    assert direct['status'] == 'asymptotic_with_mass_bounds'
    assert direct['nominal_dominant_source'] == dominant
    assert direct['dominant_source'] in (None, dominant)
    assert direct['unique_donor_clusters'] == 192
    assert direct['scale_pilot_draws'] == 64 and direct['multiplier_draws'] == 499
    assert direct['mappings']['annotated']['unresolved_mass_upper'] > 0
    assert np.ptp(direct['intervals']['occupancy_minus_molecular']) < .25
    assert np.ptp(direct['intervals']['total']) < .17
    if dominant is None:
        assert direct['intervals']['total'][0] == pytest.approx(0)
    assert result['occupancy_minus_molecular']['direct_interval'] == direct['intervals']['occupancy_minus_molecular']


def test_joint_multiplier_keeps_pair_and_mapping_witnesses():
    rng = np.random.default_rng(2678)
    xs = [_cohort(s, 64, rng, paired=True, scenario='occupancy') for s in ('A', 'B')]
    # A frozen empty cell dictionary slot has no incidence uncertainty. This
    # isolates the effect of pairing on covariance of the regular fractions.
    xs = [replace(x, bookkeeping_states=(x.states[-1],)) for x in xs]
    identical = [StateMapping(name, np.eye(3), np.eye(3), ('type',)*3) for name in ('first', 'second')]
    paired = compare_donor_populations(*xs, split_repeats=0, mappings=identical)['direct_inference']
    independent = [replace(x, obs=x.obs.assign(donor_id=np.arange(len(x.obs)))) for x in xs]
    unpaired = compare_donor_populations(*independent, split_repeats=0, mappings=identical)['direct_inference']
    assert np.ptp(paired['intervals']['occupancy']) < np.ptp(unpaired['intervals']['occupancy'])
    assert paired['mapping_witnesses']['total'] == {'lower': ['first', 'second'], 'upper': ['first', 'second']}
    assert paired['mappings']['first']['intervals'] == paired['mappings']['second']['intervals']


def test_arbitrary_unmeasured_completion_and_small_design_fallback():
    rng = np.random.default_rng(10)
    cohorts = [_cohort(s, 64, rng, missing=True, scenario='molecular') for s in ('A', 'B')]
    result = compare_donor_populations(*cohorts, split_repeats=0)
    direct = result['direct_inference']
    assert direct['mappings']['annotated']['missing_molecular_penalty_upper'] >= .10
    for key in ('total', 'molecular'):
        lo, hi = direct['intervals'][key]
        ground = result['mapping_bounds'][key]
        assert lo <= ground[0] <= ground[1] <= hi
    rare = compare_donor_populations(*[_cohort(s, 6, rng) for s in ('A', 'B')], split_repeats=0)
    extreme = compare_donor_populations(*cohorts, split_repeats=0, confidence=.9999)
    for report in (rare, extreme):
        d = report['direct_inference']
        assert d['coverage'] == 'finite_sample' and d['multiplier_draws'] == d['scale_pilot_draws'] == 0
        assert d['intervals']['total'] == report['simultaneous_intervals']['total']


def test_exceptional_donor_inside_observed_states_reverses_nominal_sign():
    from scdecode.donor_sensitivity import _attained_gap
    n = 8
    g = np.repeat([0, 1], n)
    obs = pd.DataFrame({'donor_id': np.arange(2*n), 'condition': g})
    typical, extreme, prevalence = .001, .98, .2
    transported = typical + .5 * prevalence * (extreme-typical)
    occupancy = 1-np.sqrt(typical*transported)-np.sqrt((1-typical)*(1-transported))
    h = (occupancy-.0092)/(1-occupancy)
    gene = (1+np.sqrt(1-(1-h)**2))/2
    cohorts = []
    for j, label in enumerate(('A','B')):
        p = typical*(1+.08*np.tile([-1,-1,1,1],4))
        f = np.where(g != j,gene,1-gene) + .002*np.tile([-1,1],8)
        joint = np.column_stack((p,1-p))[:,:,None] * np.column_stack((f,1-f))[:,None,:]
        cohorts.append(DonorPopulation(label,obs,(('T','weak'),('T','major')),joint))
    decision = compare_donor_populations(*cohorts,split_repeats=0)['direct_inference']
    assert decision['nominal_dominant_source'] == 'molecular'
    assert decision['dominant_source'] is None
    assert decision['guarded_decision']['finite_sample_interval'][1] > .0092
    s = decision['rare_donor_sensitivity']
    assert s['status'] == 'reversal_exhibited' and s['gap_outer_interval'][1] >= .0092
    assert len(s['patterns']) == 4 and (1-prevalence)**8 == pytest.approx(.16777216)
    pattern = s['patterns'][0]
    assert pattern['pointwise_prevalence_upper'] == pytest.approx(1-.05**(1/8))
    witness = s['reversal_witness']
    breakdown = s['breakdown_prevalence']
    assert 0 < breakdown['sign_certified_through'] < breakdown['feasible_reversal_at']
    assert breakdown['feasible_reversal_at'] == witness['prevalence']
    assert 0 < witness['prevalence'] < .20 and witness['all_ordinary_probability'] >= .05
    arms = [p.joint[g==arm].mean(axis=0) for p in cohorts for arm in (0,1)]
    for record in witness['profiles']:
        pattern = s['patterns'][record['pattern']]
        h = 2*int(pattern['species']=='B') + record['condition']
        eps = record['prevalence']
        q = np.asarray(record['joint_native'])
        assert q.min() >= 0 and q.sum() == pytest.approx(1.)
        arms[h] = (1-eps)*arms[h] + eps*q
    assert _attained_gap(arms) == pytest.approx(witness['gap']) and witness['gap'] > 0


def test_joint_contamination_budget_and_paired_trajectory_enclosure():
    from scdecode.donor_sensitivity import _attained_gap
    n = 14
    rng = np.random.default_rng(209)
    cohorts = [_cohort(s,n,rng,paired=True) for s in ('A','B')]
    sensitivity = compare_donor_populations(*cohorts,split_repeats=0)['direct_inference']['rare_donor_sensitivity']
    assert [p['donors'] for p in sensitivity['patterns']] == [n,n]
    assert all(p['strata_and_conditions'] == [[0,0],[0,1]] for p in sensitivity['patterns'])
    lo, hi = sensitivity['gap_outer_interval']
    for budget in rng.dirichlet(np.ones(2),size=60):
        # Spend the entire joint no-detection budget. Both arms of a paired
        # donor trajectory share its prevalence and can have different laws.
        eps = 1-np.exp(np.log(.05)*budget/n)
        arms = []
        for c,e in zip(cohorts,eps):
            for g in (0,1):
                ordinary = c.joint[c.obs.condition==g].mean(axis=0)
                q = rng.dirichlet(np.ones(ordinary.size)).reshape(ordinary.shape)
                arms.append((1-e)*ordinary+e*q)
        assert lo <= _attained_gap(arms) <= hi


def test_strong_occupancy_signal_can_earn_a_guarded_finite_sample_decision():
    n = 800
    rng = np.random.default_rng(705)
    g = np.repeat([0,1],n)
    obs = pd.DataFrame({'donor_id':np.arange(2*n),'condition':g})
    cohorts = []
    for side,s in enumerate(('A','B')):
        p = np.where(g == side, .05, .95) + rng.uniform(-.018,.018,2*n)
        f = .5 + rng.uniform(-.06,.06,2*n)
        joint = np.column_stack((p,1-p))[:,:,None] * np.column_stack((f,1-f))[:,None,:]
        cohorts.append(DonorPopulation(s,obs,(('T','x'),('T','y')),joint))
    output = compare_donor_populations(*cohorts,split_repeats=0)['direct_inference']
    assert output['dominant_source'] == output['nominal_dominant_source'] == 'occupancy'
    assert output['guarded_decision']['finite_sample_interval'][0] > 0
    assert output['rare_donor_sensitivity']['status'] == 'sign_preserved_over_model'
