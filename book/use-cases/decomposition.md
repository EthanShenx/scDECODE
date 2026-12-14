# Decompose a response

The [quick start](../quick-start.md) showed a larger change in epithelial
fraction in Species A. How much does that shift contribute once we also
account for cell states and expression? Continue in the same Python session
with `scd` and `donors`.

## Use a common baseline

Estimate each disease response against its own controls. Then apply both
responses to a shared reference. A weight of `0.5` gives the two species
equal influence over this baseline.

```python
profiles = scd.estimate_adjusted_condition_profiles(donors)
print(profiles.support)
metric = scd.fit_control_metric(donors, profiles)
responses = scd.compute_species_disease_responses(profiles)
reference = scd.build_shared_control_reference(profiles, weight=0.5)
transported = scd.transport_disease_responses(responses, reference)
balanced = scd.decompose_response_discordance(transported, metric)
result = balanced.decomposition
print(round(result.energy, 3), result.signed_contributions)
```

The demo has 16 donors in each arm for the four resolved states. The
unresolved cells contribute to the estimated proportions, but have no
within-state molecular estimates.

## Read the five contributions

```python
fig = scd.pl.plot_source_contribution_waterfall(balanced)
fig.savefig("waterfall.svg", bbox_inches="tight")
```

![The first two steps rise above the final total, the mean step falls slightly, and the two remaining steps bring squared discordance to 16.924.](../images/demo-waterfall.png)

| Source | What changes between disease and control? | Signed contribution |
| --- | --- | ---: |
| Cell-type composition | The fraction of captured cells in each type | +10.427 |
| State occupancy | The fractions of states within a type | +6.732 |
| Mean expression | Average expression within a state | −0.392 |
| Marginal variability | Spread of each gene's expression within a state | +0.131 |
| Within-state dependence | Correlations between genes in a module | +0.026 |

The total is **16.924**. The negative mean term means that the expression
shift partly offsets the overall difference. It does not imply that every
gene is downregulated. To inspect the direction for a specific gene, use
the [response concordance plot](../api/plotting.md).

## Change the reference

```python
comparison = scd.evaluate_reference_sensitivity(balanced)
for weight, point in comparison.fit.reference_results.items():
    print(weight, round(point.energy, 3), round(point.signed_contributions["mean"], 3))
```

Across the five weights the total ranges from 16.821 to 17.497, and the mean
term stays negative. The weight controls the share of Species A in the
reference. Keeping the metric fixed lets you isolate the effect of that choice.

## Test a two-gene panel

```python
panel = scd.evaluate_gene_panel_coverage(comparison, ["response_1", "response_2"])
print(f"{panel.overall.molecular_fraction:.1%}")
```

The two genes retain **18.5%** of molecular discordance. Even a gene with a
clear response can miss changes elsewhere in the profile. See [gene panel
validation](../benchmark/panels.md) for an example where coverage and
prediction lead to different choices.
