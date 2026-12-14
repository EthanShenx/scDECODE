# Analysis

Use `scdecode` to compare disease responses in two species. Run the examples
in order from the directory containing `examples/demo/` in the
[quick start](../quick-start.md) download or repository. For an analysis
with figures, open the [Python notebook](../python.ipynb).

## Prepare the inputs

```python
import scdecode as scd

inputs = scd.prepare_cross_species_inputs("examples/demo/config.json")
print(inputs.qc.groupby(["species", "condition"])["retained_cells"].sum())
states = scd.use_annotated_cell_states(inputs)
donors = scd.summarize_donor_state_profiles(inputs, states)
```

`prepare_cross_species_inputs(first, second=None, orthologs=None, **analysis)`
returns `CrossSpeciesInputs`. Pass a configuration path or two AnnData objects
and an ortholog DataFrame. With a path, analysis keywords override the JSON
settings. The `qc` table gives input, retained and excluded cell counts by
species, condition and donor. A cell needs positive total counts across the
reserved normalization genes.

| Parameter | What to supply for AnnData inputs |
| --- | --- |
| `species` | Two labels in input order. Each must match a column in the registry alongside `ortholog_id`. The default is `("human", "mouse")`. |
| `molecular_genes`, `normalization_genes` | Two nonempty, disjoint lists of ortholog IDs. Use `modules` to group molecular genes for dependence estimates. |
| `layer` | Name of the count layer in both objects. The default reads `.X`. |
| `state_column`, `state_levels` | The annotation column defaults to `state`. The optional mapping lists the shared states for each cell type. |
| `study`, `covariates` | Columns in `.obs` for adjustment. The default uses `study` and no other covariates. Pass `study=None` to disable study adjustment. |

Keep caller-owned backed files open through the last step that reads counts.
Use `scd.run_anndata(first, second, orthologs, **analysis)` to fit directly
from the two objects. Its `AnnDataResult` exposes `.fit`, `.summaries`, `.qc`
and `.cell_obs`. The default balanced result is `.fit.primary`.

## Choose a state assignment

`use_annotated_cell_states(inputs)` returns `AssignedCellStates` with a shared
`.schema` and per-species `.cell_obs` tables. To learn states, prepare inputs
with separate `anchor_genes` and reserve whole `(species, donor_id)` pairs
using `split_discovery_and_estimation_donors(inputs, discovery_units)`.
Pass the returned inputs to `fit_cell_state_dictionary(inputs)`, then call
`assign_cell_states(inputs, dictionary)`. The remaining donors estimate the
contrast using the support, controls and metric learned from discovery donors.

`summarize_donor_state_profiles(inputs, states)` returns `DonorStateProfiles`.
Its `.summaries.obs` indexes donor and condition rows. Use
`.summaries.counts` to check how many cells support each state. Pass the
same prepared inputs you used for state assignment.

## Compare responses

```python
profiles = scd.estimate_adjusted_condition_profiles(donors)
metric = scd.fit_control_metric(donors, profiles)
responses = scd.compute_species_disease_responses(profiles)
reference = scd.build_shared_control_reference(profiles, weight=0.5)
transported = scd.transport_disease_responses(responses, reference)
balanced = scd.decompose_response_discordance(transported, metric)
point = balanced.decomposition
print(round(point.energy, 3), point.signed_contributions)
```

Inspect `profiles.support` before interpreting the adjusted arm estimates.
`responses.by_species` holds each species’ change from control to disease.
The reference weight belongs to the first species. Use the same `profiles`
object for both the responses and the reference. Check
`transported.projection_changes` for adjustments needed to keep probabilities
valid.

`decompose_response_discordance` returns a `StepwiseDecomposition`. On the
demo, the five signed contributions sum to **16.924** after rounding. The
mean expression term is about **−0.392**, so it offsets some of the difference
between species.

## Check sensitivity and uncertainty

```python
comparison = scd.evaluate_reference_sensitivity(balanced)
for weight, result in comparison.fit.reference_results.items():
    print(weight, round(result.energy, 3))

uncertainty = scd.bootstrap_donor_uncertainty(donors, comparison)
print(uncertainty.status, uncertainty.successful_draws)
```

Pass `weights=(0.0, 0.5, 1.0)` to evaluate only the endpoints and the balanced
reference. The bootstrap requires weight `0.5` and the original donor
summaries. Override the configured draw count and seed with `iterations=`
and `seed=`. Check `.status` before reporting `.p_value` or `.confidence`.
The demo reports `interior` and 99 successful draws. Insufficient donor
support or a boundary estimate can leave the test unavailable.

## Evaluate a gene panel

```python
genes = ("response_1", "response_2")
coverage = scd.evaluate_gene_panel_coverage(comparison, genes)
print(coverage.overall.molecular_fraction)
solution = scd.select_minimum_gene_panel(comparison, {"overall": 0.8})
print(solution.status, solution.genes)
```

The two response genes retain **18.5%** of the demo’s molecular energy.
The solver needs four of the six molecular genes to meet the 80% target.
Check the solver status before describing a panel as minimal.

`attribute_discordance_to_genes(comparison)` splits the energy of an edge
equally between its two genes in `.gene_energy`. A panel retains the edge
only when it includes **both** genes. The molecular fraction excludes
structural occupancy from the denominator. Use `.overall.full_fraction` for
the fraction of total discordance.

Continue to [plotting](plotting.md) or [save a checkpoint](export.md).
