# Analyze a cross-species comparison

The [bundled configuration](../examples/demo/config.json) runs a complete
synthetic comparison with a declared gene universe, fixed cell states,
and 99 donor bootstrap draws. The notebook uses this example and collects
the settings for your own H5AD inputs in one cell.
[H5AD-to-figures notebook](../tutorials/getting-started.ipynb)

## Prepare comparable inputs

1. Create one AnnData `.h5ad` per species. Store counts in `.X` or set
   `analysis.layer` to the count layer. Each `.var_names` must contain
   unique feature identifiers matching the ortholog table. All retained
   cells need finite, nonnegative values and a positive total across the
   reserved normalization genes. The fit reports cells excluded at
   zero reserved depth.
2. Include a stable `donor_id` identifying each independent unit across its
   specimens. Use integer `condition` values of 0 for control and 1 for
   disease, and supply comparable `cell_type` annotations. Use the same
   donor ID for paired control and disease observations within a species.
   Technical replicates from the same donor and arm share an ID. When
   conditioning on a study or covariate, values must be consistent within
   each donor and arm. Use an independently observed pool as the unit when
   individual animal measurements are unavailable.
3. Supply a versioned ortholog TSV with `ortholog_id` and a column named
   for each configured species. Choose unique identifiers in all three
   columns and map the same one-to-one ortholog universe in both species.
   List analysis gene roles using `ortholog_id` values. Record the map
   release and the annotation, capture and control-matching decisions with
   the analysis.
4. For fixed states, include a `state` column or declare its name with
   `state_column`. Supply shared levels by cell type with `state_levels`
   to make the allowed states explicit. For learned states, reserve
   `anchor_genes`, use `learn_states: true`, and declare
   `discovery_units` as a list of `[species, donor_id]` pairs. With a
   discovery split, entire donors stay together and discovery controls
   determine the reference and metric used on the estimation split.

## Configure the estimator

The JSON top level contains two ordered `species` labels, a `datasets`
mapping from those labels to file paths, the `orthologs` path, and the
`analysis` object. Paths resolve relative to the JSON file. An optional
`comparison` label appears in figures. Use `bootstrap_draws` and
`bootstrap_seed` to save an analysis protocol in the configuration.
The defaults are 199 draws and seed 42.

| `analysis` option | What it controls |
|---|---|
| `molecular_genes`, `normalization_genes` | Required nonempty disjoint gene lists. The reserved normalization genes set cell-specific scaling. Keep them separate from molecular coordinates and optional anchors. |
| `modules` | Disjoint groups of up to 32 molecular genes. Within-module edges define the dependence component when modules are supplied. |
| `study`, `covariates` | The default study column is `study`. Use JSON `null` for `study` if study adjustment is inapplicable, and list eligible covariate columns explicitly. A confounded contrast can be unsupported even with many cells. |
| `min_donors` | Minimum biological units per arm for estimation, default 3. Formal inference has additional support and calibration criteria. |
| `normalization_depth` | Target for reserved-gene scaling before `log1p`, default 1,000. |
| `summary_options` | Donor-state summary settings. Defaults are `min_cells: 12`, `shrinkage: 0.1`, `sd_floor: 0.001`, and `chunk_size: 4096`. |
| `state_options` | Settings for learned states. The default `support_quantile` is 0.975 and `novelty_quantile` is the larger of 0.99 and `support_quantile`. Keep these settings fixed for estimation after setting them on discovery data. |
| `fit_options.transport` | Probability transport scale. Use `absolute` (default) or `logratio` for sensitivity among supported interior states. |
| `fit_options.references` | Mixture weights for the first species' control baseline, default `[0, 0.25, 0.5, 0.75, 1]`. Keep 0.5 when reporting balanced-reference inference. |
| `fit_options.metric_options` | `scale_floor` defaults to 0.1. `family_weights` can override relative weights for occupancy, mean, variability, and dependence. `edge_mask` is a Boolean list in schema edge order. Freeze the metric when comparing references, panels, or cohorts. |

[Estimator definition, support and calibration](methods.md)

## Fit and visualize

```bash
scdecode fit examples/demo/config.json --output results/demo/fit.json
scdecode plot --results results/demo/fit.json --type source-waterfall --format pdf --format svg
scdecode plot --results results/demo/fit.json --all --format svg
```

Set `bootstrap_draws` and `bootstrap_seed` in the JSON configuration.
In the notebook, set `BOOTSTRAP_DRAWS = 0` for point estimates.
The fit checks retained cells, estimation support, and design. Use
`scdecode audit --help` for the atlas cohort manifest checker and
`scdecode null-benchmark --help` for the mean-only calibration experiment.

| Output | How to use it |
|---|---|
| `fit.json` | Read the species order, design, support, fitted metric, and balanced-reference inference. `references` gives the energy, signed source terms, interactions, and projection diagnostics at each reference. Input filenames and SHA-256 hashes identify the files used. QC includes donor IDs, so review the result before sharing it. |
| `fit.plot-data.json` | Detailed plotting coordinates. Keep the bundle alongside the fit or pass it to the renderer directly. |
| `figures-python/index.html` | Figure gallery. The figure manifest lists rendered and skipped plot types. Each rendered figure includes a data snapshot and rendering configuration. Select `--backend r` to render into `figures-r`. |

The two reporter plots need independent held-out measurements
from the panel-validation experiment. When those measurements
are unavailable, `plot --all` records the skipped panels.
[Figure catalog and output schema](visualization.md)

## Run the calculations in Python

Start from the same JSON configuration used by the CLI. Alternatively, pass
two AnnData objects, the ortholog DataFrame, and the analysis keywords to
`prepare_cross_species_inputs()`. With a configuration path, the count-reading
steps open and close the backed files themselves. With caller-owned backed
AnnData, keep the files open through the last step that reads cell counts.

```python
import scdecode as scd

inputs = scd.prepare_cross_species_inputs("examples/demo/config.json")
print(inputs.qc)
states = scd.use_annotated_cell_states(inputs)
donors = scd.summarize_donor_state_profiles(inputs, states)
composition = scd.summarize_cell_type_composition(donors)
scd.pl.plot_cell_type_composition(composition, view="donor")
```

For learned states, supply reserved anchor genes and discovery donors.
If the configuration already declares the split, start with
`fit_cell_state_dictionary(inputs)`. To specify the split interactively, pass
the complete list of discovery units as `(species, donor_id)` pairs.

```python
# Alternative to use_annotated_cell_states(), for an analysis with anchors.
inputs = scd.split_discovery_and_estimation_donors(inputs, discovery_units)
dictionary = scd.fit_cell_state_dictionary(inputs)
states = scd.assign_cell_states(inputs, dictionary)
donors = scd.summarize_donor_state_profiles(inputs, states)
```

Continue from either set of donor summaries. A discovery split automatically
freezes molecular support, reference controls, and metric scales on discovery
donors for use on the estimation donors.

```python
profiles = scd.estimate_adjusted_condition_profiles(donors)
print(profiles.support)
metric = scd.fit_control_metric(donors, profiles)
responses = scd.compute_species_disease_responses(profiles)
reference = scd.build_shared_control_reference(profiles, weight=0.5)
transported = scd.transport_disease_responses(responses, reference)
balanced = scd.decompose_response_discordance(transported, metric)
print(balanced.decomposition.energy, balanced.decomposition.signed_contributions)
scd.pl.plot_source_contribution_waterfall(balanced)

# Evaluate the configured reference grid and run the same inference as the CLI.
comparison = scd.evaluate_reference_sensitivity(balanced)
uncertainty = scd.bootstrap_donor_uncertainty(donors, comparison)
print(uncertainty.status)
scd.pl.plot_source_contribution_forest(comparison, uncertainty=uncertainty)
```

The weight belongs to the first configured species. To explore a new grid,
pass `weights=(0.1, 0.5, 0.9)` to `evaluate_reference_sensitivity()`.
Each entry in `comparison.fit.reference_results` holds the vectors, energies,
signed contributions, and interactions for that weight. Bootstrap inference
uses the estimation donors, the balanced reference, and the configuration's draw
count and seed. Set `iterations=` or `seed=` to override those values.

### Resume from a checkpoint

```python
scd.save_checkpoint(donors, "results/demo/donors.h5")
scd.save_checkpoint(comparison, "results/demo/comparison.h5")

# In a new session, either checkpoint can be loaded independently.
donors = scd.load_checkpoint("results/demo/donors.h5")
comparison = scd.load_checkpoint("results/demo/comparison.h5")
figure = scd.pl.plot_source_contribution_waterfall(comparison)
```

The HDF5 donor checkpoint stores summary arrays, donor metadata, design
settings, and discovery summaries when present. It can support a new adjustment
using covariates recorded in those summaries. The comparison checkpoint stores
the adjusted profiles, frozen metric, design, and all evaluated decompositions.
Use the donor checkpoint from the same analysis to resume bootstrap inference. Keep the original cell inputs to
change state assignments or compute a new cell embedding. The CLI's existing
fit JSON and plot-data JSON remain readable by the figure functions.

### Gene panels, embeddings, and reporters

| Function | Input and result |
|---|---|
| `compute_cell_state_embedding(states)` | Projects retained cells onto donor-balanced control PCA axes. Pass the coordinate table to `scd.pl.plot_cell_state_embedding()`. |
| `attribute_discordance_to_genes(comparison)` | Returns gene energies and signed source contributions, plus plotting tables for attribution and network figures. |
| `evaluate_gene_panel_coverage(comparison, genes)` | Measures direct coverage by ortholog ID, counting an edge when both genes belong to the panel. |
| `select_minimum_gene_panel(comparison, {"overall": 0.8})` | Returns the solver status, selected gene IDs, and achieved coverage at the requested threshold. |
| `compute_gene_panel_frontier(comparison, sizes=[1, 2, 4])` | Returns one panel solution per size budget. |
| `assess_gene_panel_stability(refits, {"overall": 0.8})` | Compares panel selections across resampled decompositions on the same coordinates. |
| `evaluate_heldout_reporter_reconstruction(discovery, validation, schema, panels, reporter_modules, direct_coverage=coverage)` | Each donor set supplies an independent pair of input and reporter aliquot summaries. Pass a mapping of panel names to gene IDs and matching held-out direct coverage results to obtain both reporter figures. |

## Interpret the comparison

The total measures squared separation between transported disease
responses on the declared feature geometry. The signed source terms
sum to that total. A negative term indicates cancellation with the
overall contrast. Check whether source signs and ranks persist across
references, and use the recorded support for any interval or test.
Unresolved states still contribute captured occupancy where measurable.

Direct gene coverage retains only the coordinates owned by a panel's
genes and edges whose two endpoints are both retained. Reconstruction
measures how well the panel predicts independent reporter measurements
given cell states and occupancy. The two measurements support different
claims. Within-state dependence describes statistical coexpression on
the declared preprocessing scale. [Gene panels, state support and inferential limits](methods.md)
