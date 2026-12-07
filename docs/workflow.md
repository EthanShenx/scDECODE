# Analyze a cross-species comparison

## Compare labelled cell populations

Run the population method on the included raw UMI example with

```bash
scdecode fit examples/demo/population.json --output results/demo/population.json
```

The CLI and `run_anndata` use the population estimator by default. Input file paths are relative to the configuration directory. The Python example compares two annotated AnnData objects using their shared age groups and study-independent subtype annotations. To reproduce the earlier moment-based analysis, set the top-level JSON field `"method": "moment"` or pass `method="moment"` in Python.

```python
import pandas as pd
from scdecode import run_anndata

result = run_anndata(
    human, mouse, orthologs,
    molecular_genes=["gene_A", "gene_B"],
    normalization_genes=["reference_A", "reference_B"],
    state_levels={"Epithelial": ["basal", "secretory"], "Immune": ["myeloid"]},
    covariates=["age_group"],
    target=[{"age_group": "young", "weight": 0.5},
            {"age_group": "old", "weight": 0.5}],
    min_donors=3, depth=3, seed=1729,
)

components = pd.DataFrame(result["decomposition"]["rows"])
print(components[["label", "fitted_bounds", "percent_of_total_bounds", "finite_sample_interval"]])

abundance = pd.DataFrame(result["decomposition"]["cell_type_response"])
print(abundance)
```

For each shared cell type, `control_percent` and `disease_percent` give its share of
captured cells after averaging donors at the declared covariate target. The signed
`change_pp` is disease minus control in percentage points. These changes describe
relative composition within each species. The five H² contributions quantify the
magnitude of the discrepancy between species. When donor inference is available,
`finite_sample_interval_pp` gives a simultaneous interval for the signed change.
An interval extending below and above zero allows either direction.

Supply a raw integer UMI matrix in `.X` or set `layer`. Every estimation cell must carry an independent-unit `donor_id`, binary `condition`, parent `cell_type` and a `state` or `subtype` annotation. Repeated specimens from a donor and arm share an ID. Each donor-arm is one observation. Every cell passing the fixed occupancy rule counts toward its donor's abundance. A library with at least `depth` UMIs across the molecular panel and normalization features supplies a complete readout. Shorter libraries supply the marginal readouts supported by their counts. Inspect the per-donor counts and the per-stratum `shallow_depth_groups` for observed histograms and extension status. A change of panel can widen the molecular bounds for the same captured population.

| Analysis option | Population estimand or output |
|---|---|
| `state_levels`, `native_state_levels` | A shared type-to-state dictionary, or one such dictionary per species, in native row order. Predeclare potentially present biological states, including ones with zero observed cells. Reserve `bookkeeping_states` for coordinates known to be empty by design. |
| `occupancy_qc_column` | Optional Boolean cell metadata field defined independently of the scored panel. The default uses all annotated cells. Set the same QC rule across depths, arms and species. |
| `covariates`, `covariate_breaks` | Match exact common donor strata. With `{"age": [40, 65]}`, target codes 0, 1 and 2 mean age below 40, from 40 through less than 65, and at least 65, respectively. Coarsening assumes comparable responses within the chosen bands. |
| `target`, `min_donors`, `study` | Give positive target weights that sum to one. The default weights supported strata equally. The four arm counts for every attempted stratum appear in `design`. Pass `study` when the study levels are comparable across species. |
| `mappings`, `unmatched_states` | Supply a finite list of named candidate kernels, or keep specified annotated labels private in an otherwise name-matched dictionary. The report retains unmatched mass. |
| `anchor_genes`, `anchor_options`, `discovery_units` | Learn the finest common grouping from independent donors’ conserved anchors. Supply `max_distance` on the relative-frequency scale and, optionally, `tie_tolerance`. Within each common group, examine bounds over finer assignments that may change by arm. `allow_unmatched` also permits private finer labels. |
| `resolution_options` | For an anchor grouping, set `tolerance` in squared Hellinger units, `max_vertices` for occupancy, and `max_nodes` for the joint signed contrast. Inspect the achieved endpoint errors after fitting. |
| `depth`, `max_outcomes` | Fix the maximum readout depth and number of count histograms. Short libraries retain their observed one- and two-transcript information. At depth three a panel of two genes plus pooled normalization features has ten outcomes. |
| `confidence`, `split_repeats`, `cell_draws` | Simultaneous donor confidence level, number of donor splits for signed energy estimation, and number of cell resamples for conditional precision. A zero draw count disables that resampling diagnostic. Setting `confidence=None` in Python requests point estimation without donor inference. |

For an anchor-based analysis, keep whole discovery donors separate from estimation donors in each species. For example, the following fit compares a human parent label with two mouse subtype labels. Supply the reserved donor IDs and the distance cutoff calibrated for your anchor panel. Inspect the report to see which links meet that cutoff.

```python
result = run_anndata(
    human, mouse, orthologs,
    molecular_genes=["gene_A"], normalization_genes=["reference_A"],
    native_state_levels={"human": {"T": ["parent"]}, "mouse": {"T": ["s1", "s2"]}},
    discovery_units=discovery_donor_ids, anchor_genes=["anchor_A", "anchor_B"],
    anchor_options={"max_distance": anchor_distance_cutoff},
)
mapping = result["decomposition"]["by_mapping"]["anchor_common"]
print(pd.DataFrame(mapping["fine_rows"])[["label", "fitted_bounds", "percent_of_total_bounds"]])
```

Fixed correspondence kernels are another option when external evidence supports the numerical assignments. For example, two native dictionaries with two subtypes each could support either name matching or a map in which the first left subtype splits equally. Prespecify these candidates in the `mappings` option.

```python
mappings = [
    {"name": "one_to_one", "shared_types": ["T", "T"],
     "left": [[1, 0], [0, 1]], "right": [[1, 0], [0, 1]]},
    {"name": "partial_split", "shared_types": ["T", "T"],
     "left": [[0.5, 0.5], [0, 0.8]], "right": [[1, 0], [0, 1]]},
]
```

In the second candidate, 20% of the second left subtype stays private. The kernels apply unchanged to all arms and strata. The confidence statement applies to the declared dictionary and candidate family. An independent discovery dictionary supports a private catch-all for unexpected held-out annotations. When estimation cells determine the dictionary, the fit reports `inference_status` and returns descriptive estimates.

Read `decomposition.rows` first. A row contains a point estimate when identified, fitted H² bounds, and percentages of the same total. The finite-sample and direct donor intervals are separate fields. A null percentage means that a positive denominator could not be established for that region. The common-resolution table takes the envelope over candidate mappings after calculating shares within each map.

For count histograms, the three molecular row keys are `molecular_location` (mean expression), `molecular_variability` (dispersion and remaining single-gene shape), and `molecular_dependence` (joint expression beyond additive gene effects). Read `molecular_dispersion` and `molecular_marginal_shape` in the per-state or per-type energies for the two parts of variability. The signed moment contrasts in `transported_moments` identify directions of change. The secondary `decomposition.transcript_resolution_rows` compares the information visible at different assay depths. Historical fit files retain their recorded labels.

For example, `result["decomposition"]["by_mapping"]["annotated"]["by_type"]` gives the cell-type contributions averaged over target strata. `by_state` gives each aligned state's occupancy summand, weighted molecular contribution, and their sum. State names identify the two native labels where correspondence differs. In the bundled example, epithelial states contribute 0.00472 H² of the 0.00708 occupancy total and immune states contribute 0.00236 H².

Anchor fits add `fine_rows` for the admissible fine assignments. These rows report bounds for total, occupancy and molecular discrepancy. Refining a subtype preserves its parent type's contribution and can increase within-type occupancy. The finite-sample type interval therefore carries over, as do lower bounds for occupancy. Each donor confidence family also constrains fine occupancy and expression through its own signed contrast and the fact that total H² is at most one. The field `fine_donor_coverage` gives the coverage regime. For an example of a single joint allocation, open `endpoint_decompositions` for the chosen objective. Its component values add to its total.

For each anchor graph, open `resolution_analysis["anchor_common"].resolution_optimization`. Under `objectives`, `attained_range` comes from feasible whole allocations and `certified_range` encloses the global extrema. `endpoint_optimality_gap` gives their differences. The allocations, empty-state conditional laws and shallow-depth allocations are recorded by stratum and graph component. Raising `max_nodes` or `max_vertices` can close a numerical gap. Additional donors can narrow sampling uncertainty. An incompatible shallow law is flagged, and its measured low-depth comparison remains available in the stratum's `observed_depth_molecular_bounds`.

For donor uncertainty at common resolution, read `direct_inference.intervals.occupancy_minus_molecular` and `direct_inference.coverage`. Its nominal sign is in `nominal_dominant_source`. Use `dominant_source` for the guarded decision. It requires agreement with the distribution-free donor interval and the rare-profile sensitivity envelope across mappings. In `rare_donor_sensitivity`, inspect `patterns` for the independent counts and compatible prevalences, and `reversal_witness` for an exceptional profile that reverses the fitted sign when one was constructed. The sensitivity envelope holds the ordinary empirical profiles fixed. `guarded_decision.finite_sample_interval` supplies the sampling guarantee.

Within each map, `transported_moments` in each stratum gives the endpoint moments and their signed differences. The `conditional_cell_precision` field reports cell-resampling standard errors with donors held fixed. Undefined correlations and standard errors appear as JSON null. [Estimands and validation](methods.md) · [Complete runnable configuration](../examples/demo/population.json)

For short libraries, `inference.observed_shallow_depths.implied_deep_contrast` reports the common-resolution deep contrast bound obtained under exchangeable thinning. It identifies which measured depths entered the calculation. Its finite-sample coverage comes from the simultaneous low-depth family. The main guarded decision permits arbitrary completion of the missing deep readout.

## Reproduce the five-source moment fit

The [bundled configuration](../examples/demo/config.json) runs a complete
synthetic comparison with a declared gene universe, fixed cell subtypes,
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
4. For fixed subtypes, include a `subtype` column or use the existing `state` column.
   If both exist, the default reads `state`. Set `state_column` to choose a specific column. Supply shared levels by cell type with `state_levels`
   to make the allowed subtypes explicit. For learned subtypes, reserve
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
| `summary_options` | Donor-subtype summary settings. Defaults are `min_cells: 12`, `shrinkage: 0.1`, `sd_floor: 0.001`, and `chunk_size: 4096`. |
| `state_options` | Settings for learned subtypes. The default `support_quantile` is 0.975 and `novelty_quantile` is the larger of 0.99 and `support_quantile`. Keep these settings fixed for estimation after setting them on discovery data. |
| `fit_options.transport` | Probability transport scale. Use `absolute` (default) or `logratio` for sensitivity among supported interior subtypes. |
| `fit_options.references` | Mixture weights for the first species' control baseline, default `[0, 0.25, 0.5, 0.75, 1]`. Keep 0.5 when reporting balanced-reference inference. |
| `fit_options.metric_options` | `scale_floor` defaults to 0.1. `family_weights` can override relative weights for occupancy, mean, variability, and dependence. `edge_mask` is a Boolean list in schema edge order. Freeze the metric when comparing references, panels, or cohorts. |

[Estimator definition, support and calibration](methods.md)

## Validate, fit and visualize

```bash
scdecode validate examples/demo/config.json
scdecode fit examples/demo/config.json --output results/demo/fit.json
scdecode plot --results results/demo/fit.json --type source-waterfall --format pdf --format svg
scdecode plot --results results/demo/fit.json --all --format svg
```

Run `scdecode fit --help` for bootstrap overrides and `--no-bootstrap`
for a point estimate. Run `scdecode --log-level WARNING fit …` to
reduce progress logging. `validate` checks file and metadata structure.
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

For learned subtypes, supply reserved anchor genes and discovery donors.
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
change subtype assignments or compute a new cell embedding. The CLI's existing
fit JSON and plot-data JSON remain readable by the figure functions.

### Gene attribution, embeddings, and reporter gene sets

| Function | Input and result |
|---|---|
| `compute_cell_subtype_embedding(states)` | Projects retained cells onto donor-balanced control PCA axes. Pass the coordinate table to `scd.pl.plot_cell_subtype_embedding()`. |
| `attribute_discordance_to_genes(comparison)` | Returns gene energies and signed source contributions, plus plotting tables for attribution and network figures. |
| `evaluate_gene_panel_coverage(comparison, genes)` | Measures how much tissue-level discordance the supplied genes cover, counting an edge when the set includes both genes. |
| `evaluate_heldout_reporter_reconstruction(discovery, validation, schema, panels, reporter_modules, direct_coverage=coverage)` | Each donor set supplies an independent pair of input and reporter aliquot summaries. Pass a mapping of panel names to gene IDs and matching held-out direct coverage results to obtain both reporter figures. |

## Interpret the comparison

The total measures squared separation between transported disease
responses on the declared feature geometry. The signed source terms
sum to that total. A negative term indicates cancellation with the
overall contrast. Check whether source signs and ranks persist across
references, and use the recorded support for any interval or test.
Unresolved subtypes still contribute captured occupancy where measurable.

Direct gene coverage retains only the coordinates owned by a panel's
genes and edges whose two endpoints are both retained. Reconstruction
measures how well the panel predicts independent reporter measurements
given cell subtypes and occupancy. The two measurements support different
claims. Within-subtype dependence describes statistical coexpression on
the declared preprocessing scale. [Gene panels, subtype support and inferential limits](methods.md)
