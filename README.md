# scDECODE

**Quantify how cell abundance and expression contribute to differences in disease response across species.**

scDECODE estimates an additive **discrepancy decomposition** for two species’ disease
responses at a common donor covariate distribution. The population fit reports five
contributions from cell-type abundance, subtype abundance within types, mean expression,
within-gene variability and shape, and gene–gene dependence measured through joint expression patterns. Each contribution has the same squared Hellinger units as the total.
The report also gives each component’s share of the total when the denominator is
bounded away from zero. [Methods and assumptions](docs/methods.md)

The **five-source moment fit** reproduces the earlier analyses and figure
bundles. It uses control-scaled moment coordinates and Shapley attribution.
Select it explicitly with `"method": "moment"` in a configuration or `method="moment"` in Python. The population fit is the default.

[View the scSAID psoriasis case study](#scsaid-psoriasis-case-study)

## Quick start

Use Python 3.11 or later. Both example configurations read the included
synthetic AnnData files.

```bash
git clone --branch codex/rigorous-population https://github.com/EthanShenx/scDECODE.git
cd scDECODE
python -m venv .venv
source .venv/bin/activate
python -m pip install .
scdecode doctor
scdecode validate examples/demo/population.json
scdecode fit examples/demo/population.json --output results/demo/population.json
scdecode plot --results results/demo/population.json --all --format png
```

The fit prints a decomposition table and saves it in `decomposition.rows`. In this
bundled example the fitted total is **0.01796–0.04171 H²**. Cell-type abundance
contributes **0.00436** and subtype abundance within types contributes **0.00272**.
Together they give **0.00708 H²** from occupancy. Within-state expression contributes
**0.01088–0.03463 H²**. The range reflects uncertain expression in private states.
Donor sampling intervals appear separately. These contributions can be reported
even when their population ordering remains unresolved.

Which way did the abundance change? In the synthetic example, epithelial cells
account for **57.9%** of captured cells in control donors and **41.0%** in disease
donors in Species A, a decrease of **17.0 percentage points**. In Species B,
the fitted share increases by **1.5 points**. The 95% donor intervals span zero
in both species, so the fitted directions remain uncertain. The CLI prints
these comparisons for each shared cell type and saves them in
`decomposition.cell_type_response`.

The molecular component uses the expression means of scored genes, the remaining
variation in each gene's count distribution, and the joint patterns requiring two
or more genes. All five contributions sum for each compatible population. The
variability term includes higher marginal shape, and the dependence term can include
interactions among three or more genes. In the report, `decomposition.by_mapping`
locates each source by cell type and state. The earlier depth-based comparison is
available in `decomposition.transcript_resolution_rows`.

[Population plotting guide](docs/visualization.md) · [Example decomposition figure](docs/gallery/methods/population-decomposition.png) · [Population configuration](examples/demo/population.json) · [Python and configuration guide](docs/workflow.md#compare-labelled-cell-populations)

To reproduce the moment fit and its figures, run

```bash
scdecode validate examples/demo/config.json
scdecode fit examples/demo/config.json --output results/demo/fit.json
scdecode plot --results results/demo/fit.json --all --format svg
```

Open `results/demo/figures-python/index.html` for the rendered report. Select
`--backend r` to render with the ggplot2 implementation. [Installation and optional R setup](docs/installation.md)

For an interactive analysis, start with donor summaries. This example produces
its first figure before any disease model or bootstrap runs.

```python
import scdecode as scd

inputs = scd.prepare_cross_species_inputs("examples/demo/config.json")
states = scd.use_annotated_cell_states(inputs)
donors = scd.summarize_donor_state_profiles(inputs, states)
composition = scd.summarize_cell_type_composition(donors)
figure = scd.pl.plot_cell_type_composition(composition, view="donor")
```

[Continue the stepwise analysis and resume from checkpoints](docs/workflow.md#run-the-calculations-in-python) · [Named plotting functions](docs/visualization.md#draw-a-single-figure-in-python)

## Inputs and parameters

| Input | Required content |
|---|---|
| `.h5ad` files | One per species. The population fit uses raw integer UMI counts in `.X` or a declared layer. The moment fit also accepts fractional corrected counts. |
| AnnData `.obs` | `donor_id`, integer `condition` (`0` control, `1` disease), `cell_type`, and a subtype label for fixed-subtype analysis. Include comparable donor covariates in the population target. The moment fit also uses `study` by default. |
| Ortholog TSV | `ortholog_id` and one column per species, named using the configuration labels. Each species column contains unique feature IDs matching its `.var_names`. |
| JSON configuration | Species, paths relative to the configuration, molecular and reserved normalization genes, and optional dependence modules and adjustment settings. |

For the population fit, specify a state dictionary or reserve discovery donors.
Use `covariates`, `target`, and `min_donors` to define the common donor
population. Use a fixed optional `occupancy_qc_column` to define the captured cohort. Cells
below the selected molecular depth retain their abundance. Their one- and
two-transcript observations constrain the deeper molecular law. Independent discovery anchors identify a common
annotation resolution and bounds on finer attribution. Fixed candidate
`mappings` can encode additional biological assumptions.
[Configuration and input guide](docs/workflow.md) · [Runnable configuration](examples/demo/population.json)

## CLI and outputs

| Command | Use |
|---|---|
| `scdecode doctor` | Check the Python installation and report whether R is available. |
| `scdecode validate CONFIG` | Check the configuration and the declared files and metadata. |
| `scdecode fit CONFIG` | Write the selected fit to JSON. The moment fit also produces plotting tables. |
| `scdecode plot --results FIT --type population-decomposition` | Plot the quantitative population discrepancy and its components. |
| `scdecode plot --results FIT --type source-waterfall` | Plot the five source contributions from a population or moment fit. |
| `scdecode plot --list` | List the available plot types and their categories. |
| `scdecode simulate --scenario mixed` | Generate integer UMI counts and fit the population estimator. Use `--method moment` for the continuous-expression simulation and its figures. |

For the moment fit, `fit.json` records reference-specific energies, signed source
contributions, statistical support, donor QC, and provenance. The adjacent
`.plot-data.json` contains the saved plotting coordinates. Both backends export
PDF, SVG, or PNG together with the data and settings used to render them.
[CLI and plot options](docs/visualization.md) | [H5AD-to-figures notebook](tutorials/getting-started.ipynb)

The gallery lists the panels
available for your fit and explains which additional measurements are
needed for skipped panels.

Choose any RColorBrewer palette with `--palette`, for example
`scdecode plot --results results/simulation/state.plot-data.json --all --palette Set2`.
You can also choose separate palettes for categories, signed estimates and
unsigned magnitudes. [Palette options and defaults](docs/visualization.md#choose-a-color-palette)

## Interpret results

In the population report, occupancy and molecular contributions sum to the
total for each common choice of mapping and completed molecular laws. Each
row’s bounds apply to that component. Different rows can reach their maxima
at different assignments. Percentages refer to fitted contributions, and the
report gives donor uncertainty separately. For the additional question of
which contribution is larger, `direct_inference` gives a paired-donor contrast
and its guarded interpretation. [Reading the decomposition](docs/workflow.md#compare-labelled-cell-populations)

In the moment fit, source contributions add to the total squared discordance on a fixed
metric. Negative contributions indicate cancellation. Compare energies
under the same metric and feature geometry, and evaluate reference
sensitivity before interpreting a source ranking. Occupancy describes the
captured cells, and dependence describes within-subtype statistical
association. The biological unit for inference is an independently sampled
donor or animal. Use the recorded support status when deciding whether an
estimate supports inference. [Theory and interpretation](docs/methods.md) | [Validation and limitations](docs/research.md)

## Reproduce and cite

Follow the [executed notebook](tutorials/getting-started.ipynb) or the
[example workflow](examples/README.md). The [reproducibility guide](docs/installation.md)
describes the environment locks and checks. Cite the software version you
used. [Citation metadata](CITATION.cff) | [MIT license](LICENSE) | [Third-party notices](THIRD_PARTY_NOTICES.md)

## scSAID psoriasis case study

How closely does the mouse skin response to imiquimod resemble the response in human lesional psoriasis? scDECODE compared lesional and healthy human skin (GSE162183, three donors per arm) with imiquimod-treated and sham mouse skin (GSE165021, two independent pools per arm). At the balanced control reference, differences in captured cell type composition accounted for 4.687 of the 8.375 total squared discordance. The small number of independent units makes these estimates descriptive. [Cohort details](docs/research.md#psoriasis-feasibility-cohort)

The figures below use the Python backend and the same fitted donor profiles. The gallery includes group and donor views of cell composition, and separate rankings of changes in within-subtype mean expression and variability. The two reporter plots require independent held-out measurements that this cohort lacks.

### Disease response and source contributions

**Human and mouse disease-response concordance**

![Human and mouse disease-response concordance](docs/gallery/psoriasis/figures/overall/disease-response-concordance.png)

The upper-left IL1B point shows opposite myeloid responses relative to each species’ controls, with mean normalized expression falling in human lesions (−0.57) and rising in imiquimod-treated mice (+1.54).

**Baseline expression calibration by species**

![Baseline expression calibration by species](docs/gallery/psoriasis/figures/overall/baseline-calibration.png)

After both species are aligned to the same control baseline, S100A8 expression in differentiated-like keratinocytes still rises more in human lesions (+6.77) than in imiquimod-treated mice (+5.51).

**How the five sources add to psoriasis discordance**

![How the five sources add to psoriasis discordance](docs/gallery/psoriasis/figures/decomposition/source-waterfall.png)

The steps sum to 8.375 units of squared discordance, with differences in captured cell type composition accounting for 4.687 units, or 56% of the total.

**Signed source estimates at the balanced reference**

![Signed source estimates at the balanced reference](docs/gallery/psoriasis/figures/decomposition/source-forest.png)

The points for variability (1.47) and mean expression (1.43) nearly coincide, while the dependence contribution is smaller (0.054) on the same scale.

**Source contributions by cell type and subtype**

![Source contributions by cell type and subtype](docs/gallery/psoriasis/figures/decomposition/cell-type-source-heatmap.png)

The keratinocyte row contributes 3.80 of the 4.69 units in the cell type composition column, locating most of this difference in one captured lineage.

**Pairwise source interactions**

![Pairwise source interactions](docs/gallery/psoriasis/figures/decomposition/source-interaction-heatmap.png)

The interaction between cell type composition and subtype occupancy reinforces the overall contrast (+0.41), while the interaction between composition and mean expression partly offsets it (−0.10).

**Higher-order source interactions**

![Higher-order source interactions](docs/gallery/psoriasis/figures/decomposition/source-higher-order-interactions.png)

The largest higher-order projection combines cell type composition, subtype occupancy, and variability (+0.0037), much smaller than the +0.41 projection for composition and subtype occupancy alone.

### Cells, subtypes and biological replicates

**Cell subtypes in the human and mouse skin samples**

![Cell subtypes in the human and mouse skin samples](docs/gallery/psoriasis/figures/landscape/cell-state-embedding.png)

The rim color identifies the **Cell type** and the center color identifies the **Subtype**. Both species have cells labeled as basal-like and differentiated-like keratinocytes, while the hair-follicle label appears only among the captured mouse cells.

**Captured cell type composition by species and condition**

![Captured cell type composition by species and condition](docs/gallery/psoriasis/figures/landscape/cell-composition.png)

The mean captured keratinocyte fraction falls from 38.7% in sham skin to 11.3% after imiquimod in mice, compared with a smaller shift from 34.9% in healthy skin to 31.5% in human lesions.

**Captured cell type composition by biological replicate**

![Captured cell type composition by biological replicate](docs/gallery/psoriasis/replicate-composition/landscape/cell-composition.png)

Keratinocytes account for 13.0% to 49.8% of the captured cells across the three human lesion donors, showing how much individual samples vary around the group mean.

**Subtype fractions within each cell type**

![Subtype fractions by parent cell type, species, condition and biological replicate](docs/gallery/psoriasis/within-type-composition/landscape/cell-composition.png)

Read across the keratinocyte row to see the basal-like and differentiated-like fractions for each donor or pool. Each bar uses that sample's captured keratinocytes as its denominator.

**How captured tissue composition contributes to gene attribution**

![Psoriasis gene attribution by source](docs/gallery/psoriasis/figures/attribution/source-gene-heatmap.png)

Changes in the captured cell-type proportions account for 0.545 of the 0.990 tissue-level contribution attributed to S100A8. A gene expressed in a lineage can contribute through that lineage’s abundance even if each cell continues to express the same amount.

### Gene responses within matched cell subtypes

**Differences in mean expression response**

![Signed disease responses in humans and mice for the gene and cell subtype pairs with the largest differences in mean expression](docs/gallery/psoriasis/figures/attribution/top-discordance-genes.png)

The two color keys to the left of each gene give its cell type (square) and subtype (circle). Each row compares disease minus control within that subtype. The ranking uses the absolute difference between the two species’ responses, giving equal consideration to each supported subtype regardless of abundance. Among 304 gene–subtype pairs, the largest fitted gap is for S100A8 in myeloid cells (human +0.46, mouse +3.49). The next is COL1A2 in mural cells, where expression increases in humans (+2.29) and decreases in mice (−0.45). Both are descriptive contrasts.

S100A8 expression rises in both species in basal-like keratinocytes, differentiated-like keratinocytes, and myeloid cells. The species with the larger rise depends on the subtype. Each response below is the fitted disease-minus-control change in mean log-normalized expression.

| S100A8 cell subtype | Human response | Mouse response | Human minus mouse |
|---|---:|---:|---:|
| Basal-like keratinocytes | +5.38 | +4.71 | +0.67 |
| Differentiated-like keratinocytes | +6.77 | +5.51 | +1.26 |
| Myeloid cells | +0.46 | +3.49 | −3.02 |

**Differences in within-subtype variability response**

![Signed changes in log standard deviation by gene, cell type, subtype, and species](docs/gallery/psoriasis/within-state-variability/attribution/top-discordance-genes.png)

For DCN in mural cells, expression becomes more variable in humans (+6.95) and less variable in mice (−3.38), measured as the change in log standard deviation across cells. Large changes on this scale can occur when one arm has little detectable variation and reaches the fitted standard-deviation floor. The signs here describe spread across cells.

**Changes in within-subtype gene correlations**

![Changes in within-subtype gene correlations](docs/gallery/psoriasis/figures/attribution/correlation-response-heatmap.png)

In differentiated-like keratinocytes, the IL36G–LCN2 correlation rises by 0.34 in human lesions and falls by 0.03 in treated mice relative to controls, giving a human-minus-mouse difference of 0.37.

**Gene pairs contributing to dependence discordance**

![Gene pairs contributing to dependence discordance](docs/gallery/psoriasis/figures/attribution/dependency-network.png)

The thickest edge in fibroblast module 1 links KRT16 and KRT17, the pair with the largest difference in coexpression response shown in this network.
