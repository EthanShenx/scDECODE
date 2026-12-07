# Research decisions and reproducibility

The default population estimator targets donor-standardized captured-cell distributions. Its validation includes annotation-resolution counterexamples, transcript-depth selection and clustered donor intervals for the occupancy-minus-molecular contrast. The studies below used the five-source moment estimator. [Population method and calibration](methods.md#synthetic-validation)

## Five-source method comparison

| Design | Research decision |
|---|---|
| Donor pseudobulk interaction | Use as a direct species-by-condition baseline. It estimates adjusted mean log-fold-change differences with a common gene universe. |
| Gaussian-kernel response contrast | Use frozen control bandwidth and donor-level embeddings as a nonlinear whole-profile comparator. Its coordinates mix genes and can detect differences that lack the proposed five-source interpretation. |
| Shared-reference moments and exact hybrids | Primary estimand in the five-source studies below. It preserves a measurable feature universe, valid hybrid covariances, and separately testable source vectors. |
| CAMO | Run the upstream F-measure implementation on common donor-pseudobulk summaries. It scores directional concordance and discordance through DE evidence. Its permutation null differs from equality of adjusted disease responses. |
| singIST | Run upstream pathway recapitulation on human donor pseudobulks and comparable murine effects. Its supervised human reference answers a different comparison from scDECODE's symmetric source attribution. |

This prototype tests the combination of shared-reference adjustment,
exact attribution, and independent reporter measurement. The results support
specific implementation properties and selected simulation comparisons.
A systematic literature review and wider between-method benchmark are needed
before making a priority or superiority claim.

Primary sources: [CAMO](https://doi.org/10.1073/pnas.2202584120),
[singIST](https://doi.org/10.1371/journal.pcbi.1014002),
[pseudobulk inference](https://doi.org/10.1038/s41467-021-25960-2),
[muscat](https://doi.org/10.1038/s41467-020-19894-4),
[cross-species integration benchmark](https://doi.org/10.1038/s41467-023-41855-w),
[correlation parametrization](https://arxiv.org/abs/2012.02395),
[simplex projection](https://arxiv.org/abs/1309.1541),
[subtype alignment](https://elifesciences.org/articles/66747),
and [replicate-aware abundance](https://doi.org/10.1038/s41587-021-01033-z).

## Candidate extensions to cell subtype relationships and regulation

The current five sources partition discordance among the measured abundances
and within-subtype molecular summaries. Two further biological questions
concern relationships among subtypes and the programs operating within them.
Both require additional measurements or modeling.

* **Do two cell subtypes move closer together or farther apart in disease?**
  Bonsai infers a tree of transcriptional relationships from expression
  profiles. One possible comparison would use the same orthologs, distance
  scale and matched subtype labels across arms, with balanced sampling within
  donors and subtypes. For each supported subtype pair, estimate its tree-path
  distance in disease and control, then compare that change across species.
  A fixed tree with only the number of cells on each branch changing would
  measure occupancy again. Cross-sectional skin samples can support a claim
  about transcriptional similarity; a claim about ancestry would require
  independent lineage evidence. [Bonsai](https://www.nature.com/articles/s41587-026-03220-2)
* **Does the same regulatory program respond in both species?** A first
  comparison could fix a transcription factor and its supported orthologous
  targets, score their joint activity in matched subtypes, and estimate the
  disease response across donors in each species. A different question is
  whether the factor's targets change. Testing such rewiring requires
  comparable evidence for the edges themselves, such as motif or chromatin
  support and replication across donors. The current dependence coordinates
  are within-subtype gene correlations. [SCENIC](https://www.nature.com/articles/nmeth.4463)

These are proposed analyses. The psoriasis pilot includes 38 scored orthologs
and two independent mouse pools per arm. It provides neither a replicated
tree comparison nor an inferred regulatory network. Before including either
as an additive source, evaluate how much of its signal can already be
explained by the existing mean, variability and dependence coordinates.

## What was evaluated

- The full-map interior benchmark covers two nulls at 8, 12, 24 and 48
  donors per arm, with 500 runs per scenario and size. It checks point and
  bootstrap equivalence to the production estimator. At 8 donors the nominal
  5% test rejected 7.4–8.2% of the nulls. At 12 donors both rejection rates
  were 4.4%, with 94.8% and 95.2% energy interval coverage. These runs use
  complete balanced arms and two small covariance modules. Adjusted, paired
  and boundary designs require separate calibration.
- Smaller cell-level simulations cover single sources, joint and cancelling
  effects, confounding, and emerging subtypes. At 18 donors and 280 cells per
  donor, subtype-only simulations recovered the correct subtype contribution sign
  in all eight seeds, but variability or dependence had the largest raw norm.
  Their squared norms have a positive sampling noise floor. Subtype ranked
  first in 6/8 runs at 18 donors and 1,120 cells, and in 8/8 at 36 donors
  and 1,120 cells. All eight study-confounded designs were refused. Source
  ranking is an exploratory summary when estimates are near the noise floor.
- The initial subtype matcher assigned too many healthy cells to residual
  prototypes. The revised comparator-envelope and case-recurrence gate made
  zero false novelty calls under the reported synthetic designs. Sensitivity
  stayed high for clear emergence and fell for a continuum crossing the
  envelope. A stationary rare subtype remains a separate test from disease
  enrichment. These are designed simulations and their error rates depend on
  the anchor representation and detection conditions.
- The sparse panel experiment freezes discovery, tuning, and test donor
  splits. It measures direct coverage and independent reporter gain on the
  same held-out experiment. The direct one-gene panel retained 84.4% of
  held-out molecular energy. The reconstruction-only gene retained 2.1%
  and reduced reporter error by an estimated 50.1%. The joint two-gene
  candidate retained 87.0% and reduced error by an estimated 46.2%. Its
  95% interval for improvement ran from −37.5% to 80.5%, and it met the
  discovery rule in 7/12 donor resamples. The joint result remains
  unconfirmed.

The measured result files are under
[calibration](../results/calibration/interior_monte_carlo.json),
[cell simulations](../results/simulation/cell_scenarios.json),
[subtype matching](../results/simulation/state_matching.json),
[subtype power](../results/simulation/state_power.json),
[panel validation](../results/simulation/panel_validation.json), and
[native comparators](../results/benchmarks/comparator_run.json).

## Psoriasis feasibility cohort

The human arm uses GSE162183, an annotated full-thickness skin dataset with
three lesional and three healthy donors. The mouse arm uses GSE165021, dorsal
skin from two independent untreated sham pools and two independent IMQ pools.
The primary mouse paper describes two animals per sham pool and three per
IMQ pool. A pool is the observable independent unit. Pool size, skin site and
capture differences limit biological comparison. No confirmatory abundance,
dependence, gene-panel transfer or independent replication claim follows
from this cohort. [GSE162183](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE162183) · [GSE165021 primary study](https://pmc.ncbi.nlm.nih.gov/articles/PMC8899919/)

The integrated atlas objects each have 4,000 features and lack count datasets.
The pilot uses their per-library full-feature corrected HDF5 sources. The
exporter matched 18,886 human and 31,897 mouse QC-passing cells by exact
qualified atlas cell ID within public library accession. It exported only a
small count subset, library accessions and cell-type annotation categories.
The Ensembl 113 registry preserves the exact ortholog IDs used in each count
source. Thirty-eight of the mapped genes enter the molecular estimator after
role assignment and cross-library presence checks. Subtype assignment uses a
small fixed marker set or supplied atlas labels. The analysis used unadjusted
within-study contrasts and fixed coarse subtypes. [Ensembl release 113](https://www.ebi.ac.uk/about/news/updates-from-data-resources/ensembl-113-released/)

Use the cohort result as an end-to-end feasibility test. It has too few
independent biological units for the formal test or an independent reporter
split. Both native benchmarks ran on the same restricted gene universe,
using their own scores and nulls. The log2 CPM denominator in this comparison
contains the available registered orthologs. These scores are descriptive.
See the local atlas output `results/psoriasis/atlas_feasibility.json` and
comparator output `results/psoriasis/comparators.json`.

The external mouse candidate GSE312644 has three individually sequenced
wild-type IMQ animals and three Vaseline sham animals. It is a separate
capture platform. GEO returned HTTP 403 or 503 during complete matrix
downloads, so this independent sensitivity experiment is unrun. The
preparation script accepts the verified per-library files from a local cache.
It uses the release 113 mouse GTF to map the deposited symbols. An independent
human replication arm also remains to be established. [GSE312644](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE312644)

## Reproduction commands

Use a Python 3.11+ environment for the estimator. Optional native bridges use
system R 4.4.0 and an isolated library containing CAMO v1.0
`05eccd5a1caf08ca580fdaabe7a897c2e04c9ba4` and singIST v0.99.62
`bcd4e345fa7bc274ecf1ae5d2d26eb43dbe3dbe3`. The bridges call upstream
packages and record their versions and statuses. Upstream software is
installed separately under its own license. The estimator runs in Python.

```sh
python -m experiments.calibration
python -m experiments.validation --repeats 8
python -m experiments.state_power
python -m experiments.benchmark_comparators --r-library /path/to/isolated/R/library
python -m experiments.psoriasis --input data/psoriasis_subset.npz
python -m experiments.atlas_benchmarks --native-library /path/to/isolated/R/library
python -m experiments.figures
```

To recreate the compact atlas archive, run `experiments/export_atlas_subset.py`
on the mounted atlas system with the atlas root and the registry rows serialized
as a JSON argument, and redirect standard output to `data/psoriasis_subset.npz`.
Credentials stay outside analysis configurations and result tables. See
`python -m experiments.public_mouse --help` for the public mouse preparation.
