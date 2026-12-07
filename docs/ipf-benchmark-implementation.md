# IPF benchmark implementation

The user accepted the [protocol](ipf-benchmark-protocol.md) on 3 December 2026. The SHA-256 of the accepted local Markdown snapshot is `d5ead692c44685ef0f5c867e04c604032d30fd11b1362449d509e2a60428dc58`. Record any amendment separately and date it relative to access to replication outcomes.

Source scripts and documentation live in this repository. Execution copies ran on the designated server under `$SCDECODE_IPF_ROOT`. The server holds the data, logs, prediction locks and analytical outputs. The [results report](ipf-benchmark-results.md) records the independent comparison and the held-out gene-panel prediction.

## Verified initial intake

| Cohort | Evidence from the server |
|---|---|
| Adams | 32 IPF and 28 control donors. All 312,928 deposited cell annotations matched matrix barcodes. |
| Habermann | 12 IPF and 10 nonfibrotic control donors after diagnosis lookup. All 30 study subjects linked to author metadata, including one explicitly resolved specimen alias. All 114,396 annotated barcodes matched the 220,213-column matrix barcode file. The 105,817 additional columns have no author annotation and are excluded. |
| Strunz | Four day-14 bleomycin mice and seven saline mice. All 29,297 deposited annotation rows matched matrix barcodes. LSF job 472340 transformed 6,790 retained cells into 44 donor-by-cell-type profiles over 23,400 original features. All 5,169,309 retained counts were conserved. |
| Truchi | In the young day-14 data, all 12,917 RNA barcodes matched the tag assay. All six expected tags had RNA barcodes with at least 20 counts in the dominant tag and at least 90% of mapped tag counts. The comparison with the final author annotations appears below. |
| Aran | Three treated and six control animals in the sensitivity cohort after merging two libraries from one control. The original GEO files passed the intake checks. |

## Primary cell support

Entries are case/control subjects with at least 20 annotated cells in that class. A primary class needs at least three eligible subjects in every species and condition. The table records the first three cohorts before harmonizing donors across matched cell types.

| Cell type | Adams | Strunz | Habermann |
|---|---:|---:|---:|
| Macrophages | 32/28 | 4/7 | 12/10 |
| Vascular endothelial | 27/13 | 4/6 | 11/9 |
| Fibroblasts | 26/13 | 4/1 | 8/5 |
| Alveolar type II | 7/13 | 2/7 | 10/8 |

Macrophages and vascular endothelial cells clear the discovery subject-count rule. Fibroblasts and AT2 are recorded as unsupported for the primary comparison. The published fibroblast imaging can still provide context about fibrosis. The primary benchmark cannot establish a cell-type-specific result for fibroblasts with this discovery cohort.

## Server entry points

Set `SCDECODE_IPF_ROOT` to the benchmark workspace on your server. The Python used for the initial checks was `$HOME/miniconda3/envs/CMML/bin/python` (3.11.15). The R comparator runtime is separate and must be standalone R 4.4.0.

```bash
cd "$SCDECODE_IPF_ROOT"
ipf_python="$HOME/miniconda3/envs/CMML/bin/python"
"$ipf_python" src/experiments/ipf_manifest.py --soft-dir intake \
  --habermann-metadata intake/GSE135893/GSE135893_IPF_metadata.csv.gz \
  --subject-column Sample_Name --diagnosis-column Diagnosis \
  --output qc/geo-libraries.tsv --status qc/geo-manifest.json
"$ipf_python" src/experiments/ipf_cell_audit.py --root intake \
  --manifest qc/geo-libraries.tsv --output qc/cells \
  --series GSE136831 GSE141259 GSE135893
```

Use `bash src/experiments/ipf_stage.sh "$PWD" ACCESSION` to stage one registered study and submit its blinded preprocessing where applicable. Inspect `qc/stages/ACCESSION/complete.json` for completion. A successful submission alone is insufficient. Initial download logs are under `logs/`. Verified donor-level count aggregates, full-library denominators, feature lists, and count-conservation checks are under `derived/ACCESSION/`.

The gene registry uses Ensembl release 113 and MSigDB Hallmark 2025.1.Hs. The server job uses the release-specific Ensembl FTP files after the archived BioMart request returned HTTP 500. Build the reference before applying the discovery eligibility mask. The ranking and panel entry points are `python -m experiments.ipf_rankings` and `python -m experiments.ipf_panels` from the execution-copy root. Their help describes the required inputs. All three targeted tests for these entry points passed on the server using synthetic inputs.

The server used standalone R 4.4.0 through `runtime/bin/Rscript` with `runtime/R-library` for benchmark packages. The pinned comparator versions and end-to-end verification receipt appear under verified analysis inputs.

## Analysis settings recorded before external effects

The 3 December follow-up uses the release-113 Ensembl Genes BioMart SQL dump, the release-matched GTFs and MSigDB Hallmark 2025.1.Hs. The human and reference mouse tables yield 17,137 one-to-one pairs. Ambiguous symbols stay in their original pathway denominators and receive no weight. Across the four primary assays, 13,780 ortholog IDs match a unique native feature. The external feature and cell annotation checks use assay identifiers and biological-unit counts only.

Use macrophages and vascular endothelium for the registered rankings. Both have at least 20 captured cells per unit in at least three units per arm in every primary cohort. Align the human discovery donor rows across both cell types for all four methods. Use each cell type’s available mouse donors. Use all eligible external donors for the independent measurements.

| Component | Setting |
|---|---|
| Discovery expression filter | Each gene needs at least 1 CPM in at least three donor profiles in each discovery species and cell type, pooling conditions for eligibility. Use the same retained membership for both cell types. Require 10 mapped eligible genes and 25% of the original set. |
| Primary scDECODE | Fit conditional means to full-library log2(1 + counts per 10,000) at single-cell resolution, with one state per cell type. For each pathway use the absolute value of the mean signed human-minus-mouse difference. Repeat the conditional means with single-cell counts per million for normalization sensitivity. |
| Direct responses | Use raw-count sums per donor and cell type with full-library log2(CPM + 1). Use sex and age where supported in Adams. In Habermann use the recruitment center identified by the published VU and T prefixes. Match case/control covariate support and require residual degrees of freedom. The available mouse arms use the unadjusted within-study model. |
| Replication resampling | Carry each donor across all cell types and pathways in the same draw. Resample within study and condition and within center for Habermann. For macrophages the T and VU centers have 5/3 and 7/7 cases/controls. For endothelium they have 5/3 and 6/6. |
| Panel candidates | After reserving reporters, normalizers and annotation anchors, retain the union of the 12 most widely detected genes in each eligible Hallmark pathway. Average discovery detection over species and cell types, breaking ties by Ensembl ID. Register up to one disjoint three-gene candidate module per pathway, traversing pathways alphabetically and choosing the highest-detection available members. All selectors use the same candidate universe. |
| Panel acquisition | The two complete reporter modules contain COL1A1, COL1A2, COL3A1 and LAMP1, LAMP2, CTSD. The locked role registry lists the separate normalizers and annotation anchors. Exclude cells with zero counts across the normalization panel and report the exclusions per donor and type. Use fixed seeded aliquot splits, at least 12 cells per donor-state aliquot and a discovery ridge penalty of 0.1. The decoder includes species and condition. Habermann clinical covariates from the separately published specimen table enter the donor-level sensitivity. |
| Secondary uncertainty | Simulate 2,000 independent datasets per scenario with 2,000 shared test-donor resamples in each. A fixed-occupancy submodel isolates uncertainty for molecular mean contrasts. Even if this submodel passes the false-win bound, full molecular inference also requires calibration for varying occupancy, variability and dependence. |
| Locks | Store hashes for the discovery registry, scores, three signed nominations, selected panels and trained ridge coefficients on the server. Open replication effects only after the prediction lock and pre-unblinding ranking calibration. |

The Truchi author metadata matched 8,735 young and 9,580 aged annotated cells to the day-14 RNA barcodes. Of the raw hash-tag calls that met the independent confidence rule, all 4,808 young and all 5,809 aged assignments agreed with the author tags. The three cases and three controls in each age stratum support both macrophages and vascular endothelium. The young fibroblast cohort also passes the mouse replication threshold. Its Strunz discovery control arm remains below threshold.

Before the prediction lock, the published Habermann Table S2 allowed an exact clinical crosswalk. The additional analysis refits the external human contrasts with processing center, age, sex and tobacco history under the same common-support and residual-degrees-of-freedom checks. It retains the frozen discovery rankings and the external mouse contrast. Subjects with conflicting recorded ages or unavailable covariates are identified in the clinical audit. [Habermann Table S2](https://pmc-oa-opendata.s3.amazonaws.com/PMC7439444.1/aba1972_Table_S2.csv)

The Aran archive contains 8,752 genes explicitly listed in all ten libraries. Alongside the exact primary-weight analysis, the Aran common-feature sensitivity restricts to those rows and reapplies the minimum of ten genes and 25% of the original Hallmark set. Both the Habermann and Aran outcomes use the same reduced weights. Discovery predictions stay frozen. This sensitivity has a narrower molecular target.

The Adams Table S1 donor crosswalk provides smoking history for all 60 eligible donors. Twenty-one of 32 IPF donors and six of 28 controls were ever-smokers. The smoking sensitivity refits the four discovery methods with smoking, sex and age and repeats the paired clinical validation. Its pathway scores are locked separately before accessing replication effects. [Adams supplementary material](https://pmc-oa-opendata.s3.amazonaws.com/PMC7439502.1/aba1983_SM.pdf)

## Verified analysis inputs

The resumed Adams download finished at 2,150,633,813 bytes and passed gzip validation. Its sparse matrix contains 692,789,348 input coordinates. Two independent count implementations agreed at every donor-by-gene coordinate in Adams, Strunz and Habermann.

| Cohort | Retained cells | Donor-by-class profiles | Native features | Retained UMI total |
|---|---:|---:|---:|---:|
| Adams | 165,659 | 233 | 45,947 | 1,277,174,510 |
| Strunz | 6,790 | 44 | 23,400 | 5,169,309 |
| Habermann | 46,052 | 86 | 33,694 | 425,875,333 |

The discovery filter retained 49 pathways, 2,287 distinct pathway genes and 370 panel candidates. KRAS signaling down retained 25 of its 200 original genes, below the prespecified 25% minimum. Both primary cell types use these same 49 pathways.

The private server library includes CAMO 1.0 at commit `05eccd5a1caf08ca580fdaabe7a897c2e04c9ba4` and singIST 0.99.62 at commit `bcd4e345fa7bc274ecf1ae5d2d26eb43dbe3dbe3`. Both native adapters passed the shared-response and opposite-direction simulation on standalone Posit R 4.4.0. The server receipt is `runtime/bridge-smoke/verified.json`.

## Calibration outcomes before unblinding

The ranking simulation evaluated 18,000 datasets. The one-tied-comparator null produced false overall wins in 4.10% of runs, with a one-sided 95% upper bound of 4.91%. Simultaneous coverage of all three true differences was 85.25% in the equal-accuracy scenario, 83.00% with unequal variance, and 71.70% in the one-tied scenario. The nominal target was 95%. External ranking accuracy and the paired comparisons are therefore descriptive.

In the separate discovery agreement simulation, shared donor noise produced apparent joint positive agreement in 60.8% of datasets when both population correlations were zero. Any measured agreement between the native software rankings is descriptive. In the secondary panel calibration, joint coverage in the skewed, unequal-variance scenario was 72.05% at nominal 95%. Held-out panel errors remain measurable, while the planned calibrated general-improvement claim is unavailable.

Compute-node clocks can differ from the scheduler login host. For example, the freeze job printed a start time later than the login host's live time while the job was running. Use the scheduler dependencies, required completion receipts and verified file digests to reconstruct the order of access. The replication entry point checks the discovery prediction hashes and both pre-unblinding calibration receipts before it constructs external effects.

## Audit trail

| Server path relative to the benchmark root | Contents |
|---|---|
| `qc/independent-count-check.json` | Coordinate-by-coordinate comparison of the independently computed donor sums against the primary sparse-matrix pipeline. |
| `runtime/bridge-smoke/verified.json` | Functional checks of the installed standalone R comparator packages. |
| `analysis/design/` | Ortholog and pathway eligibility, gene roles, model specification, donor support and fixed pathway weights. |
| `analysis/discovery/prediction-lock.sha256` | Hashes for the frozen discovery predictions, signed pathway nominations, selected panels and trained decoders. |
| `analysis/calibration/` | Pre-unblinding simulations of ranking accuracy, method agreement and panel uncertainty. |
| `analysis/discovery/native_stability/` | Paired discovery-donor schedule and per-draw native scores for pathway ranking and candidate selection. |
| `analysis/discovery/native_stability/native_verified.json` | Registry, checksum and diagnostic verification for all 400 native refits. Three donor draws lost covariate overlap. Of 39,200 scheduled native readouts in each analysis, 38,568 pathway-ranking and 38,522 candidate-selection readouts were finite. Within the 197 supported draws, the additional 44 and 90 missing singIST values arose from nonfinite native permutation-null statistics. |
| `analysis/results/panel_archive_check/` | Checks of reconstructed errors on each of the three external cell splits using the coefficients archived before evaluation. |
| `logs/ipf-final-targeted-tests.log` | All five targeted IPF tests passed on the server. |
