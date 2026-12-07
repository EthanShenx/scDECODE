# Changelog

## Unreleased

- Population fits now work with the built-in waterfall, forest and cell-type
  heatmap in Python and R. Forest and overview plots support fitted shares and
  either donor interval family. Heatmaps show aligned subtypes and bounds for
  each mapping. Waterfalls accumulate contributions when all terms are identified.

- The primary population decomposition keeps both abundance terms and divides expression
  into mean, within-gene variability and shape, and gene–gene joint interactions by
  orthogonal projection on the measured count support. The five contributions sum to
  the full Hellinger discrepancy. Transcript-depth increments remain in a separate table.

- Made discrepancy decomposition the primary population-fit report. It gives
  component magnitudes, shares of total discrepancy, donor intervals and a
  breakdown by mapping, cell type and state. The CLI prints the quantitative
  hierarchy for fits and simulations.

- Added mass-conserving optimization over finer annotations. The fit saves
  feasible endpoint decompositions and numerical certificates for the total,
  both occupancy components, molecular discrepancy and the signed source contrast.
- Guarded the reported source decision against unobserved donor profiles.
  Output includes the nominal paired-donor interval, the distribution-free
  sign check and the sensitivity to exceptional donor trajectories.
- Retained one- and two-transcript information in libraries below the requested
  assay depth. Candidate deeper laws must reproduce the measured lower-depth
  laws under thinning. Incompatible empirical constraints are flagged.

- Made the donor-standardized labelled Hellinger comparison the default for raw UMI
  analyses in the CLI and Python. Set `"method": "moment"` in historical fit
  configurations to reproduce the five-source estimator.
- Automatic correspondence pools native states at the finest common annotation
  grouping compatible with independent anchors, then bounds attribution over
  finer assignments that can change by condition and molecular outcome.
- Added paired-donor inference for occupancy minus molecular discrepancy at common
  resolution, with a finite-sample fallback and separately reported distribution-free bounds.
- Count every cell passing fixed occupancy QC toward abundance. Cells below the
  molecular depth contribute state-specific missing mass to the molecular bounds.

- Standardized the two cell annotation levels as Cell type and Subtype. Named
  contexts have separate color legends across Python and R figures, including
  filtered plots and Plot Studio.
- Added public Python functions for AnnData preparation, reference sensitivity,
  donor bootstrap inference, gene attribution and evaluation of supplied gene sets.
- Removed automatic gene panel selection from the analysis workflow.
- Ranked gene responses within matched cell types and subtypes by the difference
  between species' disease-minus-control changes. The mean and variability
  views display signed estimates for each species on the corresponding scale.
- Added HDF5 checkpoints for resuming donor-level calculations and fitted comparisons.
- Added individual figure functions under `scdecode.pl` and a stepwise notebook tutorial.

## 0.3.0

- Added installation and runtime diagnostics, input validation, and progress
  logs to the CLI.
- Added reproducible Python, R, and optional Rust environments and automated
  package and workflow checks.
- Added a redistributable example dataset, an executed tutorial, and a gallery
  rendered from the example fit.

## 0.2.1

- Standardized figure typography and categorical palettes. Improved label
  spacing across the 23 R plot types and the supplemental calibration figure.

## 0.2.0

- Added an R visualization backend for saved scDECODE analyses.

## 0.1.0

- Introduced donor-level cross-species calibration, exact source decomposition,
  gene attribution, and independent reporter evaluation.
