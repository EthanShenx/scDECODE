# IPF benchmark results

The frozen benchmark compares end-stage human IPF with day-14 bleomycin lung injury in mice. Adams and Strunz supplied discovery data. Habermann and young Truchi mice supplied independent measurements. Every analysis ran on the designated server under `$SCDECODE_IPF_ROOT`. [Frozen protocol](ipf-benchmark-protocol.md) · [Implementation and calibration](ipf-benchmark-implementation.md)

## Independent pathway ranking

All four methods ranked all 49 eligible Hallmarks in both eligible cell types. The target was the absolute difference between the signed human and mouse disease responses measured in independent donors. Accuracy was Spearman correlation within each cell type, with equal weight for the two cell types.

| Discovery method | Macrophages | Vascular endothelium | Mean accuracy | scDECODE improvement and simultaneous interval |
|---|---:|---:|---:|---|
| scDECODE | 0.466 | 0.003 | 0.234 | |
| CAMO | 0.114 | −0.163 | −0.025 | +0.259 [−0.073, 0.346] |
| singIST | −0.051 | 0.150 | 0.050 | +0.185 [−0.154, 0.370] |
| Direct donor pseudobulk | −0.073 | 0.030 | −0.021 | +0.256 [−0.079, 0.443] |

**The observed ordering favors scDECODE. The registered superiority criterion failed.** All three paired intervals include zero, and pre-unblinding simulations showed undercoverage. The scDECODE signal was concentrated in macrophages. Within each cell type, its five highest-ranked pathways had zero overlap with the five highest external targets. The blocked donor-label permutation gave an upper-tail probability of 0.196 for scDECODE's macro-average accuracy.

The effective human discovery sample consisted of 27 IPF and seven controls after covariate overlap. The young mouse replication sample contained three injured and three control mice. Omitting any one mouse violated the minimum donor count. The scDECODE lead persisted in each single-human-donor deletion. In a separate fully adjusted Habermann sensitivity, age overlap was confined to one age, where the available case and control had different sex. The frozen rule therefore yielded no estimable fully adjusted human contrast.

## Biological replication

The signed gap is the human disease response minus the mouse disease response. A negative gap indicates a larger increase, or a smaller decrease, in mice. The discovery readout uses single-cell normalized means, and replication uses log2(CPM + 1) from donor pseudobulks. The replication intervals account for the three frozen nominations.

| Frozen pathway and cell type | Discovery gap | External gap | External simultaneous interval |
|---|---:|---:|---:|
| Angiogenesis in macrophages | −0.260 | −0.243 | [−0.667, 0.181] |
| Pancreas beta cells Hallmark in vascular endothelium | +0.207 | +0.195 | [−0.097, 0.487] |
| Complement in macrophages | −0.142 | −0.195 | [−0.435, 0.045] |

**All three directions replicated. None met the materiality rule.** The protocol required the interval to lie beyond a signed difference of +0.25 or −0.25 in the predicted direction. Under the registered uncertainty rules, all 98 response-pattern assignments remained unresolved. They still contributed to the continuous ranking. The pancreas beta cells label names a gene set measured in endothelial cells.

**Complement had independent tissue-level support.** In a separate spatial study we pooled counts from pathology-annotated regions by biological donor and recalculated the three frozen signatures. The study contributed four human IPF and four control donors, and six injured and three control mice at each of two time points. All registered genes from the three signatures were assayed. The complement change was −0.059 in human tissue, +0.929 in mouse tissue at day 7 and +0.431 in mouse tissue at day 21. Both human-minus-mouse differences had the predicted sign and excluded zero after adjustment across six contrasts. [Franzen et al.](https://doi.org/10.1038/s41588-024-01819-2)

| Frozen signature in mixed-cell tissue | Human minus mouse, day 7 | Human minus mouse, day 21 |
|---|---:|---:|
| Angiogenesis | −0.490 [−1.277, 0.296] | +0.268 [−0.513, 1.048] |
| Pancreas beta cells | −0.442 [−1.102, 0.218] | −0.119 [−0.567, 0.329] |
| Complement | −0.988 [−1.383, −0.593] | −0.490 [−0.884, −0.097] |

The spatial study's published regional effects also yielded the predicted complement sign at both mouse time points over 103 of its 109 registered genes. The published angiogenesis effects had the opposite direction at both times over 21 of 22 genes, and the 12-gene pancreas beta cells signature changed direction across times. The publication-based estimate and raw-count reconstruction use the same external study. The spatial assay measures mixed-cell regions, with no independent day-14 macrophage-specific measurement. Published CTHRC1 imaging corroborates fibroblast localization in both species. Fibroblasts lacked sufficient mouse discovery controls for this benchmark. [Franzen et al.](https://doi.org/10.1038/s41588-024-01819-2) · [Tsukui et al.](https://doi.org/10.1038/s41467-020-15647-5)

## Agreement and sensitivity

Macrophage rank agreement between scDECODE and CAMO was 0.179, and agreement with singIST was −0.152. In vascular endothelium those values were 0.042 and 0.139. Discovery-donor calibration showed that shared donor noise could generate spurious positive rank agreement. The evidence supports reporting these correlations descriptively.

Five macrophage and seven endothelial pathways had a measurable external response in both species. On this small subset, the scDECODE conserved-response ordering correlated −0.600 and −0.643 with native CAMO concordance, and −0.800 and −0.768 with singIST closeness to full recapitulation, respectively. The direct donor ranking correlated +0.700 and +0.643 with scDECODE.

All 200 paired discovery-donor refits finished. Three draws lacked sufficient covariate overlap. With the point-analysis pathway list held fixed, the descriptive intervals for macro-average rank agreement with scDECODE were −0.145 to +0.295 for CAMO (197 valid draws), −0.173 to +0.252 for singIST (190) and +0.025 to +0.542 for direct pseudobulk (197). Allowing the common scorable set to vary gave 197 valid singIST comparisons and an interval of −0.172 to +0.255. The median accuracy against the fixed external ranking across these refits was 0.155 for scDECODE, −0.034 for CAMO, 0.060 for singIST and 0.024 for pseudobulk. Formal consistency with both earlier packages was unsupported.

Using the same CPM normalization depth for scDECODE and pseudobulk gave scDECODE a mean external accuracy of 0.233. Changing the shared control reference altered its mean-pathway scores by at most 6.3 × 10⁻¹⁶. Using aged Truchi mice gave scDECODE an accuracy of −0.065. In the Aran sensitivity restricted to commonly measured features, 43 macrophage pathways were estimable. Direct pseudobulk scored 0.463 and scDECODE scored 0.210 on this narrower target.

## Held-out gene-panel prediction

The frozen decoders reconstructed responses in six unmeasured reporter genes across two modules, collagen matrix and lysosome. Within each new donor and cell type, panel genes and reporters were measured on disjoint cell aliquots. Every selector received the same gene budget and decoder specification. Smaller squared error means better reconstruction of the human–mouse reporter contrast.

| Selector | 5 genes | 10 genes (primary) | 20 genes | Ten-gene error difference versus scDECODE and simultaneous interval |
|---|---:|---:|---:|---|
| scDECODE | 2.998 | 2.782 | 2.488 | |
| Direct donor pseudobulk | 3.313 | 2.460 | 3.795 | −0.321 [−1.845, 2.124] |
| CAMO-derived | 1.471 | 3.605 | 3.248 | +0.824 [−1.964, 3.322] |
| singIST-derived | 1.634 | 2.576 | 3.947 | −0.206 [−1.690, 0.721] |
| Design only | 2.147 | 2.147 | 2.147 | −0.635 [−1.933, 0.544] |

**The ten-gene scDECODE panel had 29.6% higher error than the design-only predictor.** Of the 100 expression-matched random panels, 82 had lower error than scDECODE. Their median error was 1.873. Each of the four paired comparisons had 2,000 valid replication-donor resamples. All intervals include zero, and interval calibration failed under skewed unequal variance. These cohorts provide no evidence of general panel superiority.

The scDECODE ten-gene gain over design only was +2.2% and −18.0% on the two alternate cell splits, compared with −29.6% on the primary split. The direct and singIST-derived ten-gene panels had lower errors than scDECODE on all three splits. An independent calculation using the locked coefficients reproduced the reported errors for all four selectors, three budgets and three splits to within 5 × 10⁻¹⁵. The archive includes donor-level residual prediction errors and separate errors for reporter means, variability and dependence.

Each selector was also refit on the same 200 discovery-donor resamples. scDECODE could select ten genes on 153 draws. Each comparator could select ten on 197. Across the 150 draws feasible for all four methods, the average pairwise Jaccard overlap of the selected genes was 0.3001 for scDECODE, 0.2994 for pseudobulk, 0.0961 for CAMO and 0.0766 for singIST. These values describe how often a selector recovers the same genes as the discovery donors change. The held-out errors above measure prediction in new donors.

## Server outputs

The analysis root is `$SCDECODE_IPF_ROOT`. The final report and decision records are under `analysis/results/`.

The scheduler marked the final stability and report jobs complete. All 148 result files passed checksum verification. The SHA-256 of `SHA256SUMS` is `58752ede0af4f9245484032c35ab63a605a44eea53535078db66aa1c57a2306e`. Each of the five PDFs and matching PNGs passed automated layout checks on the server. Automatic approval review blocked exporting figure previews for local visual inspection.

| Under `analysis/results/` | Contents |
|---|---|
| `benchmark-report.md`, `decisions.json`, `SHA256SUMS` | Generated report, machine-readable decisions and checksums. |
| `figures/` | The five registered figures in PDF and PNG, and a verification receipt for all ten files. |
| `rankings/` | External target rankings, paired comparisons, method agreement, and accuracy by response pattern. |
| `orthogonal/` | Spatial gene coverage, publication-based directional checks and donor-level tissue contrasts. |
| `panels/`, `panels_split_44/`, `panels_split_45/` | Held-out error, paired comparisons, donor support and results for two alternate aliquot splits. |
| `discovery_stability/`, `panel_stability/` | Paired discovery-donor refits, selector feasibility and gene-level selection frequencies. |
| `aged/`, `aran/`, `aran_common/`, `clinical/`, `smoking/`, `normalization/`, `reference/` | Registered sensitivity analyses and support diagnostics. |
