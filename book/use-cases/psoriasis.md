# Psoriasis in human and mouse skin

Does the change in skin cell composition after imiquimod treatment in mice
resemble the change in human psoriasis? Use the three figures below to
trace a cross-species difference back to the sampled cells.

## Count the independent samples

The human data come from [GSE162183](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE162183)
and the mouse data from [GSE165021](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE165021).
The comparison used 38 molecular orthologs.

| Species | Control | Disease or treatment | Captured cells across both arms |
| --- | --- | --- | ---: |
| Human | 3 healthy donors | 3 lesional donors | 18,886 |
| Mouse | 2 sham pools | 2 imiquimod pools | 31,897 |

Each mouse pool contributes one independent measurement. The small number
of units limits this example to a **descriptive comparison**. The cell
counts cannot substitute for independent donors.

## Compare the keratinocyte fractions

![Captured cell-type fractions for each human donor and mouse pool. Keratinocyte fractions vary across lesional donors.](../../docs/gallery/psoriasis/replicate-composition/landscape/cell-composition.png)

In human samples the mean keratinocyte fraction fell from 34.9% to 31.5%.
In mice it fell from 38.7% to 11.3%. Both shifts point in the same direction,
but the mouse shift is much larger. Skin site, collection and cell capture
can all affect these fractions.

## Read the size of the difference

![The waterfall attributes 4.687 of 8.375 units of squared discordance to cell-type composition.](../../docs/gallery/psoriasis/figures/decomposition/source-waterfall.png)

At the balanced reference, cell-type composition accounts for **4.687 of
8.375** units of squared discordance, about 56%. This fraction describes
the estimated difference under the fitted metric. It cannot establish a
causal mechanism.

## Locate the largest contribution

![The keratinocyte row has the largest value in the cell-type composition column of the source heatmap.](../../docs/gallery/psoriasis/figures/decomposition/cell-type-source-heatmap.png)

Read down the composition column. Keratinocytes contribute 3.80 of the 4.69
units in that column. This connects the largest step in the waterfall to
the shift in captured cells seen in the first figure.

See the [full figure gallery](https://github.com/EthanShenx/scDECODE#scsaid-psoriasis-case-study)
and [cohort preparation notes](https://github.com/EthanShenx/scDECODE/blob/main/docs/research.md#psoriasis-feasibility-cohort).
The demo archive contains synthetic data only.
