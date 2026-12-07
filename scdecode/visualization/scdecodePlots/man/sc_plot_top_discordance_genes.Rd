\name{sc_plot_top_discordance_genes}
\alias{sc_plot_top_discordance_genes}
\alias{top-discordance-genes}
\title{Within-subtype disease responses by gene}
\description{
Compare fitted disease-minus-control changes in mean normalized expression within matched cell types and subtypes. The variability view compares changes in log standard deviation.
}
\details{
Each row is one gene, cell type and subtype. For each comparison, the figure ranks rows by the absolute difference between the two species' responses and displays the signed response in each species and their signed difference. Exact ties between the two species' responses have a difference of zero and are omitted. Positive values in the species columns indicate an increase in the measured quantity. Cell-type and subtype abundance do not enter the ranking.
The two leftmost columns identify Cell type (square) and Subtype (circle). Their legends name the categories. Read across from the gene name to see the two species responses and their difference.
Each heatmap entry gives the signed molecular response or the difference between species.
}
\keyword{hplot}
