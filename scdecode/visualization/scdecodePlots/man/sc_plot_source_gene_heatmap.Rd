\name{sc_plot_source_gene_heatmap}
\alias{sc_plot_source_gene_heatmap}
\alias{source-gene-heatmap}
\title{Gene contributions to tissue discordance}
\description{
Compare signed source contributions across genes in the fitted comparison.
}
\details{
Each entry is a contribution to tissue-level squared discordance, weighted
by captured cell abundance. The sign describes reinforcement or cancellation
of that discordance. Read across a row to see which sources contribute. Gray marks
unavailable estimates. The separate occupancy row, when present, accounts for coordinates
without a gene owner.
}
\keyword{hplot}
