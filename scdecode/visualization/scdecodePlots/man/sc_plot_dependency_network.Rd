\name{sc_plot_dependency_network}
\alias{sc_plot_dependency_network}
\alias{dependency-network}
\title{Gene dependence discordance}
\description{
Inspect gene pairs contributing to differences in within-subtype coexpression.
}
\details{
Each edge joins an evaluated gene pair. Overall edge color shows its
nonnegative contribution to squared discordance. Source-specific edge color
shows a signed contribution. Width gives the saved magnitude. Node size reflects absolute gene
attribution and can use the whole-comparison estimate when no local estimate
exists. Nodes without a direct estimate use a fixed size.
}
\keyword{hplot}
