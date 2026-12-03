\name{sc_plot_dependency_network}
\alias{sc_plot_dependency_network}
\alias{dependency-network}
\title{Gene dependence discordance}
\description{
Inspect gene pairs contributing to differences in within-state coexpression.
}
\details{
Each edge joins an evaluated gene pair. Color gives its signed contribution
and width gives its saved magnitude. Node size reflects absolute gene
attribution and can use the whole-comparison estimate when no local estimate
exists. Nodes without a direct estimate use a fixed size. Shape indicates
panel membership.
}
\keyword{hplot}
