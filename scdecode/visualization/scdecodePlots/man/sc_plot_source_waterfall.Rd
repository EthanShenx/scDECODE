\name{sc_plot_source_waterfall}
\alias{sc_plot_source_waterfall}
\alias{source-waterfall}
\title{Source contribution waterfall}
\description{
Follow the running sum of source contributions to squared discordance.
}
\details{
Population fits show the five Hellinger contributions and their total.
Partially identified contributions display individual fitted bounds. See
\link{sc_plot_population_decomposition} for the population interpretation.

For the moment fit, an upward step increases the running sum and a downward step offsets it. The
last bar is the total when all five sources are present, or a subtotal for the
displayed estimates. A multiplication sign marks an unavailable estimate.
}
\keyword{hplot}
