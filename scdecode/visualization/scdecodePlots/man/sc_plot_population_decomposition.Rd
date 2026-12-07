\name{sc_plot_population_decomposition}
\alias{sc_plot_population_decomposition}
\alias{population-decomposition}
\alias{sc_plot_population_source_forest}
\alias{sc_plot_population_source_waterfall}
\alias{sc_plot_population_source_heatmap}
\title{Donor-standardized population discrepancy}
\description{
Population plots display contributions to squared Hellinger distance between
the two species' transported disease responses. Count fits report abundance
between cell types and within types, mean expression, within-gene variability
and shape, and gene--gene joint expression. Historical fits display their
saved expression terms.
}
\details{
The decomposition displays component estimates, subtotals and the total.
The forest displays the individual source contributions. A point locates an
identified amount, a line spans a fitted range, and a dash marks an unavailable
value. The donor panel gives the indicated confidence family. A share is a
percentage of the total in the same comparison, mapping and fitted law.

The waterfall accumulates point-identified contributions when the full
partition is available. For incomplete selections and partially identified
fits it displays each fitted component individually. Bounds
from different rows can attain their endpoints under different assignments.

The heatmap locates each fitted contribution by cell type or aligned state.
At state level the occupancy column gives the entire contribution from that
state's abundance. Separate panels label candidate mappings and lower and
upper fitted bounds. All tiles share the same Hellinger scale.
}
\keyword{hplot}
