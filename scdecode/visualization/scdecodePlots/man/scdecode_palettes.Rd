\name{scdecode_palettes}
\alias{scdecode_palettes}
\title{Choose figure colors}
\description{
Select a named RColorBrewer palette for scDECODE figures. Call
\code{RColorBrewer::display.brewer.all()} in R to see the available swatches.
}
\details{
The default categorical palette is Dark2. On signed heatmaps, RdBu places
blue at the negative end, a light color at zero, and red at the positive
end. Blues encodes unsigned magnitudes from light to dark.

Pass \code{--palette Set2} to \code{scdecode plot} to use Set2 across
scales. The options \code{--categorical-palette}, \code{--diverging-palette}
and \code{--sequential-palette} override individual scales. Each accepts
any palette named in \code{RColorBrewer::brewer.pal.info}. The Python
\code{plot()} interface accepts the same options with underscores between
words. Signed heatmaps place zero at the middle of the selected scale;
use the legend to read the sign when choosing a new palette.
}
\keyword{color}
