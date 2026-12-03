args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) stop("Usage: Rscript calibration.R REQUEST.json RESPONSE.json", call. = FALSE)
location <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])))
required <- c("ggplot2", "jsonlite", "RColorBrewer")
missing <- required[!vapply(required, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing)) {
  stop("Missing R packages: ", paste(missing, collapse = ", "),
    ". See docs/visualization.md for dependency installation.", call. = FALSE)
}
suppressPackageStartupMessages(library(ggplot2))
sys.source(file.path(location, "theme.R"), envir = globalenv())

# Supplemental diagnostic. Python supplies the original Monte Carlo intervals.
request <- jsonlite::fromJSON(args[1])
d <- request$rows
d$metric <- factor(d$metric, levels = c("False-positive rate", "Interval coverage"),
                   labels = c("False-positive rate (5% nominal)", "Coverage (95% nominal)"))
scenario_levels <- c("No disease response", "Equal disease responses")
d$scenario <- factor(d$scenario, levels = c(intersect(scenario_levels, d$scenario), setdiff(unique(d$scenario), scenario_levels)))
benchmark <- unique(d[c("metric", "nominal")])
settings <- request$settings
palette_names <- sc_palette_names(settings)
colors <- sc_palette(levels(d$scenario), "scenario", palette_names)
offset <- position_dodge(width = if (length(unique(d$donors)) > 1) 0.28 * min(diff(sort(unique(d$donors)))) else .3)
figure <- ggplot(d, aes(donors, estimate, colour = scenario, shape = scenario, linetype = scenario)) +
  geom_hline(data = benchmark, aes(yintercept = nominal), colour = SC_NEUTRAL, linetype = "dotted", linewidth = .46) +
  geom_line(linewidth = .69, position = offset) +
  geom_errorbar(aes(ymin = lower, ymax = upper), width = .8, linewidth = .49, position = offset) +
  geom_point(size = 2.4, position = offset) +
  scale_colour_manual(values = colors, name = NULL) +
  scale_shape_discrete(name = NULL) +
  scale_linetype_discrete(name = NULL) +
  scale_x_continuous(breaks = sort(unique(d$donors))) +
  scale_y_continuous(labels = scales::label_percent(accuracy = 1)) +
  facet_wrap(~metric, scales = "free_y") +
  labs(x = "Donors per species arm", y = NULL) +
  theme_scdecode(settings$base_size) +
  theme(legend.position = "bottom", panel.grid.major.x = element_blank())
figure <- sc_labels(figure, settings, "Interior null calibration")

destinations <- unlist(request$outputs, use.names = TRUE)
save_calibration <- function() {
  temporary <- file.path(dirname(destinations), paste0(".", basename(destinations), ".", Sys.getpid()))
  on.exit(unlink(temporary), add = TRUE)
  for (i in seq_along(destinations)) {
    device <- switch(names(destinations)[i],
      pdf = if (capabilities("cairo")) grDevices::cairo_pdf else grDevices::pdf,
      svg = {
        if (!requireNamespace("svglite", quietly = TRUE)) stop("SVG export requires R package svglite.", call. = FALSE)
        svglite::svglite
      },
      png = if (requireNamespace("ragg", quietly = TRUE)) ragg::agg_png else grDevices::png,
      stop("Unrecognized output format.", call. = FALSE)
    )
    ggplot2::ggsave(temporary[i], plot = figure, device = device, width = settings$width,
      height = settings$height, units = "in", dpi = settings$dpi, bg = "white")
  }
  for (i in seq_along(destinations)) {
    if (!file.rename(temporary[i], destinations[i])) stop("Could not publish ", destinations[i], call. = FALSE)
  }
}
save_calibration()
packages <- c(required, "ragg", "svglite")
versions <- lapply(packages, function(p) {
  if (requireNamespace(p, quietly = TRUE)) as.character(utils::packageVersion(p)) else NULL
})
names(versions) <- packages
jsonlite::write_json(list(r = list(version = R.version.string, packages = versions),
  palette_names = palette_names, palettes = list(scenario = as.list(colors))), args[2], auto_unbox = TRUE, null = "null", pretty = TRUE)
