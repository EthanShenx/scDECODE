# Saved contrast diagnostics. No estimator or bootstrap is run here.

sc_plot_observed_reconstructed <- function(tables, meta, opts) {
  data <- sc_panel_table(
    tables, "reconstruction",
    c("coordinate", "source", "observed", "reconstructed", "baseline", "panel", "independent")
  )
  validated <- as.logical(data$independent)
  data <- data[!is.na(validated) & validated & is.finite(data$observed) &
                 is.finite(data$reconstructed), , drop = FALSE]
  if (!nrow(data)) stop("No compatible independent reporter measurements and predictions were saved.", call. = FALSE)
  if (!identical(opts$view, "all-sources") && any(data$source == "overall")) {
    data <- data[data$source == "overall", , drop = FALSE]
  }
  data$source <- sc_panel_source(data$source)
  panel_labels <- c(faithful = "Attribution only", reconstruction = "Reconstruction only",
                    joint = "Joint candidate", "selected panel" = "Gene panel")
  code <- unname(panel_labels[tolower(data$panel)])
  data$panel <- ifelse(is.na(code), as.character(data$panel), code)
  data$improvement <- sc_panel_optional(data, "improvement", NA_real_)
  curves <- rbind(
    transform(data, series = "Gene-panel prediction", predicted = reconstructed),
    transform(data[is.finite(data$baseline), , drop = FALSE], series = "Design baseline", predicted = baseline)
  )
  curves$series <- factor(curves$series, levels = c("Gene-panel prediction", "Design baseline"))
  guides <- unique(data[is.finite(data$improvement), c("comparison", "panel", "source", "improvement"), drop = FALSE])
  if (nrow(guides)) {
    groups <- interaction(guides$comparison, guides$panel, guides$source, drop = TRUE)
    guides <- guides[!(duplicated(groups) | duplicated(groups, fromLast = TRUE)), , drop = FALSE]
  }
  guides$label <- if (nrow(guides)) {
    paste(scales::label_percent(accuracy = .1)(guides$improvement), "error reduction")
  } else character()
  # Limits are shared across both axes so the identity line retains a 45° slope.
  limits <- range(c(0, curves$observed, curves$predicted), finite = TRUE)
  pad <- max(diff(limits) * .07, 1e-6)
  limits <- limits + c(-pad, pad)
  p <- ggplot(curves, aes(observed, predicted, color = series, shape = series)) +
    geom_abline(slope = 1, intercept = 0, color = SC_NEUTRAL, linetype = "dashed", linewidth = .48) +
    geom_segment(data = data[is.finite(data$baseline), , drop = FALSE],
                 aes(x = observed, xend = observed, y = baseline, yend = reconstructed),
                 inherit.aes = FALSE, color = SC_NEUTRAL, alpha = .24, linewidth = .42) +
    geom_point(size = 2.2) +
    geom_text(data = guides, aes(x = -Inf, y = Inf, label = label), inherit.aes = FALSE,
              hjust = -.04, vjust = 1.15, colour = "black", size = sc_text_size(opts)) +
    scale_color_manual(values = sc_colors(meta, "reporter_series", levels(curves$series), opts), name = NULL) +
    scale_shape_manual(values = c("Gene-panel prediction" = 16, "Design baseline" = 1), name = NULL) +
    scale_x_continuous(n.breaks = 4) +
    scale_y_continuous(n.breaks = 4) +
    coord_equal(xlim = limits, ylim = limits, expand = FALSE) +
    theme_scdecode(opts$base_size) +
    labs(x = "Observed", y = "Predicted")
  facets <- c(if(length(unique(data$comparison)) > 1L) "comparison", "panel",
              if(length(unique(data$source)) > 1L || !identical(unique(data$source), "Overall")) "source")
  p <- p + facet_wrap(facets)
  sc_labels(p, opts, "Held-out reporter discordance")
}
