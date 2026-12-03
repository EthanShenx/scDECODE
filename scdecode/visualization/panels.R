# Held-out attribution and reconstruction trade-off.

sc_panel_table <- function(tables, tag, required) {
  data <- tables[[tag]]
  if (!is.data.frame(data) || !nrow(data)) {
    stop(sprintf("Saved plotting table '%s' contains no applicable records.", tag), call. = FALSE)
  }
  missing <- setdiff(required, names(data))
  if (length(missing)) {
    stop(sprintf("Table '%s' is missing %s.", tag, paste(missing, collapse = ", ")), call. = FALSE)
  }
  if (!"comparison" %in% names(data)) data$comparison <- "Comparison"
  data
}

sc_panel_source <- function(values) {
  labels <- c(overall = "Overall", total = "Overall", global = "Global panel",
              composition = "Cell type", state = "Cell state", mean = "Mean expression",
              variability = "Marginal variability", dependence = "Gene dependence")
  result <- unname(labels[tolower(values)])
  result[is.na(result)] <- values[is.na(result)]
  result
}

sc_panel_optional <- function(data, field, default) {
  if (field %in% names(data)) data[[field]] else rep(default, nrow(data))
}

sc_panel_shapes <- function(values) {
  keys <- unique(as.character(values))
  symbols <- c(16:18, 15, 3, 8, 0:2, 4:7, 9:14, 19:25)
  setNames(rep(symbols, length.out = length(keys)), keys)
}

sc_plot_attribution_reconstruction_pareto <- function(tables, meta, opts) {
  data <- sc_panel_table(tables, "panel_pareto", c("panel", "size", "coverage", "improvement", "kind"))
  data <- data[is.finite(data$coverage) & is.finite(data$improvement), , drop = FALSE]
  if (!nrow(data)) stop("No panel has both direct coverage and a reporter reconstruction estimate.", call. = FALSE)
  data$phase <- as.character(sc_panel_optional(data, "phase", "Evaluation phase unspecified"))
  data$phase[is.na(data$phase)] <- "Evaluation phase unspecified"
  data$phase <- unname(ifelse(data$phase == "heldout", "Independent holdout",
                              ifelse(data$phase == "tuning", "Tuning evaluation", data$phase)))
  kinds <- c(faithful = "Attribution only", attribution = "Attribution only",
             reconstruction = "Reconstruction only", joint = "Joint candidate")
  show_kind <- function(keys) {
    display <- unname(kinds[tolower(keys)])
    ifelse(is.na(display), keys, display)
  }
  data$lower <- sc_panel_optional(data, "lower", NA_real_)
  data$upper <- sc_panel_optional(data, "upper", NA_real_)
  marked <- as.logical(sc_panel_optional(data, "pareto", NA))
  frontier <- data[!is.na(marked) & marked, , drop = FALSE]
  intervals <- data[is.finite(data$lower) & is.finite(data$upper), , drop = FALSE]
  colors <- sc_colors(meta, "kind", data$kind)
  multiple_comparisons <- length(unique(data$comparison)) > 1L
  p <- ggplot(data, aes(coverage, improvement)) +
    geom_hline(yintercept = 0, color = SC_NEUTRAL, linetype = "dashed", linewidth = .42) +
    geom_errorbar(data = intervals, aes(ymin = lower, ymax = upper, color = kind),
                  width = .018, linewidth = .48, show.legend = FALSE) +
    geom_point(data = frontier, aes(size = size), shape = 21, color = "black",
               stroke = 1.6, fill = NA, show.legend = FALSE) +
    geom_point(aes(size = size, color = kind, shape = kind), alpha = .85) +
    scale_color_manual(values = colors, labels = show_kind, name = "Panel criterion") +
    scale_shape_manual(values = sc_panel_shapes(data$kind), labels = show_kind, name = "Panel criterion") +
    scale_size_continuous(name = "Genes", range = c(2.6, 5.5)) +
    scale_x_continuous(labels = scales::label_percent(accuracy = 1),
                       breaks = seq(0, 1, .2), expand = expansion(mult = c(.025, .04))) +
    scale_y_continuous(labels = scales::label_percent(accuracy = 1)) +
    expand_limits(x = c(0, 1), y = 0) +
    theme_scdecode(opts$base_size) +
    labs(x = "Direct molecular discordance retained",
         y = "Reporter error reduction versus design baseline")
  if (multiple_comparisons || length(unique(data$phase)) > 1L) {
    p <- p + if (multiple_comparisons) facet_wrap(vars(comparison, phase)) else facet_wrap(vars(phase))
  }
  phase <- if (!multiple_comparisons && length(unique(data$phase)) == 1) unique(data$phase) else NULL
  note <- c(phase, if (nrow(frontier)) "Rings mark Pareto-optimal panels.")
  sc_labels(p, opts, "Attribution and reconstruction trade-off", caption = paste(note, collapse = ". "))
}
