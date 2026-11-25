# Figure families for minimal panels and gene-selection stability.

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

sc_panel_coverage_measure <- function(value) {
  labels <- c(direct = "Direct molecular coverage", molecular = "Direct molecular coverage",
              whole = "Whole-contrast coverage", reconstruction = "Reporter error reduction")
  display <- unname(labels[tolower(value)])
  display[is.na(display)] <- value[is.na(display)]
  display
}

sc_plot_panel_size_coverage <- function(tables, meta, opts) {
  data <- sc_panel_table(tables, "panel_coverage", c("size", "coverage", "source", "method"))
  data$measure <- sc_panel_coverage_measure(sc_panel_optional(data, "measure", "direct"))
  data$source <- sc_panel_source(data$source)
  data$method <- as.character(data$method)
  data$stage <- sc_panel_optional(data, "stage", NA_character_)
  data$context <- ifelse(is.na(data$stage) | !nzchar(data$stage), data$source,
                         paste(data$source, data$stage, sep = " / "))
  width <- if (is.null(opts$width)) 7.8 else opts$width
  columns <- min(3, max(1, floor(width / 2.4)))
  width_letters <- max(17, floor(10 * width / columns))
  analysis <- ifelse(is.na(data$stage) | !nzchar(data$stage), data$comparison,
                     paste(data$comparison, data$stage, sep = ", "))
  analyses <- unique(analysis)
  identifiers <- if (length(analyses) <= 26) LETTERS[seq_along(analyses)] else seq_along(analyses)
  names(identifiers) <- analyses
  measure <- ifelse(grepl("^Direct", data$measure), "",
                    sub(" coverage$| error reduction$", "", data$measure))
  facet <- ifelse(nzchar(measure), paste0(data$source, " (", measure, ")"), data$source)
  if (length(analyses) > 1) facet <- paste(identifiers[analysis], facet)
  data$facet <- factor(facet, levels = unique(facet))
  data$lower <- sc_panel_optional(data, "lower", NA_real_)
  data$upper <- sc_panel_optional(data, "upper", NA_real_)
  limits <- c("threshold", "ceiling")
  guide <- lapply(limits, function(field) {
    data$value <- sc_panel_optional(data, field, NA_real_)
    subset <- data[is.finite(data$value), c("facet", "value"), drop = FALSE]
    subset$guide <- rep(field, nrow(subset))
    unique(subset)
  })
  guides <- do.call(rbind, guide)
  # Connect only saved curves with one estimate per size. Candidate panels with
  # equal size are separate choices, so they remain individual points.
  groups <- interaction(data$comparison, data$context, data$measure, data$method, drop = TRUE)
  data$segment <- groups
  curve <- do.call(rbind, lapply(split(data, groups), function(part) {
    part[!anyDuplicated(part$size) & nrow(part) > 1L & is.finite(part$coverage), , drop = FALSE]
  }))
  ribbon <- curve[is.finite(curve$lower) & is.finite(curve$upper), , drop = FALSE]
  colors <- sc_colors(meta, "method", data$method)
  p <- ggplot(data, aes(size, coverage, color = method)) +
    geom_hline(data = guides, aes(yintercept = value, linetype = guide),
               inherit.aes = FALSE, color = SC_NEUTRAL, linewidth = .4)
  if (nrow(ribbon)) {
    p <- p + geom_ribbon(data = ribbon, aes(ymin = lower, ymax = upper, group = segment, fill = method),
                         alpha = .13, colour = NA, show.legend = FALSE) +
      scale_fill_manual(values = colors)
  }
  p <- p +
    geom_line(data = curve, aes(group = segment, linetype = method), linewidth = .75,
              na.rm = TRUE, show.legend = FALSE) +
    geom_point(aes(shape = method), size = 2.4, na.rm = TRUE) +
    scale_color_manual(values = colors, name = NULL) +
    scale_linetype_manual(values = c(setNames(rep(c("solid", "longdash", "twodash"), length.out = length(colors)),
                                                names(colors)), threshold = "dashed", ceiling = "dotted"),
                          breaks = c("threshold", "ceiling"),
                          labels = function(keys) {
                            ifelse(keys == "threshold", "Target", ifelse(keys == "ceiling", "Ceiling", keys))
                          }, name = NULL) +
    scale_shape_manual(values = sc_panel_shapes(data$method), name = NULL) +
    scale_x_continuous(breaks = function(x) unique(round(pretty(x)))) +
    scale_y_continuous(n.breaks = 3L, labels = scales::label_percent(accuracy = 1)) +
    facet_wrap(vars(facet), scales = "free", ncol = columns, labeller = label_wrap_gen(width_letters)) +
    theme_scdecode(opts$base_size) +
    theme(legend.position = "bottom", legend.box = "vertical",
          strip.text = element_text(lineheight = .92)) +
    labs(x = "Genes", y = if (all(grepl("^Direct|^Whole", data$measure))) "Coverage" else "Fraction")
  context <- if (length(analyses) > 1) {
    paste(sprintf("%s %s.", identifiers, sub(", Descriptive fitted comparison$", "", analyses)), collapse = " ")
  } else NULL
  sc_labels(p, opts, "Gene-panel size and coverage", caption = context)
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

sc_plot_source_panel_upset <- function(tables, meta, opts) {
  table <- sc_panel_table(tables, "panel_membership", c("source", "gene", "global"))
  table$source <- sc_panel_source(table$source)
  add_global <- !identical(opts$view, "source-only")
  if (add_global && any(table$global %in% TRUE)) {
    overlay <- unique(table[table$global %in% TRUE, c("comparison", "gene"), drop = FALSE])
    overlay$source <- "Global panel"
    overlay$global <- TRUE
    table <- rbind(table[, names(overlay)], overlay)
  }
  if (!add_global) table <- table[is.na(table$source) | table$source != "Global panel", , drop = FALSE]
  table <- unique(table[!is.na(table$source) & !is.na(table$gene) & nzchar(table$gene),
                        c("comparison", "source", "gene"), drop = FALSE])
  if (!nrow(table)) stop("No source-specific panel membership remains after filtering.", call. = FALSE)
  source_levels <- unique(c(sc_panel_source(c("composition", "state", "mean", "variability", "dependence", "global")),
                            sort(unique(table$source))))
  source_levels <- source_levels[source_levels %in% table$source]
  source_positions <- setNames(-seq_along(source_levels), source_levels)

  membership <- lapply(split(table, table$comparison), function(part) {
    signatures <- vapply(split(part$source, part$gene), function(gene_sources) {
      paste(which(source_levels %in% gene_sources), collapse = ",")
    }, character(1L))
    counts <- sort(base::table(signatures), decreasing = TRUE)
    keys <- names(counts)
    index <- seq_along(keys)
    totals <- data.frame(comparison = part$comparison[1], intersection = index,
                         count = as.numeric(counts), track = "Genes")
    grid <- expand.grid(intersection = index, position = seq_along(source_levels))
    grid$comparison <- part$comparison[1]
    grid$track <- "Panel membership"
    grid$active <- vapply(seq_len(nrow(grid)), function(i) {
      grid$position[i] %in% as.integer(strsplit(keys[grid$intersection[i]], ",", fixed = TRUE)[[1]])
    }, logical(1L))
    active <- grid[grid$active, , drop = FALSE]
    bars <- do.call(rbind, lapply(split(active, active$intersection), function(group) {
      data.frame(comparison = group$comparison[1], intersection = group$intersection[1],
                 ymin = -max(group$position), ymax = -min(group$position), track = "Panel membership")
    }))
    list(totals = totals, grid = grid, bars = bars)
  })
  collect <- function(name) do.call(rbind, lapply(membership, function(part) part[[name]]))
  order_tracks <- function(data) {
    data$track <- factor(data$track, levels = c("Genes", "Panel membership"))
    data
  }
  totals <- order_tracks(collect("totals"))
  membership_grid <- order_tracks(collect("grid"))
  bars <- order_tracks(collect("bars"))
  color <- SC_BLUE
  breaks <- function(limits) {
    if (max(limits) < .6) unname(source_positions) else {
      values <- pretty(c(0, max(limits)), n = 3)
      values[values >= 0 & values == round(values)]
    }
  }
  display_labels <- function(values) {
    known <- values %in% source_positions & values < 0
    labels <- format(values, trim = TRUE)
    labels[known] <- names(source_positions)[match(values[known], source_positions)]
    labels
  }
  p <- ggplot(totals, aes(intersection, count)) +
    geom_col(width = .6, fill = color) +
    geom_text(aes(label = count), vjust = -.58, size = sc_text_size(opts)) +
    geom_point(data = membership_grid, aes(intersection, -position), inherit.aes = FALSE,
               color = SC_NEUTRAL, alpha = .32, size = 1.8) +
    geom_segment(data = bars, aes(x = intersection, xend = intersection, y = ymin, yend = ymax),
                 inherit.aes = FALSE, color = color, linewidth = .75) +
    geom_point(data = membership_grid[membership_grid$active, , drop = FALSE],
               aes(intersection, -position), inherit.aes = FALSE, color = color, size = 2.65) +
    facet_grid(rows = vars(track), cols = vars(comparison), scales = "free", space = "free_x") +
    scale_x_continuous(breaks = NULL) +
    scale_y_continuous(breaks = breaks, labels = display_labels,
                       expand = expansion(mult = c(.12, .22))) +
    theme_scdecode(opts$base_size) +
    theme(axis.ticks.x = element_blank(), axis.text.x = element_blank(),
          strip.text.y = element_text(angle = 270)) +
    labs(x = "Exact panel intersections", y = NULL)
  if (length(unique(totals$comparison)) == 1L) p <- p + theme(strip.text.x = element_blank(), strip.background.x = element_blank())
  sc_labels(p, opts, "Shared and source-specific panel genes")
}

sc_plot_gene_selection_stability <- function(tables, meta, opts) {
  data <- sc_panel_table(tables, "stability", c("gene", "frequency", "basis"))
  data$lower <- sc_panel_optional(data, "lower", NA_real_)
  data$upper <- sc_panel_optional(data, "upper", NA_real_)
  data$attempted <- sc_panel_optional(data, "attempted", NA_real_)
  data$feasible <- sc_panel_optional(data, "feasible", NA_real_)
  data$basis_key <- as.character(data$basis)
  type_labels <- c(bootstrap = "Donor resampling", resampling = "Donor resampling",
                   references = "Shared references", reference = "Shared references",
                   external = "Independent cohorts", cohort = "Independent cohorts")
  display <- unname(type_labels[tolower(data$basis_key)])
  data$basis <- ifelse(is.na(display), data$basis_key, display)
  data <- data[is.finite(data$frequency), , drop = FALSE]
  if (!nrow(data)) stop("No saved gene-selection frequencies are available.", call. = FALSE)
  maximum <- tapply(data$frequency, data$gene, max)
  genes <- names(sort(maximum, decreasing = TRUE))
  top <- if (is.null(opts$top_genes)) 24L else as.integer(opts$top_genes)
  data <- data[data$gene %in% head(genes, top), , drop = FALSE]
  data$gene <- factor(data$gene, levels = rev(head(genes, top)))
  counts <- data[is.finite(data$attempted), c("basis", "feasible", "attempted"), drop = FALSE]
  counts <- unique(counts)
  details <- if (nrow(counts) && nrow(counts) <= 4) {
    paste(vapply(seq_len(nrow(counts)), function(i) {
      if (is.finite(counts$feasible[i])) {
        sprintf("%s (%d/%d feasible)", counts$basis[i], counts$feasible[i], counts$attempted[i])
      } else sprintf("%s (%d attempts)", counts$basis[i], counts$attempted[i])
    }, character(1L)), collapse = ". ")
  } else NULL
  p <- ggplot(data, aes(gene, frequency)) +
    geom_errorbar(aes(ymin = lower, ymax = upper, color = basis_key), width = .16, linewidth = .48, na.rm = TRUE) +
    geom_point(aes(color = basis_key, shape = basis_key), size = 2.7) +
    scale_color_manual(values = sc_colors(meta, "basis", data$basis_key), guide = "none") +
    scale_shape_manual(values = sc_panel_shapes(data$basis_key), guide = "none") +
    scale_y_continuous(limits = c(0, 1), labels = scales::label_percent(accuracy = 1)) +
    coord_flip() +
    facet_wrap(vars(comparison, basis)) +
    theme_scdecode(opts$base_size) +
    labs(x = NULL, y = "Selection frequency")
  sc_labels(p, opts, "Gene-selection stability", caption = details)
}
