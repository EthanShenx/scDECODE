# Overall discordance and decomposition panels. Values and uncertainty are
# supplied by the versioned Python plotting tables.

SC_OVERALL_SOURCE_LABELS <- c(
  composition = "Cell type", state = "Cell state", mean = "Mean expression",
  variability = "Variability", dependence = "Dependence"
)
SC_OVERALL_SOURCE_SHORT <- c(
  composition = "Type", state = "State", mean = "Mean",
  variability = "Var.", dependence = "Dep."
)

sc_overall_data <- function(tables, name, required, optional = list()) {
  d <- tables[[name]]
  if (is.null(d) || !nrow(d)) stop("No rows available in plotting table ", name, call. = FALSE)
  absent <- setdiff(required, names(d))
  if (length(absent)) stop("Missing plotting columns in ", name, ": ", paste(absent, collapse = ", "), call. = FALSE)
  for (key in setdiff(names(optional), names(d))) d[[key]] <- rep(optional[[key]], nrow(d))
  d
}

sc_overall_facets <- function(p, d, fields, scales = "fixed", ncol = NULL) {
  fields <- intersect(fields, names(d))
  fields <- fields[vapply(fields, function(key) length(unique(d[[key]][!is.na(d[[key]])])) > 1L, logical(1))]
  if (length(fields)) {
    p <- p + facet_wrap(stats::reformulate(fields), scales = scales, ncol = ncol,
      labeller = labeller(.default = sc_clean_text))
  }
  p
}

sc_overall_source <- function(x) {
  value <- unname(SC_OVERALL_SOURCE_LABELS[as.character(x)])
  value[is.na(value)] <- as.character(x)[is.na(value)]
  sc_clean_text(value)
}

sc_overall_source_levels <- function(x) {
  x <- unique(as.character(x))
  c(intersect(names(SC_OVERALL_SOURCE_LABELS), x), setdiff(x, names(SC_OVERALL_SOURCE_LABELS)))
}

sc_overall_missing <- function(status) {
  key <- tolower(trimws(ifelse(is.na(status), "", status)))
  grepl("^(unsupported|not[ _-]estimable|missing|unavailable|not[ _-]identified|unidentifiable)($|[ _-])", key)
}

sc_overall_support <- function(d) {
  d$estimate[sc_overall_missing(d$status)] <- NA_real_
  d$interval <- is.finite(d$estimate) & is.finite(d$lower) & is.finite(d$upper) & d$lower <= d$upper
  d$display_support <- factor(
    ifelse(!is.finite(d$estimate), "Unavailable", ifelse(d$interval, "Interval reported", "Point estimate only")),
    levels = c("Interval reported", "Point estimate only", "Unavailable")
  )
  d
}

sc_overall_context <- function(d, fields, default) {
  fields <- intersect(fields, names(d))
  if (!length(fields)) return(rep(default, nrow(d)))
  fields <- lapply(d[fields], function(x) ifelse(is.na(x) | x %in% c("", "overall", "all"), "", as.character(x)))
  vapply(seq_len(nrow(d)), function(i) {
    levels <- unique(vapply(fields, function(col) col[[i]], character(1)))
    levels <- levels[nzchar(levels)]
    if (length(levels)) paste(sc_clean_text(levels), collapse = ", ") else default
  }, character(1))
}

sc_overall_symmetric <- function(x) {
  limit <- if (any(is.finite(x))) max(abs(x[is.finite(x)])) else 0
  if (!is.finite(limit) || limit == 0) 1 else limit
}

sc_overall_theme <- function(opts) {
  theme_scdecode(base_size = if (is.null(opts$base_size)) 11 else opts$base_size)
}

sc_overall_point_shapes <- c("Interval reported" = 16, "Point estimate only" = 1, "Unavailable" = 4)

sc_plot_disease_response_concordance <- function(tables, meta, opts) {
  d <- sc_overall_data(tables, "responses", c("species_a", "species_b", "response_a", "response_b"),
    list(cell_type = "", state = "", gene = "", gene_b = "", component = "", highlight = FALSE, comparison = "", scale = ""))
  d <- d[is.finite(d$response_a) & is.finite(d$response_b), , drop = FALSE]
  if (!nrow(d)) stop("No paired response coordinates are available in this selection.", call. = FALSE)
  d$component <- ifelse(is.na(d$component) | d$component == "", "Response", sc_overall_source(d$component))
  d$species_pair <- paste(d$species_a, "\u00d7", d$species_b)
  text_label <- sc_overall_context(d, c("gene", "gene_b"), "")
  missing <- !nzchar(text_label)
  text_label[missing] <- sc_overall_context(d[missing, , drop = FALSE], c("cell_type", "state"), "Coordinate")
  d$point_label <- text_label
  d$marked <- !is.na(d$highlight) & as.logical(d$highlight)
  d$label_point <- FALSE
  n_labels <- opts$top_genes
  if (is.null(n_labels)) n_labels <- 8L
  if (n_labels > 0L) {
    groups <- sc_overall_context(d, c("comparison", "species_pair", "cell_type", "state", "component"), "Response")
    for (rows in split(seq_len(nrow(d)), groups)) {
      distance <- abs(d$response_a[rows] - d$response_b[rows])
      ranked <- rows[order(!d$marked[rows], -distance, d$point_label[rows])]
      ranked <- ranked[!duplicated(d$point_label[ranked]) & (d$marked[ranked] | distance[match(ranked, rows)] > 0)]
      labels <- head(ranked, n_labels)
      d$marked[labels] <- TRUE
      d$label_point[labels] <- TRUE
    }
  }
  d$highlight_group <- factor(ifelse(d$marked, "Highlighted coordinate", "Other coordinate"),
    levels = c("Other coordinate", "Highlighted coordinate"))
  highlight_colors <- sc_palette(levels(d$highlight_group), "highlight")
  highlight_colors[["Other coordinate"]] <- SC_NEUTRAL
  limit <- 1.12 * sc_overall_symmetric(c(d$response_a, d$response_b))
  quadrants <- data.frame(
    x = c(-1, 1, -1, 1) * limit * 0.95, y = c(1, 1, -1, -1) * limit * 0.92,
    hjust = c(0, 1, 0, 1), label = c("\u2212 / +", "+ / +", "\u2212 / \u2212", "+ / \u2212")
  )
  p <- ggplot(d, aes(response_a, response_b)) +
    geom_hline(yintercept = 0, colour = SC_NEUTRAL, linewidth = 0.38) +
    geom_vline(xintercept = 0, colour = SC_NEUTRAL, linewidth = 0.38) +
    geom_abline(slope = 1, intercept = 0, colour = "grey34", linetype = "dashed", linewidth = 0.45) +
    geom_point(aes(colour = highlight_group, shape = highlight_group), size = 1.9, alpha = 0.83) +
    geom_text(data = quadrants, aes(x, y, label = label, hjust = hjust), inherit.aes = FALSE,
      colour = "grey40", size = sc_text_size(opts)) +
    geom_text(data = d[d$label_point, , drop = FALSE], aes(label = point_label),
      nudge_y = limit * 0.047, colour = SC_INK, size = sc_text_size(opts), check_overlap = TRUE) +
    scale_colour_manual(values = highlight_colors, name = NULL) +
    scale_shape_manual(values = c("Other coordinate" = 16, "Highlighted coordinate" = 17), name = NULL) +
    coord_fixed(xlim = c(-limit, limit), ylim = c(-limit, limit)) +
    sc_overall_theme(opts)
  p <- sc_overall_facets(p, d, c("comparison", "species_pair", "cell_type", "state", "component", "scale"))
  same_pair <- length(unique(d$species_pair)) == 1
  units <- unique(d$scale[!is.na(d$scale) & nzchar(d$scale)])
  unit_label <- if (length(units) == 1L) paste0("\n", sc_clean_text(units))
  p <- p + labs(
    x = paste0(sc_clean_text(if (same_pair) d$species_a[[1]] else "First species"), " disease \u2212 control"),
    y = paste0(sc_clean_text(if (same_pair) d$species_b[[1]] else "Second species"), " disease \u2212 control", unit_label)
  )
  sc_labels(p, opts, "Disease response concordance",
    caption = if (any(d$marked)) "Highlights include saved selections and the largest species differences.")
}

sc_plot_overall_discordance <- function(tables, meta, opts) {
  d <- sc_overall_data(tables, "scores", c("estimate"), list(
    lower = NA_real_, upper = NA_real_, status = "", scale = "Squared discordance", comparison = "",
    disease = "", model = "", cell_type = "", state = "", metric_id = ""
  ))
  d <- sc_overall_support(d)
  d$label <- sc_overall_context(d, c("comparison", "disease", "model", "cell_type", "state"), "Overall")
  d$label <- factor(d$label, levels = rev(unique(d$label)))
  d$scale <- ifelse(is.na(d$scale) | !nzchar(d$scale), "Squared discordance", d$scale)
  metrics <- unique(d$metric_id[!is.na(d$metric_id) & nzchar(d$metric_id)])
  different_geometry <- length(metrics) > 1 || (length(metrics) == 1 && any(is.na(d$metric_id) | !nzchar(d$metric_id)))
  d$geometry <- ifelse(is.na(d$metric_id) | !nzchar(d$metric_id), "Geometry not recorded", paste("Geometry", d$metric_id))
  d$interval_low <- d$lower
  d$interval_high <- d$upper
  d$margin <- ave(ifelse(is.finite(d$estimate), d$estimate, NA_real_), d$scale, FUN = function(x) {
    -0.035 * max(c(x[is.finite(x)], 1e-12))
  })
  unavailable <- d[!is.finite(d$estimate), , drop = FALSE]
  available <- d[is.finite(d$estimate), , drop = FALSE]
  interval <- d[d$interval, , drop = FALSE]
  color <- sc_palette("Estimate", "score")[[1]]
  p <- ggplot(d, aes(y = label, x = estimate)) +
    geom_vline(xintercept = 0, colour = "grey75", linewidth = 0.35) +
    geom_segment(data = interval, aes(x = interval_low, xend = interval_high, yend = label), colour = color, linewidth = 0.65) +
    geom_point(data = available, aes(shape = display_support), colour = color, size = 2.8, stroke = 0.75) +
    geom_point(data = unavailable, aes(x = margin, shape = display_support), colour = SC_NEUTRAL, size = 2.5, stroke = 0.7) +
    scale_shape_manual(values = sc_overall_point_shapes, name = NULL) +
    scale_x_continuous(expand = expansion(mult = c(0.05, 0.08))) +
    labs(x = if (length(unique(d$scale)) == 1) sc_clean_text(d$scale[[1]]) else "Estimator units by panel", y = NULL) +
    sc_overall_theme(opts)
  p <- sc_overall_facets(p, d, c("scale", if (different_geometry) "geometry"), scales = "free")
  sc_labels(p, opts, "Overall discordance",
    caption = if (nrow(unavailable)) "\u00d7 Unavailable. Position has no magnitude.")
}

sc_overall_condition <- function(x) {
  value <- tolower(trimws(as.character(x)))
  out <- rep(NA_integer_, length(x))
  out[value %in% c("0", "control", "healthy", "baseline", "shared reference", "reference")] <- 0L
  out[value %in% c("1", "disease", "treated", "transported disease", "case")] <- 1L
  out
}

sc_plot_baseline_calibration <- function(tables, meta, opts) {
  d <- sc_overall_data(tables, "profiles", c("species", "condition", "profile", "estimate"), list(
    lower = NA_real_, upper = NA_real_, scale = "", component = "", gene = "", gene_b = "", module = "",
    cell_type = "", state = "", donor = "", value = NA_real_, comparison = ""
  ))
  d <- d[tolower(d$profile) %in% c("original", "transported"), , drop = FALSE]
  d$phase <- sc_overall_condition(d$condition)
  d <- d[!is.na(d$phase), , drop = FALSE]
  if (!nrow(d)) stop("No recognized original or transported profiles were saved for this selection.", call. = FALSE)
  d$panel <- factor(ifelse(tolower(d$profile) == "original", "Original", "Shared reference"),
    levels = c("Original", "Shared reference"))
  d$stage <- ifelse(d$panel == "Original",
    ifelse(d$phase == 0, "Control", "Disease"), ifelse(d$phase == 0, "Reference", "Transported"))
  d$stage <- factor(d$stage, levels = c("Control", "Disease", "Reference", "Transported"))
  scales <- unique(d$scale[!is.na(d$scale) & nzchar(d$scale)])
  context_fields <- c("gene", "gene_b", "cell_type", "state",
    if (length(unique(d$comparison)) > 1) "comparison",
    if (length(unique(d$component)) > 1) "component",
    if (length(scales) > 1) "scale")
  d$context <- sc_overall_context(d, context_fields, "Selected profile")
  d$group <- interaction(d$context, d$species, d$panel, drop = TRUE)
  summary <- d[is.finite(d$estimate) & (is.na(d$donor) | !nzchar(d$donor)), , drop = FALSE]
  individual <- d[is.finite(d$value) & !is.na(d$donor) & nzchar(d$donor) & d$panel == "Original", , drop = FALSE]
  if (!nrow(summary)) stop("No arm-level original or transported estimates were saved for this selection.", call. = FALSE)
  complete <- summary[ave(summary$phase, summary$group, FUN = function(x) length(unique(x))) == 2L, , drop = FALSE]
  intervals <- summary[is.finite(summary$lower) & is.finite(summary$upper) & summary$lower <= summary$upper, , drop = FALSE]
  cols <- sc_colors(meta, "species", unique(d$species))
  marker <- stats::setNames(rep(c(16, 17, 15, 18, 3, 4), length.out = length(cols)), names(cols))
  facets <- if (length(unique(d$context)) > 1) context ~ panel else . ~ panel
  p <- ggplot(summary, aes(x = stage, y = estimate, colour = species, group = group)) +
    geom_point(data = individual, aes(x = stage, y = value, colour = species), inherit.aes = FALSE,
      alpha = 0.27, size = 1.25, position = position_jitter(width = 0.055, height = 0, seed = 7), show.legend = FALSE) +
    geom_line(data = complete, aes(linetype = species), linewidth = 0.77) +
    geom_errorbar(data = intervals, aes(ymin = lower, ymax = upper), width = 0.07, linewidth = 0.53) +
    geom_point(aes(shape = species), size = 2.65) +
    scale_colour_manual(values = cols, labels = sc_clean_text, name = NULL) +
    scale_shape_manual(values = marker, labels = sc_clean_text, name = NULL) +
    scale_linetype_discrete(labels = sc_clean_text, name = NULL) +
    scale_x_discrete(expand = expansion(add = 0.19)) +
    facet_grid(facets, scales = "free", drop = FALSE, switch = "y",
      labeller = labeller(context = label_wrap_gen(width = 19))) +
    labs(x = NULL, y = "Profile estimate") +
    sc_overall_theme(opts) +
    theme(strip.text.y.left = element_text(angle = 0, hjust = 0))
  if (length(scales) == 1L) p <- p + labs(y = sc_clean_text(scales))
  sc_labels(p, opts, "Baseline calibration",
    caption = if (!any(summary$panel == "Shared reference")) "Shared-reference arm estimates unavailable.")
}

sc_plot_source_waterfall <- function(tables, meta, opts) {
  d <- sc_overall_data(tables, "sources", c("source", "estimate"),
    list(status = "", comparison = "", cell_type = "", state = ""))
  d$estimate[sc_overall_missing(d$status)] <- NA_real_
  d$panel <- sc_overall_context(d, c("comparison", "cell_type", "state"), "Overall")
  src <- sc_overall_source_levels(d$source)
  levels <- c(sc_overall_source(src), "Total", "Shown subtotal")
  panels <- lapply(split(d, d$panel), function(rows) {
    if (anyDuplicated(rows$source)) stop("Waterfall requires one estimate per source and comparison.", call. = FALSE)
    rows <- rows[order(match(rows$source, src)), , drop = FALSE]
    known <- is.finite(rows$estimate)
    running <- cumsum(ifelse(known, rows$estimate, 0))
    full <- all(known) && setequal(rows$source, names(SC_OVERALL_SOURCE_LABELS))
    rows$step <- sc_overall_source(rows$source)
    rows$from <- c(0, head(running, -1))
    rows$to <- running
    rows$known <- known
    rows$total <- FALSE
    last <- rows[1, , drop = FALSE]
    last$source <- "total"
    last$step <- if (full) "Total" else "Shown subtotal"
    last$estimate <- tail(running, 1L)
    last$from <- 0
    last$to <- last$estimate
    last$known <- any(known)
    last$total <- TRUE
    rbind(rows, last)
  })
  d <- do.call(rbind, panels)
  d$position <- match(d$step, levels)
  selected <- sort(unique(d$position))
  d$left <- d$position - 0.30
  d$right <- d$position + 0.30
  connectors <- do.call(rbind, lapply(split(d, d$panel), function(rows) {
    rows$next_left <- c(tail(rows$left, -1), NA_real_)
    rows[!rows$total & is.finite(rows$next_left), , drop = FALSE]
  }))
  d$caption_value <- ifelse(
    d$known, formatC(d$estimate, digits = 3, format = "fg", flag = "+"),
    "\u00d7"
  )
  d$caption_vjust <- ifelse(d$to >= d$from, -0.45, 1.4)
  d$height <- d$to
  p <- ggplot(d) +
    geom_hline(yintercept = 0, colour = "grey45", linewidth = 0.35) +
    geom_segment(data = connectors, aes(x = right, xend = next_left, y = to, yend = to),
      colour = "grey59", linewidth = 0.4, linetype = "dotted") +
    geom_rect(data = d[d$known & d$from != d$to, , drop = FALSE],
      aes(xmin = left, xmax = right, ymin = pmin(from, to), ymax = pmax(from, to), fill = source), alpha = 0.92) +
    geom_segment(data = d[d$known & d$from == d$to, , drop = FALSE], aes(x = left, xend = right, y = from, yend = to),
      colour = "grey40", linewidth = 0.55) +
    geom_text(aes(x = position, y = height, label = caption_value, vjust = caption_vjust),
      size = sc_text_size(opts), colour = "grey25") +
    scale_fill_manual(values = c(sc_colors(meta, "source", src), total = "grey30"), guide = "none") +
    scale_x_continuous(breaks = selected, labels = levels[selected],
      guide = guide_axis(n.dodge = if (!is.null(opts$width) && opts$width < 7.5 && length(selected) > 5L) 2 else 1)) +
    scale_y_continuous(expand = expansion(mult = c(0.12, 0.15))) +
    labs(x = NULL, y = "Signed contribution to squared discordance") +
    sc_overall_theme(opts)
  p <- sc_overall_facets(p, d, "panel", ncol = 1)
  sc_labels(p, opts, "Source contribution waterfall",
    caption = if (any(!d$known)) "\u00d7 Unavailable estimate.")
}

sc_plot_cell_type_source_heatmap <- function(tables, meta, opts) {
  d <- sc_overall_data(tables, "contextual_sources", c("cell_type", "source", "estimate"),
    list(state = "overall", status = "", comparison = ""))
  d$estimate[sc_overall_missing(d$status)] <- NA_real_
  d$context <- sc_overall_context(d, c("cell_type", "state"), "Overall")
  d$state_level <- ifelse(is.na(d$state) | d$state %in% c("", "overall", "all"), "Cell type", "Cell state")
  d$context <- factor(d$context, levels = rev(unique(d$context)))
  keys <- sc_overall_source_levels(d$source)
  source_labels <- vapply(sc_overall_source(keys), function(label) {
    paste(strwrap(label, width = 12), collapse = "\n")
  }, character(1))
  d$source <- factor(d$source, levels = keys, labels = source_labels)
  limit <- sc_overall_symmetric(d$estimate)
  d$text <- ifelse(!is.finite(d$estimate), "\u00d7",
                   ifelse(abs(d$estimate) < limit * 1e-5, "0", trimws(formatC(d$estimate, digits = 2, format = "g"))))
  d$ink <- ifelse(is.finite(d$estimate) & abs(d$estimate) > limit * 0.68, "white", "grey22")
  p <- ggplot(d, aes(source, context)) +
    geom_tile(aes(fill = estimate), colour = "white", linewidth = 0.42) +
    scale_fill_gradientn(colours = sc_diverging(), limits = c(-limit, limit), na.value = "grey86",
      name = "Signed\ncontribution to\nsquared discordance") +
    labs(x = NULL, y = NULL) +
    sc_overall_theme(opts)
  if (nrow(d) / max(1, length(unique(d$comparison))) <= 120) {
    p <- p + geom_text(aes(label = text, colour = ink), size = sc_text_size(opts), show.legend = FALSE) +
      scale_colour_identity()
  }
  p <- sc_overall_facets(p, d, c("state_level", "comparison"), scales = "free_y")
  sc_labels(p, opts, "Discordance sources by cellular context",
    caption = if (anyNA(d$estimate)) "Gray tiles indicate unavailable estimates.")
}

sc_overall_interaction_pairs <- function(d, heading, opts) {
  mirror <- d
  mirror$source_a <- d$source_b
  mirror$source_b <- d$source_a
  d <- rbind(d, mirror[d$source_a != d$source_b, , drop = FALSE])
  levels <- sc_overall_source_levels(c(d$source_a, d$source_b))
  d$first <- factor(d$source_a, levels = levels, labels = unname(SC_OVERALL_SOURCE_SHORT[levels]))
  d$second <- factor(d$source_b, levels = rev(levels), labels = rev(sc_overall_source(levels)))
  is_signed <- !grepl("norm squared", heading, fixed = TRUE)
  limit <- sc_overall_symmetric(d$estimate)
  d$number <- ifelse(is.finite(d$estimate), formatC(d$estimate, digits = 2, format = "g"), "\u00d7")
  p <- ggplot(d, aes(first, second)) +
    geom_tile(aes(fill = estimate), colour = "white", linewidth = 0.58) +
    geom_text(aes(label = number,
      colour = ifelse(is.finite(estimate) & abs(estimate) > limit * 0.67, "white", "grey22")),
      size = sc_text_size(opts)) +
    scale_colour_identity() +
    coord_equal() +
    labs(x = NULL, y = NULL) +
    sc_overall_theme(opts) +
    theme(legend.position = "bottom", panel.grid = element_blank())
  if (is_signed) {
    key <- if (grepl("^Shapley", heading)) "Shapley cross term" else "Factorial projection"
    p <- p + scale_fill_gradientn(colours = sc_diverging(), limits = c(-limit, limit), na.value = "grey86", name = key)
  } else {
    p <- p + scale_fill_gradientn(colours = sc_sequential(), limits = c(0, limit),
      na.value = "grey86", name = "Squared norm")
  }
  sc_overall_facets(p, d, "comparison")
}

sc_overall_interaction_high <- function(d, statistic, opts) {
  d$label <- vapply(strsplit(d$terms, " / | \\+ | × ", perl = TRUE), function(terms) {
    paste(unname(SC_OVERALL_SOURCE_SHORT[terms]), collapse = " \u00d7 ")
  }, character(1))
  d$order_label <- paste("Order", d$order)
  d$label <- factor(d$label, levels = rev(unique(d$label[order(d$order, d$estimate, decreasing = TRUE)])))
  bounds <- c(min(0, d$estimate, na.rm = TRUE), max(0, d$estimate, na.rm = TRUE))
  marks <- sort(unique(c(0, bounds[abs(bounds) > .17 * diff(bounds)])))
  p <- ggplot(d, aes(estimate, label)) +
    geom_vline(xintercept = 0, colour = "grey68", linewidth = 0.4) +
    geom_segment(aes(x = 0, xend = estimate, yend = label), colour = "grey73", linewidth = 0.55) +
    geom_point(colour = sc_palette("Estimate", "interaction")[[1]], size = 1.8) +
    scale_x_continuous(breaks = marks, labels = function(values) trimws(formatC(values, digits = 2, format = "g"))) +
    labs(x = if (grepl("norm squared", statistic, fixed = TRUE)) "Squared norm" else "Signed projection", y = NULL) +
    sc_overall_theme(opts) +
    theme(panel.grid.major.y = element_blank())
  sc_overall_facets(p, d, c("order_label", "comparison"), scales = "free_y", ncol = 1)
}

sc_plot_source_interaction_heatmap <- function(tables, meta, opts) {
  d <- sc_overall_data(tables, "interactions", c("source_a", "source_b", "terms", "order", "estimate", "statistic"),
    list(comparison = ""))
  statistic <- opts$statistic
  available <- unique(d$statistic[!is.na(d$statistic)])
  if (is.null(statistic) || !nzchar(statistic)) {
    preferred <- c("Factorial projection on total", "Shapley energy cross term", "Factorial vector norm squared")
    selected <- intersect(preferred, available)
    statistic <- if (length(selected)) selected[[1]] else available[[1]]
  }
  matched <- available[tolower(available) == tolower(statistic)]
  if (!length(matched)) stop("No interaction rows for statistic: ", statistic, call. = FALSE)
  statistic <- matched[[1]]
  selected <- d[d$statistic == statistic, , drop = FALSE]
  pairs <- selected[selected$order == 2 & !is.na(selected$source_a) & !is.na(selected$source_b) &
    nzchar(selected$source_a) & nzchar(selected$source_b), , drop = FALSE]
  higher <- selected[selected$order > 2, , drop = FALSE]
  if (!nrow(higher) && grepl("^Shapley", statistic)) {
    higher <- d[d$order > 2 & d$statistic == "Factorial vector norm squared", , drop = FALSE]
  }
  if (!nrow(pairs) && !nrow(higher)) stop("No pairwise or higher-order interactions are available.", call. = FALSE)
  if (!nrow(pairs)) {
    return(sc_labels(sc_overall_interaction_high(higher, statistic, opts), opts, "Higher-order source interactions"))
  }
  p <- sc_overall_interaction_pairs(pairs, statistic, opts)
  if (!nrow(higher)) return(sc_labels(p, opts, "Source interactions"))
  high_stat <- as.character(higher$statistic[[1]])
  high <- sc_overall_interaction_high(higher, high_stat, opts) + labs(title = "Higher-order terms")
  panel_opts <- opts
  panel_opts$width <- if (is.null(opts$width)) 4.3 else 0.53 * opts$width
  p <- sc_labels(p, panel_opts, "Source interactions")
  grid::grobTree(
    grid::grobTree(ggplotGrob(p), vp = grid::viewport(layout.pos.col = 1), name = "pairwise-panel"),
    grid::grobTree(ggplotGrob(high), vp = grid::viewport(layout.pos.col = 2), name = "higher-order-panel"),
    vp = grid::viewport(layout = grid::grid.layout(1, 2, widths = grid::unit(c(1.08, 1), "null")))
  )
}

sc_plot_source_forest <- function(tables, meta, opts) {
  d <- sc_overall_data(tables, "sources", c("source", "estimate"), list(
    lower = NA_real_, upper = NA_real_, share = NA_real_, share_lower = NA_real_, share_upper = NA_real_,
    status = "", comparison = "", cell_type = "", state = ""
  ))
  share_mode <- !is.null(opts$statistic) && tolower(opts$statistic) %in% c("share", "shares", "percentage share", "signed share")
  if (share_mode) {
    d$estimate <- d$share
    d$lower <- d$share_lower
    d$upper <- d$share_upper
  }
  d <- sc_overall_support(d)
  d$context <- sc_overall_context(d, c("comparison", "cell_type", "state"), "Overall")
  source_order <- rev(sc_overall_source_levels(d$source))
  d$label <- factor(d$source, levels = source_order, labels = sc_overall_source(source_order))
  available <- d[is.finite(d$estimate), , drop = FALSE]
  intervals <- d[d$interval, , drop = FALSE]
  unavailable <- d[!is.finite(d$estimate), , drop = FALSE]
  values <- c(d$estimate, intervals$lower, intervals$upper, 0)
  offset <- max(0.04 * diff(range(values, finite = TRUE)), if (share_mode) 0.01 else 1e-8)
  unavailable$margin <- rep(min(values, na.rm = TRUE) - offset, nrow(unavailable))
  p <- ggplot(d, aes(x = estimate, y = label)) +
    geom_vline(xintercept = 0, colour = "grey52", linetype = "dashed", linewidth = 0.43) +
    geom_segment(data = intervals, aes(x = lower, xend = upper, yend = label, colour = source), linewidth = 0.65) +
    geom_point(data = available, aes(shape = display_support, colour = source), size = 2.85, stroke = 0.8) +
    geom_point(data = unavailable, aes(x = margin, shape = display_support), colour = SC_NEUTRAL, size = 2.5, stroke = 0.8) +
    scale_shape_manual(values = sc_overall_point_shapes, name = NULL) +
    scale_colour_manual(values = sc_colors(meta, "source", unique(d$source)), guide = "none") +
    labs(x = if (share_mode) "Signed share of squared discordance" else "Signed contribution to squared discordance", y = NULL) +
    sc_overall_theme(opts)
  if (share_mode) p <- p + scale_x_continuous(labels = scales::label_percent())
  p <- sc_overall_facets(p, d, "context")
  sc_labels(p, opts, "Source contribution forest",
    caption = if (nrow(unavailable)) "\u00d7 Unavailable. Position has no magnitude.")
}
