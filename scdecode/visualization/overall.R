# Overall discordance and decomposition panels. Values and uncertainty are
# supplied by the versioned Python plotting tables.

sc_overall_data <- function(tables, name, required, optional = list()) {
  d <- sc_subtype_table(tables[[name]])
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
  sc_clean_text(sc_source_label(x))
}

sc_overall_source_levels <- function(x) {
  x <- unique(as.character(x))
  c(intersect(SC_SOURCES, x), setdiff(x, SC_SOURCES))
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
  d$cell_scope <- cg_cell_scope(d)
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
  highlight_colors <- sc_colors(meta, "highlight", levels(d$highlight_group), opts)
  highlight_colors[["Other coordinate"]] <- SC_NEUTRAL
  if (is.environment(meta$used_colors)) meta$used_colors$highlight <- highlight_colors
  limit <- 1.12 * sc_overall_symmetric(c(d$response_a, d$response_b))
  x_limit <- 1.35 * limit
  y_limit <- 1.22 * limit
  # Put selected labels in two margins. Within each margin keep the points'
  # vertical order so that a crowded cluster can still be read at print size.
  labels <- d[d$label_point, , drop = FALSE]
  labels$label_x <- labels$label_y <- labels$align <- numeric(nrow(labels))
  scope_fields <- c("comparison", "species_pair", "cell_type", "state", "component", "scale")
  contexts <- sc_overall_context(d, scope_fields, "Response")
  label_contexts <- contexts[d$label_point]
  n_contexts <- length(unique(contexts))
  n_cols <- ceiling(sqrt(n_contexts))
  font <- if (is.null(opts$base_size)) 11 else opts$base_size
  width <- if (is.null(opts$width)) 5 else opts$width
  height <- if (is.null(opts$height)) 4 else opts$height
  height_pt <- max(24, (height * 72 - 9 * font) / ceiling(n_contexts / n_cols))
  width_pt <- max(24, min((width * 72 - 6 * font) / n_cols, height_pt * x_limit / y_limit))
  height_pt <- min(height_pt, width_pt * y_limit / x_limit)
  line_height <- 2 * y_limit * 1.3 * font / height_pt
  labels$visible <- rep(FALSE, nrow(labels))
  for (key in unique(label_contexts)) {
    rows <- which(label_contexts == key)
    points <- d[contexts == key, , drop = FALSE]
    horizontal <- rows[order(labels$response_a[rows], labels$point_label[rows])]
    side <- ifelse(seq_along(horizontal) <= ceiling(length(horizontal) / 2), -1, 1)
    for (indices in split(horizontal, side)) {
      left <- side[match(indices[1], horizontal)] == -1
      anchor <- if (left) -0.98 * x_limit else 0.98 * x_limit
      labels$label_x[indices] <- anchor
      labels$align[indices] <- if (left) 0 else 1
      # Choose positions in a side margin that clear both points and earlier labels.
      # Keep the most discordant coordinates when a panel cannot fit all callouts.
      positions <- seq(-0.72 * y_limit, 0.72 * y_limit, length.out = 101)
      priority <- order(-abs(labels$response_a[indices] - labels$response_b[indices]), labels$point_label[indices])
      for (i in indices[priority]) {
        text_width <- 2 * x_limit * font * (0.65 * nchar(labels$point_label[i], type = "width") + 0.5) / width_pt
        covered <- if (left) points$response_a <= anchor + text_width else points$response_a >= anchor - text_width
        occupied_y <- points$response_b[covered]
        candidates <- positions[vapply(positions, function(y) all(abs(y - occupied_y) > 0.76 * line_height), logical(1))]
        if (!length(candidates)) next
        center <- candidates[which.min(abs(candidates - labels$response_b[i]))]
        labels$label_y[i] <- center
        labels$visible[i] <- TRUE
        positions <- positions[abs(positions - center) > line_height]
      }
    }
  }
  labels <- labels[labels$visible, , drop = FALSE]
  pairs <- unique(d[c("species_a", "species_b", "species_pair")])
  quadrants <- do.call(rbind, lapply(seq_len(nrow(pairs)), function(i) {
    a <- pairs$species_a[i]
    b <- pairs$species_b[i]
    data.frame(species_pair = pairs$species_pair[i],
      x = c(-1, 1, -1, 1) * x_limit * 0.96, y = c(1, 1, -1, -1) * y_limit * 0.93,
      hjust = c(0, 1, 0, 1), label = c(paste0(a, " down, ", b, " up"), "Both up",
                                        "Both down", paste0(a, " up, ", b, " down")))
  }))
  long <- nchar(quadrants$label) > 22
  quadrants$label[long] <- sub(", ", ",\n", quadrants$label[long], fixed = TRUE)
  quadrants$y[long] <- quadrants$y[long] * .94
  p <- ggplot(d, aes(response_a, response_b)) +
    geom_hline(yintercept = 0, colour = SC_NEUTRAL, linewidth = 0.38) +
    geom_vline(xintercept = 0, colour = SC_NEUTRAL, linewidth = 0.38) +
    geom_abline(slope = 1, intercept = 0, colour = "grey34", linetype = "dashed", linewidth = 0.45) +
    geom_segment(data = labels, aes(xend = label_x, yend = label_y),
      colour = "grey70", linewidth = 0.25, show.legend = FALSE) +
    geom_point(aes(colour = highlight_group, shape = highlight_group), size = 1.9, alpha = 0.83) +
    geom_text(data = quadrants, aes(x, y, label = label, hjust = hjust), inherit.aes = FALSE,
      colour = "black", size = sc_text_size(opts)) +
    geom_label(data = labels, aes(x = label_x, y = label_y, label = point_label, hjust = align),
      colour = "black", fill = "white", linewidth = 0, label.padding = grid::unit(0.02, "lines"),
      size = sc_text_size(opts)) +
    scale_colour_manual(values = highlight_colors, name = NULL) +
    scale_shape_manual(values = c("Other coordinate" = 16, "Highlighted coordinate" = 17), name = NULL) +
    coord_fixed(xlim = c(-x_limit, x_limit), ylim = c(-y_limit, y_limit)) +
    sc_overall_theme(opts) + theme(legend.position = "bottom",
                                   legend.spacing.y = grid::unit(1.3, "pt"))
  p <- sc_overall_facets(p, d, c("comparison", "species_pair", "cell_scope", "component", "scale"))
  same_pair <- length(unique(d$species_pair)) == 1
  units <- unique(d$scale[!is.na(d$scale) & nzchar(d$scale)])
  unit_label <- if (length(units) == 1L) paste0("\n", sc_clean_text(units))
  p <- p + labs(
    x = paste0(sc_clean_text(if (same_pair) d$species_a[[1]] else "First species"), " disease \u2212 control"),
    y = paste0(sc_clean_text(if (same_pair) d$species_b[[1]] else "Second species"), " disease \u2212 control", unit_label)
  )
  p <- sc_add_hierarchy_keys(p, d, meta, opts) + theme(legend.box = "vertical")
  sc_labels(p, opts, "Disease response concordance", if (length(unique(d$cell_scope)) == 1L) d$cell_scope[1])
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
  d$component <- sc_overall_source(d$component)
  context_fields <- c("gene", "gene_b",
    if (length(unique(d$comparison)) > 1) "comparison",
    if (length(unique(d$component)) > 1) "component",
    if (length(scales) > 1) "scale")
  d$context <- paste(sc_overall_context(d, context_fields, "Profile"), cg_cell_scope(d, sep = "\n"), sep = "\n")
  d$group <- interaction(d$context, d$species, d$panel, drop = TRUE)
  summary <- d[is.finite(d$estimate) & (is.na(d$donor) | !nzchar(d$donor)), , drop = FALSE]
  individual <- d[is.finite(d$value) & !is.na(d$donor) & nzchar(d$donor) & d$panel == "Original", , drop = FALSE]
  if (!nrow(summary)) stop("No arm-level original or transported estimates were saved for this selection.", call. = FALSE)
  complete <- summary[ave(summary$phase, summary$group, FUN = function(x) length(unique(x))) == 2L, , drop = FALSE]
  original <- complete[complete$panel == "Original", , drop = FALSE]
  strip_labels <- vapply(split(original, original$context), function(part) {
    effects <- vapply(split(part, part$species), function(rows) {
      values <- unique(rows[c("phase", "estimate")])
      if (nrow(values) != 2L) return("")
      delta <- values$estimate[values$phase == 1] - values$estimate[values$phase == 0]
      paste(rows$species[1], if (delta == 0) "0" else sprintf("%+.3g", delta))
    }, character(1))
    paste(effects[nzchar(effects)], collapse = "  |  ")
  }, character(1))
  context_label <- function(keys) vapply(keys, function(key) {
    change <- unname(strip_labels[key])
    if (!is.na(change) && nzchar(change)) key <- paste(key, change, sep = "\n")
    paste(unlist(lapply(strsplit(key, "\n", fixed = TRUE)[[1]], strwrap, width = 32)), collapse = "\n")
  }, character(1))
  intervals <- summary[is.finite(summary$lower) & is.finite(summary$upper) & summary$lower <= summary$upper, , drop = FALSE]
  cols <- sc_colors(meta, "species", unique(d$species), opts)
  marker <- stats::setNames(rep(c(16, 17, 15, 18, 3, 4), length.out = length(cols)), names(cols))
  p <- ggplot(summary, aes(x = stage, y = estimate, colour = species, group = group)) +
    geom_point(data = individual, aes(x = stage, y = value, colour = species), inherit.aes = FALSE,
      alpha = 0.27, size = 1.25, position = position_jitter(width = 0.055, height = 0, seed = 7), show.legend = FALSE) +
    geom_line(data = complete, aes(linetype = species), linewidth = 0.77) +
    geom_errorbar(data = intervals, aes(ymin = lower, ymax = upper), width = 0.07, linewidth = 0.53) +
    geom_point(aes(shape = species), size = 2.65) +
    scale_colour_manual(values = cols, labels = sc_clean_text, name = "Species") +
    scale_shape_manual(values = marker, labels = sc_clean_text, name = "Species") +
    scale_linetype_discrete(labels = sc_clean_text, name = "Species") +
    scale_x_discrete(expand = expansion(add = 0.19)) +
    facet_grid(context ~ panel, scales = "free", drop = FALSE, axes = "all_y", axis.labels = "all_y",
      labeller = labeller(context = context_label)) +
    labs(x = NULL, y = "Profile estimate") +
    sc_overall_theme(opts) +
    theme(strip.placement = "outside", strip.text.y.right = element_text(angle = 0, hjust = 0),
          axis.text.y = element_text(hjust = 1, margin = margin(r = 2, unit = "pt")),
          axis.title.y = element_text(margin = margin(r = 4, unit = "pt")),
          axis.ticks.length.y = grid::unit(2, "pt"), panel.spacing.x = grid::unit(0.6, "lines"))
  if (length(scales) == 1L) p <- p + labs(y = sc_clean_text(scales))
  p <- sc_add_hierarchy_keys(p, summary, meta, opts)
  sc_labels(p, opts, "Baseline calibration",
    if (any(nzchar(strip_labels))) "Signed changes show disease \u2212 control on the original scale.")
}

sc_plot_source_waterfall <- function(tables, meta, opts) {
  d <- sc_overall_data(tables, "sources", c("source", "estimate"),
    list(status = "", comparison = "", cell_type = "", state = ""))
  d$estimate[sc_overall_missing(d$status)] <- NA_real_
  d$cell_scope <- cg_cell_scope(d)
  d$panel <- sc_overall_context(d, c("comparison", "cell_scope"), "Overall")
  src <- sc_overall_source_levels(d$source)
  levels <- c(sc_overall_source(src), "Total", "Shown subtotal")
  panels <- lapply(split(d, d$panel), function(rows) {
    if (anyDuplicated(rows$source)) stop("Waterfall requires one estimate per source and comparison.", call. = FALSE)
    rows <- rows[order(match(rows$source, src)), , drop = FALSE]
    known <- is.finite(rows$estimate)
    running <- cumsum(ifelse(known, rows$estimate, 0))
    full <- all(known) && setequal(rows$source, SC_SOURCES)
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
  if (!is.null(opts$width) && opts$width < 5) {
    # Stagger numeric annotations on a narrow waterfall while keeping tick labels aligned.
    d$caption_vjust <- d$caption_vjust + ifelse(d$position %% 2L == 0L,
      ifelse(d$to >= d$from, -1.4, 1.4), 0)
  }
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
      size = sc_text_size(opts), colour = "black") +
    scale_fill_manual(values = c(sc_colors(meta, "source", src, opts), total = "grey30"), guide = "none") +
    scale_x_continuous(breaks = selected, labels = levels[selected],
      guide = guide_axis(n.dodge = 1)) +
    scale_y_continuous(expand = expansion(mult = c(0.17, 0.20))) +
    labs(x = NULL, y = "Signed contribution to\nsquared discordance") +
    sc_overall_theme(opts) + theme(axis.text.x = element_text(angle = 90, hjust = 1, vjust = 0.5))
  p <- sc_overall_facets(p, d, "panel", ncol = 1)
  p <- sc_add_hierarchy_keys(p, d, meta, opts)
  sc_labels(p, opts, "Source contribution waterfall", if (length(unique(d$panel)) == 1L) d$cell_scope[1])
}

# Add a small light backing where a dark tile would obscure black text.
sc_overall_tile_labels <- function(p, data, opts) {
  fill <- p$scales$get_scales("fill")$map(data$estimate)
  rgb <- grDevices::col2rgb(fill) / 255
  linear <- ifelse(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055)^2.4)
  luminance <- drop(c(0.2126, 0.7152, 0.0722) %*% linear)
  dark <- (luminance + 0.05) / 0.05 < 4.5
  p <- p + geom_text(data = data[!dark, , drop = FALSE], aes(label = text),
                     colour = "black", size = sc_text_size(opts), show.legend = FALSE)
  if (any(dark)) {
    p <- p + geom_label(data = data[dark, , drop = FALSE], aes(label = text),
                        fill = scales::alpha("white", 0.82), colour = "black", linewidth = 0,
                        label.padding = grid::unit(0.05, "lines"), size = sc_text_size(opts),
                        show.legend = FALSE)
  }
  p
}

sc_plot_cell_type_source_heatmap <- function(tables, meta, opts) {
  d <- sc_overall_data(tables, "contextual_sources", c("cell_type", "source", "estimate"),
    list(state = "overall", status = "", comparison = ""))
  d$estimate[sc_overall_missing(d$status)] <- NA_real_
  resolved_state <- !is.na(d$state) & !d$state %in% c("", "overall", "all")
  d$context <- cg_hierarchy_display(d$cell_type)
  if (any(resolved_state)) {
    subtype <- stats::ave(as.character(d$state[resolved_state]), d$cell_type[resolved_state], FUN = cg_hierarchy_display)
    d$context[resolved_state] <- paste(d$context[resolved_state], subtype, sep = " / ")
  }
  d$context_level <- ifelse(resolved_state, "Subtype", "Cell type")
  d$context <- factor(d$context, levels = rev(unique(d$context)))
  keys <- sc_overall_source_levels(d$source)
  d$source <- factor(d$source, levels = keys, labels = sc_overall_source(keys))
  d$key_column <- "_cell_context_key"
  limit <- sc_overall_symmetric(d$estimate)
  d$text <- ifelse(is.finite(d$estimate), sprintf("%.2f", d$estimate), "\u00d7")
  d$text[d$text == "-0.00"] <- "0.00"
  p <- ggplot(d, aes(source, context)) +
    scale_x_discrete(limits = c(d$key_column[1], levels(d$source)),
      labels = c("Cell\ncontext", unname(sc_source_axis_labels(levels(d$source))))) +
    geom_tile(aes(fill = estimate), colour = "white", linewidth = 0.42) +
    scale_fill_gradientn(colours = sc_diverging(opts), limits = c(-limit, limit), na.value = SC_NEUTRAL,
      labels = scales::label_number(accuracy = 0.01),
      name = "Signed\ncontribution\nto squared\ndiscordance") +
    labs(x = NULL, y = if (any(resolved_state)) "Cell type / Subtype" else "Cell type") +
    sc_overall_theme(opts)
  if (nrow(d) / max(1, length(unique(d$comparison))) <= 120) {
    p <- sc_overall_tile_labels(p, d, opts)
  }
  p <- sc_overall_facets(p, d, c("context_level", "comparison"), scales = "free_y")
  if (length(keys) > 2L) p <- p + theme(axis.text.x = element_text(angle = 35, hjust = 1, vjust = 1))
  p <- sc_add_hierarchy_keys(p, d, meta, opts, y = "context", x = "key_column")
  sc_labels(p, opts, "Discordance sources by cellular context")
}

sc_overall_interaction_pairs <- function(d, heading, opts) {
  mirror <- d
  mirror$source_a <- d$source_b
  mirror$source_b <- d$source_a
  d <- rbind(d, mirror[d$source_a != d$source_b, , drop = FALSE])
  levels <- sc_overall_source_levels(c(d$source_a, d$source_b))
  source_labels <- sc_overall_source(levels)
  d$first <- factor(d$source_a, levels = levels, labels = source_labels)
  d$second <- factor(d$source_b, levels = rev(levels), labels = rev(source_labels))
  is_signed <- !grepl("norm squared", heading, fixed = TRUE)
  limit <- sc_overall_symmetric(d$estimate)
  d$text <- ifelse(is.finite(d$estimate), formatC(d$estimate, digits = 2, format = "g"), "\u00d7")
  p <- ggplot(d, aes(first, second)) +
    geom_tile(aes(fill = estimate), colour = "white", linewidth = 0.58) +
    scale_x_discrete(labels = sc_source_axis_labels, guide = guide_axis(n.dodge = 2)) +
    scale_y_discrete(labels = sc_source_axis_labels) +
    coord_equal() +
    labs(x = NULL, y = NULL) +
    sc_overall_theme(opts) +
    theme(legend.position = "bottom", panel.grid = element_blank())
  if (is_signed) {
    key <- if (grepl("^Shapley", heading)) "Shapley cross term" else "Factorial projection"
    p <- p + scale_fill_gradientn(colours = sc_diverging(opts), limits = c(-limit, limit), na.value = SC_NEUTRAL, name = key)
  } else {
    p <- p + scale_fill_gradientn(colours = sc_sequential(opts), limits = c(0, limit),
      na.value = SC_NEUTRAL, name = "Squared norm")
  }
  sc_overall_facets(sc_overall_tile_labels(p, d, opts), d, "comparison")
}

sc_overall_interaction_high <- function(d, statistic, opts) {
  d$label <- vapply(strsplit(d$terms, " / | \\+ | × ", perl = TRUE), function(terms) {
    paste(sc_overall_source(terms), collapse = " \u00d7 ")
  }, character(1))
  d$order_label <- paste("Order", d$order)
  d$label <- factor(d$label, levels = rev(unique(d$label[order(d$order, d$estimate, decreasing = TRUE)])))
  bounds <- c(min(0, d$estimate, na.rm = TRUE), max(0, d$estimate, na.rm = TRUE))
  marks <- sort(unique(c(0, bounds[abs(bounds) > .17 * diff(bounds)])))
  p <- ggplot(d, aes(estimate, label)) +
    geom_vline(xintercept = 0, colour = "grey68", linewidth = 0.4) +
    geom_segment(aes(x = 0, xend = estimate, yend = label), colour = "grey73", linewidth = 0.55) +
    geom_point(colour = sc_palette("Estimate", "interaction", opts)[[1]], size = 1.8) +
    scale_x_continuous(breaks = marks, labels = function(values) trimws(formatC(values, digits = 2, format = "g"))) +
    scale_y_discrete(labels = ggplot2::label_wrap_gen(width = 62)) +
    labs(x = if (grepl("norm squared", statistic, fixed = TRUE)) "Squared norm" else "Signed projection", y = NULL) +
    sc_overall_theme(opts) +
    theme(panel.grid.major.y = element_blank())
  fields <- c(if (length(unique(d$comparison)) > 1L) "comparison", "order_label")
  p + facet_grid(rows = vars(!!!rlang::syms(fields)), scales = "free_y", space = "free_y") +
    theme(strip.text.y.right = element_text(angle = 0))
}

sc_overall_interaction_data <- function(tables, statistic, pairwise) {
  required <- c("order", "estimate", "statistic", if (pairwise) c("source_a", "source_b") else "terms")
  d <- sc_overall_data(tables, "interactions", required, list(comparison = ""))
  eligible <- if (pairwise) {
    d$order == 2 & !is.na(d$source_a) & !is.na(d$source_b) & nzchar(d$source_a) & nzchar(d$source_b)
  } else {
    d$order > 2 & !is.na(d$terms) & nzchar(d$terms)
  }
  d <- d[!is.na(eligible) & eligible & !is.na(d$statistic) & nzchar(d$statistic), , drop = FALSE]
  if (!nrow(d)) {
    stop("No ", if (pairwise) "pairwise" else "higher-order", " interactions in this selection.", call. = FALSE)
  }
  available <- unique(d$statistic)
  if (is.null(statistic) || !nzchar(statistic)) {
    preferred <- c("Factorial projection on total", "Shapley energy cross term", "Factorial vector norm squared")
    statistic <- c(intersect(preferred, available), available)[[1]]
  }
  matched <- tolower(d$statistic) == tolower(statistic)
  if (!any(matched)) stop("No eligible interaction rows for statistic: ", statistic, call. = FALSE)
  d[matched, , drop = FALSE]
}

sc_plot_source_interaction_heatmap <- function(tables, meta, opts) {
  pairs <- sc_overall_interaction_data(tables, opts$statistic, pairwise = TRUE)
  p <- sc_overall_interaction_pairs(pairs, pairs$statistic[[1]], opts)
  sc_labels(p, opts, "Pairwise source interactions")
}

sc_plot_source_higher_order_interactions <- function(tables, meta, opts) {
  higher <- sc_overall_interaction_data(tables, opts$statistic, pairwise = FALSE)
  p <- sc_overall_interaction_high(higher, higher$statistic[[1]], opts)
  sc_labels(p, opts, "Higher-order source interactions")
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
  d$cell_scope <- cg_cell_scope(d)
  d$context <- sc_overall_context(d, c("comparison", "cell_scope"), "Overall")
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
    scale_colour_manual(values = sc_colors(meta, "source", unique(d$source), opts), guide = "none") +
    labs(x = if (share_mode) "Signed share of squared discordance" else "Signed contribution to squared discordance", y = NULL) +
    sc_overall_theme(opts)
  if (share_mode) p <- p + scale_x_continuous(labels = scales::label_percent())
  p <- sc_overall_facets(p, d, "context")
  p <- sc_add_hierarchy_keys(p, d, meta, opts)
  sc_labels(p, opts, "Source contribution forest", if (length(unique(d$context)) == 1L) d$cell_scope[1])
}
