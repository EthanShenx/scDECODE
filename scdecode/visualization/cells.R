# Cellular landscape plots use saved assignments, probabilities and intervals.

cg_caption <- function(...) {
  values <- unlist(list(...), use.names = FALSE)
  if (!length(values)) return(NULL)
  paste(as.character(values[!is.na(values) & nzchar(values)]), collapse = "\n")
}

cg_theme <- function(opts) {
  size <- opts$base_size
  if (is.null(size)) size <- 11
  theme_scdecode(base_size = size)
}

cg_rows <- function(data, values, sep = " / ") {
  vapply(seq_len(nrow(data)), function(i) {
    keys <- vapply(values, function(key) {
      if (!key %in% names(data)) return("")
      value <- as.character(data[[key]][i])
      if (is.na(value)) "" else value
    }, character(1))
    paste(keys[nzchar(keys)], collapse = sep)
  }, character(1))
}

cg_context <- function(data, keys = c("comparison", "cell_type", "state")) {
  data$context <- cg_rows(data, keys)
  data
}

cg_status <- function(status) {
  value <- tolower(gsub("[[:space:]-]+", "_", as.character(status)))
  value[is.na(value)] <- "unresolved"
  pretty <- gsub("[_]+", " ", value)
  pretty <- gsub("^healthy matched$", "Matched control state", pretty)
  pretty <- gsub("^novel matched$", "Matched emergent state", pretty)
  pretty <- gsub("^novel unmatched$", "Unmatched emergent state", pretty)
  pretty <- gsub("^healthy unmatched$", "Unmatched control state", pretty)
  pretty <- gsub("^unresolved$", "Unresolved", pretty)
  pretty <- gsub("^practical absence$|^practically absent$", "Practical absence", pretty)
  pretty <- gsub("^insufficient sampling$", "Insufficient sampling", pretty)
  pretty <- gsub("^unresolved detection$", "Unresolved detection", pretty)
  pretty <- gsub("^matched$|^reciprocal$", "Reciprocal match", pretty)
  tools::toTitleCase(pretty)
}

cg_display_label <- function(label) {
  label <- as.character(label)
  label <- sub("^.*::healthy_shared::", "Shared control ", label)
  label <- sub("^.*::healthy_unmatched::", "Unmatched control ", label)
  label <- sub("^.*::novel_unmatched::", "Unmatched emergent ", label)
  label <- sub("^.*::novel_shared::", "Shared emergent ", label)
  label <- sub("^.*::unresolved$|^__unresolved(_type)?__$", "Unresolved", label)
  label <- sub("^Unmatched[[:space:]]*[\u00b7\u2022][[:space:]]*none$", "No corresponding state", label)
  label <- gsub("[[:space:]]*[\u00b7\u2022][[:space:]]*", " / ", label)
  gsub("_+", " ", label)
}

cg_five_shapes <- function(values) {
  names <- unique(as.character(values))
  palette <- c(21, 22, 24, 23, 25, 3, 4, 8, 1, 2, 5, 6)
  result <- setNames(rep_len(palette, length(names)), names)
  result[grepl("^Unresolved|Unknown|Insufficient", names, ignore.case = TRUE)] <- 4
  result[grepl("^Practical", names, ignore.case = TRUE)] <- 1
  result
}

cg_sc_colors <- function(meta, key, values) {
  values <- unique(as.character(values))
  colors <- sc_colors(meta, key, values)
  colors[grepl("unresolved|^unknown$|^unassigned$", names(colors), ignore.case = TRUE)] <- SC_NEUTRAL
  colors
}

sc_plot_cell_state_embedding <- function(tables, meta, opts) {
  data <- tables$embedding
  data <- data[is.finite(data$x) & is.finite(data$y), , drop = FALSE]
  if (!nrow(data)) stop("No finite saved embedding coordinates match the filters")
  data$condition <- factor(data$condition, levels = c("Control", "Disease"))
  data$display_status <- cg_status(data$status)
  data$display_state <- as.character(data$state)
  data$display_state[grepl("unresolved", data$display_status, ignore.case = TRUE)] <- "Unresolved"
  state_colors <- cg_sc_colors(meta, "state", data$display_state)
  chromatic <- !grepl("unresolved|^unknown$|^unassigned$", names(state_colors), ignore.case = TRUE)
  many_states <- length(unique(data$display_state)) > 12 || any(state_colors[chromatic] == SC_NEUTRAL)
  if (many_states) {
    # Group states by lineage when a shared legend cannot encode them individually.
    data$color_value <- as.character(data$cell_type)
    field <- "cell_type"
    legend <- "Parent cell type"
    if (length(unique(data$color_value)) > 12) {
      data$color_value <- data$display_status
      field <- "status"
      legend <- "Assignment"
    }
  } else {
    data$color_value <- data$display_state
    field <- "state"
    legend <- "Cell state"
  }
  palette <- cg_sc_colors(meta, field, data$color_value)
  if (field == "status") palette <- sc_palette(data$color_value, field)
  same_hue_pair <- length(palette) == 2L && length(unique(palette)) == 1L && field != "status"
  if (same_hue_pair) {
    data$point_symbol <- if (length(unique(data$display_status)) == 1L) {
      cg_display_label(data$color_value)
    } else {
      paste0(cg_display_label(data$color_value), " (", data$display_status, ")")
    }
  } else {
    data$point_symbol <- data$display_status
  }
  data <- data[order(grepl("novel|emergent|unresolved", data$display_status, ignore.case = TRUE)), , drop = FALSE]
  p <- ggplot2::ggplot(data, ggplot2::aes(x = x, y = y, fill = color_value, shape = point_symbol)) +
    ggplot2::geom_point(size = 0.83, stroke = .20, alpha = .69, color = "#29343A") +
    ggplot2::scale_fill_manual(values = palette, name = legend, labels = cg_display_label) +
    ggplot2::scale_shape_manual(values = cg_five_shapes(data$point_symbol),
                                name = if (same_hue_pair) legend else "Assignment") +
    ggplot2::guides(fill = if (same_hue_pair) "none" else ggplot2::guide_legend(
                      override.aes = list(shape = 21, size = 2.7, alpha = 1)),
                    shape = ggplot2::guide_legend(override.aes = list(size = 2.6, alpha = 1))) +
    cg_theme(opts) +
    ggplot2::theme(panel.grid.major = ggplot2::element_blank(),
                   axis.text = ggplot2::element_blank(), axis.ticks = ggplot2::element_blank())
  if (length(unique(data$comparison)) > 1L) {
    data$arm <- paste(data$species, data$condition)
    bounds <- do.call(rbind, lapply(split(data, data$comparison), function(block) {
      arms <- unique(block$arm)
      extents <- data.frame(x = range(block$x), y = range(block$y))
      do.call(rbind, lapply(arms, function(arm) {
        transform(extents, comparison = block$comparison[1], arm = arm)
      }))
    }))
    p$data <- data
    p <- p + ggplot2::geom_blank(data = bounds, mapping = ggplot2::aes(x, y), inherit.aes = FALSE) +
      ggplot2::facet_wrap(ggplot2::vars(comparison, arm), ncol = 4, scales = "free",
                          labeller = ggplot2::label_wrap_gen(22))
  } else {
    p <- p + ggplot2::facet_grid(ggplot2::vars(species), ggplot2::vars(condition), drop = FALSE) +
      ggplot2::theme(strip.text.y = ggplot2::element_text(angle = 0, face = "bold"))
  }
  sc_labels(p + ggplot2::labs(x = "Axis 1", y = "Axis 2"),
            opts, "Cell state embedding",
            caption = if (length(unique(data$comparison)) > 1L) "Coordinates are shared within each comparison.")
}

cg_composition_palette <- function(data, roles, meta) {
  keys <- sort(unique(data$category))
  data$display_block <- ""
  palette <- cg_sc_colors(meta, roles, keys)
  registry <- names(meta$palettes[[roles]])
  universe <- unique(c(registry, keys))
  if (length(universe) > 12) {
    neutral <- grepl("unresolved|^unknown$|^unassigned$", universe, ignore.case = TRUE)
    chromatic <- universe[!neutral]
    blocks <- split(chromatic, ceiling(seq_along(chromatic) / 12))
    palette <- setNames(character(length(keys)), keys)
    labels <- sprintf("Category group %02d", seq_along(blocks))
    native <- RColorBrewer::brewer.pal(12, "Paired")
    for (i in seq_along(blocks)) {
      group <- blocks[[i]]
      data$display_block[data$category %in% group] <- labels[i]
      colors <- setNames(native[seq_along(group)], group)
      shown <- intersect(group, keys)
      palette[shown] <- colors[shown]
    }
    unresolved <- intersect(universe[neutral], keys)
    palette[unresolved] <- SC_NEUTRAL
    data$display_block[data$category %in% unresolved] <- if (length(labels)) labels[1] else "Unresolved"
    labels <- setNames(paste0(keys, " (", data$display_block[match(keys, data$category)], ")"), keys)
  } else {
    labels <- setNames(keys, keys)
  }
  list(data = data, palette = palette, labels = labels)
}

sc_plot_cell_composition <- function(tables, meta, opts) {
  data <- tables$composition
  views <- intersect(c("donor", "group"), unique(as.character(data$view)))
  desired <- opts$view
  level <- opts$level
  if (!is.null(desired) && desired %in% c("type", "state")) {
    level <- desired
    desired <- NULL
  }
  if (is.null(desired) || !nzchar(desired)) desired <- if ("donor" %in% views) "donor" else "group"
  if (!desired %in% views) stop("The requested composition view is absent from the bundle")
  data <- data[data$view == desired, , drop = FALSE]
  if (is.null(level) && any(data$level == "type")) level <- "type"
  if (!is.null(level)) data <- data[data$level == level, , drop = FALSE]
  if (!nrow(data)) stop("No saved composition estimates match the filters")
  data$condition <- factor(data$condition, levels = c("Control", "Disease"))
  data$category <- ifelse(data$level == "state", as.character(data$state), as.character(data$cell_type))
  data$category[is.na(data$category) | !nzchar(data$category)] <- "Unresolved"
  data$comparison <- as.character(data$comparison)
  data$context <- ifelse(data$level == "state", cg_display_label(data$cell_type), "")
  if (length(unique(data$comparison)) > 1L) data$context <- cg_rows(data, c("comparison", "context"))
  key <- if (length(unique(data$level)) == 1 && all(data$level == "type")) "cell_type" else "state"
  styled <- cg_composition_palette(data, key, meta)
  data <- styled$data
  data$column <- if (desired == "donor") as.character(data$donor) else as.character(data$condition)
  legend <- if (key == "cell_type") "Cell type" else "Cell state"
  labels <- cg_display_label(styled$labels)
  p <- ggplot2::ggplot(data, ggplot2::aes(x = column, y = fraction, fill = category))
  if (length(styled$palette) == 2L && length(unique(styled$palette)) == 1L) {
    styles <- setNames(c("solid", "dashed"), names(styled$palette))
    p <- p + ggplot2::geom_col(ggplot2::aes(linetype = category), width = .82,
                               color = SC_INK, linewidth = .34, na.rm = TRUE) +
      ggplot2::scale_linetype_manual(values = styles, labels = labels, name = legend)
  } else {
    p <- p + ggplot2::geom_col(width = .82, color = "white", linewidth = .15, na.rm = TRUE)
  }
  max_columns <- max(lengths(split(data$column, list(data$species, data$condition)) |> lapply(unique)))
  angle <- if (max_columns > 8L) 50 else if (max_columns > 4L) 30 else 0
  p <- p + ggplot2::scale_fill_manual(values = styled$palette, labels = labels, name = legend) +
    ggplot2::scale_y_continuous(labels = scales::label_percent(), breaks = seq(0, 1, .25),
                                expand = ggplot2::expansion(mult = c(0, .06))) +
    ggplot2::coord_cartesian(ylim = c(0, 1)) + cg_theme(opts) +
    ggplot2::theme(axis.text.x = ggplot2::element_text(angle = angle, hjust = if (angle) 1 else .5),
                   panel.grid.major.x = ggplot2::element_blank())
  if (any(nzchar(data$display_block))) {
    p <- p + ggplot2::facet_wrap(ggplot2::vars(context, display_block, species, condition),
                                  ncol = 2, scales = "free_x", labeller = ggplot2::label_wrap_gen(30))
  } else if (any(nzchar(data$context))) {
    p <- p + ggplot2::facet_wrap(ggplot2::vars(context, species, condition), ncol = 2,
                                scales = "free_x", labeller = ggplot2::label_wrap_gen(30))
  } else {
    data$arm <- paste(data$species, data$condition)
    p$data <- data
    p <- p + ggplot2::facet_wrap(ggplot2::vars(arm), ncol = 2, scales = "free_x")
  }
  sc_labels(p + ggplot2::labs(x = if (desired == "donor") "Biological replicate" else NULL,
                             y = "Captured cell fraction"),
            opts, "Cell composition",
            caption = if (any(nzchar(data$display_block))) "Separated stacks share a denominator and show partial totals.")
}

cg_sankey_layout <- function(data) {
  data <- data[is.finite(data$weight) & data$weight > 0, , drop = FALSE]
  if (!nrow(data)) return(NULL)
  data$left <- ifelse(is.na(data$state_a) | !nzchar(data$state_a), "No corresponding state", as.character(data$state_a))
  data$right <- ifelse(is.na(data$state_b) | !nzchar(data$state_b), "No corresponding state", as.character(data$state_b))
  data$link <- seq_len(nrow(data))
  weight <- sum(data$weight)
  positions <- list()
  nodes <- list()
  for (side in c("left", "right")) {
    other <- if (side == "left") "right" else "left"
    labels <- unique(data[[side]][order(data[[side]] == "No corresponding state", data[[side]])])
    gap <- weight * .032
    height <- weight + gap * max(length(labels) - 1L, 0L)
    cursor <- height
    y <- numeric(nrow(data))
    for (label in labels) {
      links <- which(data[[side]] == label)
      links <- links[order(data[[other]][links])]
      steps <- cumsum(data$weight[links])
      y[links] <- cursor - steps
      nodes[[length(nodes) + 1L]] <- data.frame(
        side = side, name = label, ymin = (cursor - tail(steps, 1L)) / height, ymax = cursor / height
      )
      cursor <- cursor - tail(steps, 1L) - gap
    }
    positions[[side]] <- list(low = y / height, thickness = data$weight / height)
  }
  # A shared denominator keeps each individual link equally wide at both endpoints.
  h <- weight + weight * .032 * max(length(unique(data$left)) - 1L, length(unique(data$right)) - 1L)
  for (side in c("left", "right")) {
    height <- weight + weight * .032 * (length(unique(data[[side]])) - 1L)
    scale <- height / h
    positions[[side]]$low <- positions[[side]]$low * scale + (1 - scale) / 2
    positions[[side]]$thickness <- positions[[side]]$thickness * scale
    for (i in seq_along(nodes)) {
      if (nodes[[i]]$side == side) {
        nodes[[i]]$ymin <- nodes[[i]]$ymin * scale + (1 - scale) / 2
        nodes[[i]]$ymax <- nodes[[i]]$ymax * scale + (1 - scale) / 2
      }
    }
  }
  x <- seq(.035, .965, length.out = 48)
  interpolation <- seq(0, 1, length.out = length(x))
  interpolation <- interpolation^2 * (3 - 2 * interpolation)
  polygons <- lapply(data$link, function(i) {
    bottom <- (1 - interpolation) * positions$left$low[i] + interpolation * positions$right$low[i]
    top <- bottom + positions$left$thickness[i]
    data.frame(x = c(x, rev(x)), y = c(bottom, rev(top)), link = i,
               status = data$display_status[i], context = data$context[i])
  })
  nodes <- do.call(rbind, nodes)
  nodes$name <- cg_display_label(nodes$name)
  nodes$context <- data$context[1]
  nodes$x <- ifelse(nodes$side == "left", 0, 1)
  nodes$just <- ifelse(nodes$side == "left", 1, 0)
  nodes$sign <- ifelse(nodes$side == "left", -1, 1)
  list(links = do.call(rbind, polygons), nodes = nodes)
}

sc_plot_state_matching_sankey <- function(tables, meta, opts) {
  data <- tables$matching
  context <- if (length(unique(data$comparison)) == 1L) "cell_type" else c("comparison", "cell_type")
  data <- cg_context(data, context)
  data$display_status <- cg_status(data$status)
  pieces <- Filter(Negate(is.null), lapply(split(data, data$context), cg_sankey_layout))
  if (!length(pieces)) stop("No positive documented state-matching weights match the filters")
  links <- do.call(rbind, lapply(pieces, "[[", "links"))
  nodes <- do.call(rbind, lapply(pieces, "[[", "nodes"))
  headings <- unique(data[, c("context", "species_a", "species_b"), drop = FALSE])
  headings <- rbind(data.frame(context = headings$context, x = 0, text = headings$species_a),
                    data.frame(context = headings$context, x = 1, text = headings$species_b))
  colors <- sc_palette(links$status, "status")
  greys <- RColorBrewer::brewer.pal(4, "Greys")
  colors[grepl("No Correspond|Unmatched", names(colors), ignore.case = TRUE)] <- greys[3]
  colors[grepl("Ambiguous", names(colors), ignore.case = TRUE)] <- greys[2]
  style <- setNames(rep("solid", length(colors)), names(colors))
  style[grepl("Ambiguous", names(style), ignore.case = TRUE)] <- "dotted"
  style[grepl("No Correspond|Unmatched", names(style), ignore.case = TRUE)] <- "dashed"
  p <- ggplot2::ggplot() +
    ggplot2::geom_polygon(data = links, mapping = ggplot2::aes(x, y, group = link, fill = status, linetype = status),
                          alpha = .74, color = "#4B575D", linewidth = .19) +
    ggplot2::geom_rect(data = nodes, mapping = ggplot2::aes(xmin = x-.034, xmax = x+.034, ymin = ymin, ymax = ymax),
                       fill = "#516269", color = "white", linewidth = .24) +
    ggplot2::geom_text(data = nodes, mapping = ggplot2::aes(x = x + .052 * sign, y = (ymin+ymax)/2, label = name, hjust = just),
                       size = sc_text_size(opts), check_overlap = TRUE, color = "#26343A") +
    ggplot2::geom_text(data = headings, mapping = ggplot2::aes(x, y = 1.06, label = text),
                       size = sc_text_size(opts), fontface = "bold", color = "#26343A") +
    ggplot2::scale_fill_manual(values = colors, name = "Match status") +
    ggplot2::scale_linetype_manual(values = style, name = "Match status") +
    ggplot2::coord_cartesian(xlim = c(-.45, 1.45), ylim = c(-.02, 1.10), clip = "off") +
    cg_theme(opts) + ggplot2::theme(axis.title = ggplot2::element_blank(), axis.text = ggplot2::element_blank(),
                                  axis.ticks = ggplot2::element_blank(), panel.grid.major = ggplot2::element_blank())
  if (length(pieces) > 1L) p <- p + ggplot2::facet_wrap(ggplot2::vars(context), ncol = 1)
  measures <- unique(as.character(data$weight_scale))
  sc_labels(p, opts, "Cross-species state correspondence",
            subtitle = if (length(unique(data$comparison)) == 1L) unique(data$comparison),
            caption = paste("Within each panel, link width encodes", paste(tolower(measures[!is.na(measures)]), collapse = ", ")))
}

sc_plot_emergent_state <- function(tables, meta, opts) {
  data <- tables$emergent
  use <- grepl("novel|emergent|unmatched", data$state, ignore.case = TRUE) |
    grepl("matched|emergent|practical", data$status, ignore.case = TRUE)
  if (any(use)) data <- data[data$comparison %in% data$comparison[use], , drop = FALSE]
  data$display_status <- cg_status(data$status)
  data$row_name <- paste(cg_display_label(data$cell_type), cg_display_label(data$state), sep = "\n")
  data$row_name <- factor(data$row_name, levels = rev(unique(data$row_name)))
  points <- data[is.finite(data$estimate), , drop = FALSE]
  intervals <- points[is.finite(points$lower) & is.finite(points$upper), , drop = FALSE]
  missing <- data[!is.finite(data$estimate), , drop = FALSE]
  colors <- cg_sc_colors(meta, "species", data$species)
  split_species <- length(colors) == 2L && length(unique(colors)) == 1L
  if (nrow(missing)) {
    missing$label <- if (split_species) missing$display_status else paste(missing$species, missing$display_status)
  }
  dodged <- ggplot2::position_dodge(width = if (split_species) 0 else .56, orientation = "y")
  p <- ggplot2::ggplot(data, ggplot2::aes(y = row_name, group = species)) +
    ggplot2::geom_blank(ggplot2::aes(x = 0)) +
    ggplot2::geom_vline(xintercept = 0, linetype = 2, color = "#9AA7AB", linewidth = .35) +
    ggplot2::geom_errorbar(data = intervals, mapping = ggplot2::aes(xmin = lower, xmax = upper, color = species),
                          width = .18, linewidth = .55, orientation = "y", position = dodged) +
    ggplot2::geom_point(data = points, mapping = ggplot2::aes(x = estimate, color = species, shape = display_status),
                        size = 2.75, stroke = .8, position = dodged) +
    ggplot2::scale_color_manual(values = colors, name = "Species", guide = if (split_species) "none" else "legend") +
    ggplot2::scale_shape_manual(values = cg_five_shapes(data$display_status), name = "Sampling status") +
    ggplot2::scale_x_continuous(labels = scales::label_percent(),
                               expand = ggplot2::expansion(mult = c(.06, .08))) +
    cg_theme(opts)
  if (nrow(missing)) p <- p + ggplot2::geom_text(data = missing, mapping = ggplot2::aes(x = Inf, label = label),
                                                color = "#59666C", hjust = 1.03, size = sc_text_size(opts),
                                                position = dodged)
  if (split_species && length(unique(data$comparison)) > 1L) {
    p <- p + ggplot2::facet_grid(ggplot2::vars(comparison), ggplot2::vars(species), scales = "free_y")
  } else if (split_species) {
    p <- p + ggplot2::facet_wrap(ggplot2::vars(species), nrow = 1)
  } else if (length(unique(data$comparison)) > 1L) {
    p <- p + ggplot2::facet_wrap(ggplot2::vars(comparison), ncol = 1, scales = "free_y")
  }
  sc_labels(p + ggplot2::labs(x = "Disease − control captured occupancy", y = NULL),
            opts, "Disease-emergent and unmatched states",
            subtitle = if (length(unique(data$comparison)) == 1L) unique(data$comparison),
            caption = if (any(grepl("practical", data$display_status, ignore.case = TRUE))) {
              "Practical absence uses the saved upper occupancy bound."
            })
}
