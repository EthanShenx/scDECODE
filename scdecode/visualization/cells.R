# Cellular landscape plots use saved assignments and captured cell-type fractions.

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

cg_composition_palette <- function(data, meta) {
  keys <- sort(unique(data$category))
  data$display_block <- ""
  palette <- cg_sc_colors(meta, "cell_type", keys)
  registry <- names(meta$palettes$cell_type)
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
  data <- data[data$level == "type", , drop = FALSE]
  if (!nrow(data)) stop("No saved cell-type composition estimates match the filters")
  views <- intersect(c("donor", "group"), unique(as.character(data$view)))
  desired <- opts$view
  if (is.null(desired) || !nzchar(desired) || desired == "type") {
    desired <- if ("donor" %in% views) "donor" else "group"
  }
  if (!desired %in% views) stop("The requested composition view is absent from the bundle")
  data <- data[data$view == desired, , drop = FALSE]
  data$condition <- factor(data$condition, levels = c("Control", "Disease"))
  data$category <- as.character(data$cell_type)
  data$category[is.na(data$category) | !nzchar(data$category)] <- "Unresolved"
  data$context <- if (length(unique(data$comparison)) > 1L) as.character(data$comparison) else ""
  styled <- cg_composition_palette(data, meta)
  data <- styled$data
  data$column <- if (desired == "donor") as.character(data$donor) else as.character(data$condition)
  labels <- cg_display_label(styled$labels)
  p <- ggplot2::ggplot(data, ggplot2::aes(x = column, y = fraction, fill = category))
  if (length(styled$palette) == 2L && length(unique(styled$palette)) == 1L) {
    styles <- setNames(c("solid", "dashed"), names(styled$palette))
    p <- p + ggplot2::geom_col(ggplot2::aes(linetype = category), width = .82,
                               color = SC_INK, linewidth = .34, na.rm = TRUE) +
      ggplot2::scale_linetype_manual(values = styles, labels = labels, name = "Cell type")
  } else {
    p <- p + ggplot2::geom_col(width = .82, color = "white", linewidth = .15, na.rm = TRUE)
  }
  max_columns <- max(lengths(split(data$column, list(data$species, data$condition)) |> lapply(unique)))
  angle <- if (max_columns > 8L) 50 else if (max_columns > 4L) 30 else 0
  p <- p + ggplot2::scale_fill_manual(values = styled$palette, labels = labels, name = "Cell type") +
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
