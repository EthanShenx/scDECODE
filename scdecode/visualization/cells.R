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
  pretty <- gsub("^healthy matched$", "Matched control subtype", pretty)
  pretty <- gsub("^novel matched$", "Matched emergent subtype", pretty)
  pretty <- gsub("^novel unmatched$", "Unmatched emergent subtype", pretty)
  pretty <- gsub("^healthy unmatched$", "Unmatched control subtype", pretty)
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
  label <- sub("^Unmatched[[:space:]]*[,\u00b7\u2022][[:space:]]*none$", "No corresponding subtype", label)
  label <- gsub("[[:space:]]*[\u00b7\u2022][[:space:]]*", " / ", label)
  gsub("_+", " ", label)
}

cg_cell_scope <- function(data, sep = "  |  ") {
  field <- function(key) {
    if (!key %in% names(data)) return(rep("", nrow(data)))
    ifelse(is.na(data[[key]]), "", as.character(data[[key]]))
  }
  kind <- cg_hierarchy_display(field("cell_type"))
  state <- cg_hierarchy_display(field(if ("state" %in% names(data)) "state" else "subtype"))
  type_label <- ifelse(!nzchar(kind), "Cell type unreported",
    ifelse(kind %in% c("overall", "all"), "All cell types", paste("Cell type =", kind)))
  state_label <- ifelse(state %in% c("overall", "all"),
    ifelse(type_label == "All cell types", "", "All subtypes"), paste("Subtype =", state))
  ifelse(nzchar(state) & nzchar(state_label), paste(type_label, state_label, sep = sep), type_label)
}

cg_hierarchy_labels <- function(values) {
  labels <- cg_display_label(values)
  duplicate <- duplicated(labels) | duplicated(labels, fromLast = TRUE)
  nested <- duplicate & grepl("::", values, fixed = TRUE)
  labels[nested] <- paste(cg_display_label(sub("::.*", "", values[nested])), labels[nested], sep = " / ")
  duplicate <- duplicated(labels) | duplicated(labels, fromLast = TRUE)
  labels[duplicate] <- as.character(values[duplicate])
  labels
}

cg_hierarchy_display <- function(values) {
  values <- as.character(values)
  keys <- unique(values[!is.na(values)])
  cg_hierarchy_labels(keys)[match(values, keys)]
}

cg_hierarchy_field <- function(data, key) {
  if (key == "state" && !key %in% names(data)) key <- "subtype"
  if (!key %in% names(data)) stop("Saved subtype coordinates require a ", key, " column")
  values <- as.character(data[[key]])
  values[is.na(values) | !nzchar(values)] <- "Unresolved"
  values
}

# Kept for saved Plot Studio drafts that use this cellular palette helper.
cg_sc_colors <- function(meta, key, values, opts = meta$palette_names) sc_colors(meta, key, values, opts)

sc_plot_cell_subtype_embedding <- function(tables, meta, opts) {
  data <- sc_subtype_table(tables$embedding)
  data <- data[is.finite(data$x) & is.finite(data$y), , drop = FALSE]
  if (!nrow(data)) stop("No finite saved embedding coordinates match the filters")
  data$condition <- factor(data$condition, levels = c("Control", "Disease"))
  data$cell_type <- cg_hierarchy_field(data, "cell_type")
  data$state <- cg_hierarchy_field(data, "state")
  data$assignment <- cg_status(data$status)
  late <- grepl("novel|emergent|unresolved", data$assignment, ignore.case = TRUE)
  data <- data[order(late), , drop = FALSE]

  types <- sc_colors(meta, "cell_type", data$cell_type, opts)
  subtypes <- sc_colors(meta, "state", data$state, opts)
  assignments <- sort(unique(data$assignment))
  shapes <- c(21, 22, 24, 23, 25)
  p <- ggplot2::ggplot(data, ggplot2::aes(x, y, colour = cell_type, fill = state))
  if (length(assignments) <= length(shapes)) {
    p <- p + ggplot2::geom_point(ggplot2::aes(shape = assignment), size = 1.65, stroke = .5, alpha = .9)
  } else {
    shapes <- c(shapes, 3, 4, 8, 1, 2, 5, 6)
    p <- p + ggplot2::geom_point(shape = 21, size = 2.5, stroke = .55, alpha = .9) +
      ggplot2::geom_point(ggplot2::aes(x, y, shape = assignment), colour = "#333333",
                          size = .65, stroke = .3, inherit.aes = FALSE)
  }
  p <- p + ggplot2::scale_colour_manual(values = types, name = "Cell type", labels = cg_hierarchy_labels) +
    ggplot2::scale_fill_manual(values = subtypes, name = "Subtype", labels = cg_hierarchy_labels) +
    ggplot2::scale_shape_manual(values = setNames(rep_len(shapes, length(assignments)), assignments),
                                name = "Assignment") +
    ggplot2::guides(colour = ggplot2::guide_legend(order = 1, ncol = ceiling(length(types) / 12),
                      override.aes = list(fill = "white", shape = 21, size = 3, stroke = 1, alpha = 1)),
                    fill = ggplot2::guide_legend(order = 2, ncol = ceiling(length(subtypes) / 12),
                      override.aes = list(colour = "#444444", shape = 21, size = 3, stroke = .3, alpha = 1)),
                    shape = ggplot2::guide_legend(order = 3, position = "bottom",
                      override.aes = list(colour = "#41474B", fill = "white", size = 2.5, alpha = 1))) +
    cg_theme(opts) +
    ggplot2::theme(panel.grid.major = ggplot2::element_blank(),
                   legend.key.height = grid::unit(12, "pt"), legend.key.width = grid::unit(15, "pt"),
                   legend.spacing = grid::unit(4, "pt"),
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
      ggplot2::theme(strip.text.y = ggplot2::element_text(angle = 0))
  }
  sc_labels(p + ggplot2::labs(x = "Axis 1", y = "Axis 2"),
            opts, "Cell subtype embedding")
}

sc_plot_cell_state_embedding <- sc_plot_cell_subtype_embedding

cg_composition_palette <- function(data, meta, opts = meta$palette_names) {
  keys <- sort(unique(data$category))
  data$display_block <- ""
  palette <- sc_colors(meta, "cell_type", keys, opts)
  registry <- names(meta$palettes$cell_type)
  universe <- unique(c(registry, keys))
  if (length(universe) > 12) {
    neutral <- grepl("unresolved|^unknown$|^unassigned$", universe, ignore.case = TRUE)
    chromatic <- universe[!neutral]
    blocks <- split(chromatic, ceiling(seq_along(chromatic) / 12))
    labels <- sprintf("Category group %02d", seq_along(blocks))
    for (i in seq_along(blocks)) {
      group <- blocks[[i]]
      data$display_block[data$category %in% group] <- labels[i]
    }
    unresolved <- intersect(universe[neutral], keys)
    data$display_block[data$category %in% unresolved] <- if (length(labels)) labels[1] else "Unresolved"
    labels <- setNames(paste0(keys, " (", data$display_block[match(keys, data$category)], ")"), keys)
  } else {
    labels <- setNames(keys, keys)
  }
  list(data = data, palette = palette, labels = labels)
}

cg_subtype_composition <- function(data, meta, opts, view) {
  data$cell_type <- cg_hierarchy_field(data, "cell_type")
  data$state <- cg_hierarchy_field(data, "state")
  types <- sc_colors(meta, "cell_type", data$cell_type, opts)
  subtypes <- sc_colors(meta, "state", data$state, opts)
  data$parent <- cg_hierarchy_labels(names(types))[match(data$cell_type, names(types))]
  data$arm <- paste(data$species, data$condition, sep = "\n")
  data$column <- if (view == "group") data$arm else as.character(data$donor)
  facets <- if (length(unique(data$comparison)) > 1L) ggplot2::vars(comparison, parent) else ggplot2::vars(parent)
  breaks <- if (view == "donor" && length(types) > 4L) c(0, 1) else c(0, .5, 1)
  p <- ggplot2::ggplot(data, ggplot2::aes(column, fraction, colour = cell_type, fill = state)) +
    ggplot2::geom_col(width = .82, linewidth = .55, na.rm = TRUE) +
    ggplot2::scale_colour_manual(values = types, name = "Cell type", labels = cg_hierarchy_labels) +
    ggplot2::scale_fill_manual(values = subtypes, name = "Subtype", labels = cg_hierarchy_labels) +
    ggplot2::guides(colour = ggplot2::guide_legend(order = 1, override.aes = list(fill = "white", linewidth = 1.1)),
                    fill = ggplot2::guide_legend(order = 2, ncol = ceiling(length(subtypes) / 12),
                      override.aes = list(colour = "white"))) +
    ggplot2::scale_y_continuous(labels = scales::label_percent(), breaks = breaks,
                                expand = ggplot2::expansion(mult = c(0, .05))) +
    ggplot2::coord_cartesian(ylim = c(0, 1)) +
    cg_theme(opts) + ggplot2::theme(panel.grid.major.x = ggplot2::element_blank(),
                                    legend.key.height = grid::unit(12, "pt"))
  if (view == "donor") {
    p <- p + ggplot2::facet_grid(facets, ggplot2::vars(arm), scales = "free_x", labeller = ggplot2::label_wrap_gen(17)) +
      ggplot2::theme(strip.text.y = ggplot2::element_text(angle = 0), panel.spacing.y = grid::unit(.9, "lines"),
                     axis.text.x = ggplot2::element_text(angle = 90, hjust = 1))
  } else {
    p <- p + ggplot2::facet_wrap(facets, ncol = min(2L, length(types)), scales = "free_x", labeller = ggplot2::label_wrap_gen(25))
  }
  sc_labels(p + ggplot2::labs(x = if (view == "donor") "Biological replicate" else NULL,
                              y = "Fraction within cell type"), opts, "Subtype composition")
}

sc_plot_cell_composition <- function(tables, meta, opts) {
  data <- sc_subtype_table(tables$composition)
  desired <- opts$view
  within_type <- identical(desired, "subtype") || !any(data$level == "type")
  take <- if (within_type) data$level %in% c("state", "subtype") else data$level == "type"
  data <- data[take, , drop = FALSE]
  if (!nrow(data)) stop("No saved composition estimates match the requested cell hierarchy level")
  views <- intersect(c("donor", "group"), unique(as.character(data$view)))
  if (is.null(desired) || !nzchar(desired) || desired %in% c("type", "subtype")) {
    desired <- if ("donor" %in% views) "donor" else "group"
  }
  if (!desired %in% views) stop("The requested composition view is absent from the bundle")
  data <- data[data$view == desired, , drop = FALSE]
  data$condition <- factor(data$condition, levels = c("Control", "Disease"))
  if (within_type) return(cg_subtype_composition(data, meta, opts, desired))
  data$category <- as.character(data$cell_type)
  data$category[is.na(data$category) | !nzchar(data$category)] <- "Unresolved"
  data$context <- if (length(unique(data$comparison)) > 1L) as.character(data$comparison) else ""
  styled <- cg_composition_palette(data, meta, opts)
  data <- styled$data
  data$column <- if (desired == "donor") as.character(data$donor) else as.character(data$condition)
  labels <- setNames(cg_hierarchy_labels(styled$labels), names(styled$labels))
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
            opts, "Cell composition")
}
