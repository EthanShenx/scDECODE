# Hierarchy markers use independent aesthetics so quantitative colour scales remain available.
sc_hierarchy_geom <- function(key, shape, has_x, has_y, dx, dy) {
  force(key)
  force(shape)
  force(has_x)
  force(has_y)
  force(dx)
  force(dy)
  defaults <- ggplot2::aes(size = 2.4, stroke = .3, colour = "#46515A", alpha = 1)
  defaults[[key]] <- rlang::quo(NA_character_)
  ggplot2::ggproto(NULL, ggplot2::Geom,
    default_aes = defaults, optional_aes = c("x", "y"),
    draw_key = function(data, params, size) {
      data$fill <- data[[key]]
      data$shape <- shape
      ggplot2::draw_key_point(data, params, size)
    },
    draw_panel = function(data, panel_params, coord) {
      points <- coord$transform(data, panel_params)
      x <- if (has_x) points$x else rep(0, nrow(points))
      y <- if (has_y) points$y else rep(1, nrow(points))
      grid::pointsGrob(
        grid::unit(x, "native") + grid::unit(dx, "pt"),
        grid::unit(y, "native") + grid::unit(dy, "pt"),
        pch = shape, size = grid::unit(7, "pt"),
        gp = grid::gpar(fill = points[[key]], col = "#46515A", lwd = .55)
      )
    }
  )
}

sc_add_hierarchy_keys <- function(p, rows, meta, opts, y = NULL, x = NULL, legend_only = FALSE) {
  facets <- unique(unlist(lapply(p$facet$params[c("facets", "rows", "cols")], names), use.names = FALSE))
  width <- if (is.null(opts$width)) 7 else opts$width
  size <- if (is.null(opts$base_size)) 11 else opts$base_size
  guides_width <- 0
  for (key in intersect(c("cell_type", "state"), names(rows))) {
    values <- as.character(rows[[key]])
    cols <- unique(c(facets, x, y, key))
    selection <- unique(rows[!is.na(values) & !values %in% c("", "overall", "all"), cols, drop = FALSE])
    if (!nrow(selection)) next
    values <- sort(unique(as.character(selection[[key]])))
    palette <- sc_colors(meta, key, values, opts)
    wrapped <- lapply(cg_hierarchy_labels(values), strwrap, width = 30)
    labels <- vapply(wrapped, paste, character(1), collapse = "\n")
    item_width <- 18 + size * .58 * max(nchar(unlist(wrapped)))
    ncol <- min(length(values), max(1L, floor((width * 72 - 65) / item_width)))
    guides_width <- guides_width + 60 + ncol * item_width
    is_type <- key == "cell_type"
    aesthetic <- if (is_type) "cell_type_key" else "subtype_key"
    title <- if (is_type) "Cell type" else "Subtype"
    dx <- (if (is.null(x)) 5 else -4) + (if (is_type) 0 else 8)
    mapping <- ggplot2::aes()
    for (axis in names(c(x = x, y = y))) {
      column <- if (axis == "x") x else y
      mapping[[axis]] <- rlang::new_quosure(rlang::sym(column))
    }
    mapping[[aesthetic]] <- rlang::new_quosure(rlang::sym(key))
    geom <- sc_hierarchy_geom(aesthetic, if (is_type) 22 else 21, !is.null(x), !is.null(y),
                              dx, if (is.null(y)) -4.5 else 0)
    if (legend_only) geom$draw_panel <- ggplot2::GeomBlank$draw_panel
    p <- p + ggplot2::layer(data = selection, mapping = mapping, stat = "identity", geom = geom,
                            position = "identity", inherit.aes = FALSE) +
      ggplot2::scale_colour_manual(aesthetics = aesthetic, name = title, values = palette,
        breaks = values, labels = labels,
        guide = ggplot2::guide_legend(position = "bottom", ncol = ncol, order = if (is_type) 4 else 5,
                                     theme = ggplot2::theme(legend.byrow = TRUE)))
  }
  if (guides_width > 0) {
    p <- p + ggplot2::theme(legend.box = if (guides_width > width * 72 * .8) "vertical" else "horizontal",
                            legend.location = "plot")
  }
  p
}
