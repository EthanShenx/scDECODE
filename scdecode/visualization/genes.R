# Direct attribution and reporter-independent molecular displays.

CG_SOURCES <- c(SC_SOURCE_LABELS, overall = "Overall")

cg_source_label <- function(values) {
  sc_source_label(values, CG_SOURCES)
}

cg_heatmap_y <- function(data) {
  has_keys <- any(vapply(intersect(c("cell_type", "state"), names(data)), function(key) {
    values <- data[[key]]
    any(!is.na(values) & !values %in% c("", "overall", "all"))
  }, logical(1)))
  # Separate the facet markers from scientific tiles, keeping each gene at its original position.
  expansion <- if (has_keys) ggplot2::expansion(mult = c(0, .14), add = c(.6, .8)) else ggplot2::expansion(add = .6)
  ggplot2::scale_y_discrete(expand = expansion, guide = ggplot2::guide_axis(check.overlap = TRUE))
}

cg_gradient <- function(values, aesthetic = c("fill", "colour"), name, compact = FALSE, opts = list(), signed = TRUE) {
  aesthetic <- match.arg(aesthetic)
  colors <- if (signed) sc_diverging(opts) else sc_sequential(opts)
  values <- values[is.finite(values)]
  limit <- if (length(values)) max(abs(values)) else 0
  breaks <- if (limit == 0) 0 else if (!compact) ggplot2::waiver() else if (signed) c(-limit, 0, limit) else c(0, limit)
  limit <- if (limit == 0) 1 else limit
  scale <- if (aesthetic == "fill") ggplot2::scale_fill_gradientn else ggplot2::scale_colour_gradientn
  labels <- if (compact) {
    function(x) vapply(x, function(value) format(signif(value, 2), trim = TRUE), character(1))
  } else {
    scales::label_number()
  }
  scale(colours = colors,
        limits = c(if (signed) -limit else 0, limit), breaks = breaks, na.value = SC_NEUTRAL, name = name,
        labels = labels)
}

cg_genes <- function(data, opts) {
  if (!nrow(data)) return(data)
  n <- opts$top_genes
  if (is.null(n)) n <- 20L
  if (!is.finite(n) || n < 1) stop("The displayed gene count must be positive")
  rank <- if ("rank_score" %in% names(data)) as.numeric(data$rank_score) else abs(data$estimate)
  rank[!is.finite(rank)] <- -Inf
  data <- data[order(-rank, as.character(data$gene), method = "radix"), , drop = FALSE]
  keep <- head(unique(as.character(data$gene)), n)
  data$gene <- factor(as.character(data$gene), levels = rev(keep))
  data[!is.na(data$gene), , drop = FALSE]
}

sc_plot_source_gene_heatmap <- function(tables, meta, opts) {
  data <- sc_subtype_table(tables$attribution)
  data$cell_scope <- cg_cell_scope(data)
  data <- cg_context(data, c("comparison", "cell_scope"))
  data <- data[data$source != "overall", , drop = FALSE]
  if (!nrow(data)) stop("No saved source-specific gene attributions match the filters")
  data <- cg_genes(data, opts)
  scopes <- unique(cg_cell_scope(data))
  ordered <- levels(data$gene)
  data$source <- cg_source_label(data$source)
  data$coordinate <- "Gene attribution"
  keys <- c(intersect(c("cell_type", "state"), names(data)), "context", "coordinate", "gene", "source", "estimate")
  data <- data[, keys]
  occupancy <- sc_subtype_table(tables$gene_free)
  if (!is.null(occupancy) && nrow(occupancy)) {
    occupancy$cell_scope <- cg_cell_scope(occupancy)
    occupancy <- cg_context(occupancy, c("comparison", "cell_scope"))
    occupancy <- occupancy[occupancy$context %in% data$context & occupancy$source != "overall", , drop = FALSE]
    if (nrow(occupancy)) {
      occupancy$gene <- "Occupancy"
      occupancy$source <- cg_source_label(occupancy$source)
      occupancy$coordinate <- "Gene-free"
      data <- rbind(data, occupancy[, keys])
      ordered <- c("Occupancy", ordered)
    }
  }
  data$gene <- factor(data$gene, levels = ordered)
  source_levels <- unique(c(intersect(unname(CG_SOURCES), data$source), data$source))
  data$source <- factor(data$source, levels = source_levels)
  data$coordinate <- factor(data$coordinate, levels = c("Gene attribution", "Gene-free"))
  p <- ggplot2::ggplot(data, ggplot2::aes(x = source, y = gene, fill = estimate)) +
    ggplot2::geom_tile(color = "white", linewidth = .31) +
    cg_gradient(data$estimate, name = "Signed\ncontribution", compact = TRUE, opts = opts) +
    cg_heatmap_y(data) +
    ggplot2::scale_x_discrete(labels = sc_source_axis_labels, guide = ggplot2::guide_axis(n.dodge = 2)) +
    cg_theme(opts) +
    ggplot2::theme(panel.grid.major = ggplot2::element_blank(), axis.ticks.y = ggplot2::element_blank(),
                   strip.text.y.right = ggplot2::element_text(angle = -90, hjust = .5, vjust = .5))
  high_card <- length(unique(data$context)) > 1L
  if (high_card || length(unique(as.character(data$coordinate))) > 1L) {
    p <- if (high_card) {
      p + ggplot2::facet_grid(ggplot2::vars(context, coordinate), scales = "free_y", space = "free_y")
    } else {
      p + ggplot2::facet_grid(ggplot2::vars(coordinate), scales = "free_y", space = "free_y")
    }
    # A vertical strip needs room for its label even in the single occupancy row.
    strips <- unique(data[c("context", "coordinate")])
    strips <- strips[order(strips$context, strips$coordinate), , drop = FALSE]
    heights <- lapply(strips$coordinate, function(group) {
      if (group == "Gene-free") {
        grid::grobWidth(grid::textGrob("Gene-free", gp = grid::gpar(fontsize = opts$base_size))) +
          grid::unit(6, "pt")
      } else grid::unit(1, "null")
    })
    p <- p + ggplot2::theme(panel.heights = do.call(grid::unit.c, heights))
  }
  subtitle <- "Weighted by captured cell abundance"
  if (length(scopes) == 1L) subtitle <- paste(scopes, subtitle, sep = "\n")
  p <- sc_add_hierarchy_keys(p, data, meta, opts)
  sc_labels(p + ggplot2::labs(x = NULL, y = NULL), opts, "Gene contributions to tissue discordance", subtitle)
}

cg_rank_row_axis <- function(rows, meta, opts) {
  # Put categorical keys in the y-axis layout so that they use the same
  # per-facet break positions as the genes, without moving the matrix ticks.
  size <- opts$base_size
  fields <- c("cell_type", "state")
  colors <- lapply(fields, function(key) {
    ids <- setdiff(as.character(rows[[key]]), c("", "all", "overall"))
    sc_colors(meta, key, ids, opts)[as.character(rows[[key]])]
  })
  headings <- c("Cell type", "Subtype", "Gene")
  gene_widths <- lapply(unique(rows$gene), function(gene) {
    grid::grobWidth(grid::textGrob(gene, gp = grid::gpar(fontsize = size)))
  })
  widest_gene <- max(do.call(grid::unit.c, gene_widths))
  ggplot2::ggproto(NULL, ggplot2::guide_axis(), build_labels = function(key, elements, params) {
    idx <- match(key$.label, as.character(rows$row))
    key$.label <- rows$gene[idx]
    gene_text <- ggplot2::GuideAxis$build_labels(key, elements, params)[[1L]]
    heading <- lapply(headings, grid::textGrob, y = grid::unit(-12, "pt"), hjust = 1, vjust = 1, rot = 45,
                      gp = grid::gpar(fontsize = size))
    # The diagonal headings can overlap in x without their text touching.
    # Reserve left space for the first heading, then pack the two swatches.
    type_x <- grid::grobWidth(heading[[1]]) / 2 + grid::unit(.55 * size, "pt")
    subtype_x <- type_x + grid::unit(1.65 * size, "pt")
    gene_start <- subtype_x + grid::unit(.75 * size, "pt")
    text_margin <- grid::unit(8, "pt")
    gene_width <- max(widest_gene + text_margin, grid::grobWidth(gene_text),
                      grid::grobWidth(heading[[3]]) + text_margin)
    axis <- gene_text
    axis$widths <- grid::unit.c(gene_start, gene_width)
    centers <- grid::unit.c(type_x, subtype_x, gene_start + (gene_width - text_margin) / 2)
    for (column in seq_along(fields)) {
      fills <- colors[[column]][idx]
      present <- !is.na(fills)
      if (any(present)) {
        marks <- grid::pointsGrob(x = rep(centers[column], sum(present)),
                                  y = grid::unit(key[[params$aes]][present], "npc"),
                                  pch = c(22, 21)[column], size = grid::unit(7, "pt"),
                                  gp = grid::gpar(col = "#46515A", fill = fills[present], lwd = .55))
        axis <- grid::addGrob(axis, marks)
      }
    }
    for (column in seq_along(headings)) {
      axis <- grid::addGrob(axis, grid::editGrob(heading[[column]], x = centers[column]))
    }
    list(axis)
  })
}

sc_plot_top_discordance_genes <- function(tables, meta, opts) {
  keys <- c("comparison", "gene", "cell_type", "state", "species_a", "species_b", "component")
  data <- sc_overall_data(tables, "responses", c(keys, "response_a", "response_b"))
  if (length(unique(data$component)) > 1L) data <- data[data$component == "mean", , drop = FALSE]
  data <- unique(data[stats::complete.cases(data[keys]) & is.finite(data$response_a) &
                      is.finite(data$response_b) & data$cell_type != "overall" & data$state != "overall", ])
  if (!nrow(data)) stop("No comparable within-subtype responses match the filters")
  if (!all(data$component %in% c("mean", "variability"))) stop("Choose mean or variability for the gene ranking")
  if (anyDuplicated(data[c("comparison", "cell_type", "state", "gene")])) {
    stop("Multiple response pairs have the same comparison, cell type, subtype and gene")
  }
  quantity <- if (data$component[1] == "mean") "mean expression" else "log standard deviation"
  title <- paste("Within-subtype", quantity, "responses")
  sign_key <- if (data$component[1] == "mean") "+ increase, − decrease" else "+ more variable, − less variable"
  data$difference <- data$response_a - data$response_b
  equal <- sort(setdiff(unique(data$comparison), data$comparison[data$difference != 0]))
  data <- data[data$difference != 0, , drop = FALSE]
  if (!nrow(data)) {
    p <- ggplot2::ggplot() +
      ggplot2::annotate("text", x = 0, y = 0, label = "Equal within-subtype responses in both species",
                        size = opts$base_size, size.unit = "pt") + cg_theme(opts) +
      ggplot2::theme(axis.title = ggplot2::element_blank(), axis.text = ggplot2::element_blank(),
                     axis.ticks = ggplot2::element_blank(), axis.line = ggplot2::element_blank(),
                     panel.grid = ggplot2::element_blank())
    return(sc_labels(p, opts, title, subtitle = paste(equal, collapse = ", ")))
  }
  data <- data[order(data$comparison, -abs(data$difference), data$gene, data$cell_type, data$state,
                     method = "radix"), , drop = FALSE]
  n <- if (is.null(opts$top_genes)) 20L else opts$top_genes
  data <- do.call(rbind, lapply(split(data, data$comparison), head, n = n))
  data$row <- as.character(seq_len(nrow(data)))
  cells <- rbind(
    transform(data, column = species_a, value = response_a),
    transform(data, column = species_b, value = response_b),
    transform(data, column = paste(species_a, species_b, sep = " − "), value = difference)
  )
  cells$row <- factor(cells$row, levels = rev(data$row))
  cells$column <- factor(cells$column, levels = unique(cells$column))
  cells$label <- ifelse(cells$value == 0, "0", sprintf("%+.3g", cells$value))
  limit <- max(abs(cells$value))
  p <- ggplot2::ggplot(cells, ggplot2::aes(column, row)) +
    ggplot2::geom_tile(ggplot2::aes(fill = value), alpha = .5, colour = "white", linewidth = .5) +
    ggplot2::geom_text(ggplot2::aes(label = label), size = opts$base_size, size.unit = "pt", colour = "black") +
    ggplot2::scale_fill_gradientn(colours = sc_diverging(opts), limits = c(-limit, limit), guide = "none") +
    ggplot2::scale_y_discrete(guide = cg_rank_row_axis(data, meta, opts), expand = ggplot2::expansion(add = 0)) +
    ggplot2::scale_x_discrete(expand = ggplot2::expansion(add = 0)) +
    ggplot2::labs(x = NULL, y = NULL) +
    cg_theme(opts) +
    ggplot2::theme(panel.grid.major = ggplot2::element_blank(),
                   axis.ticks = ggplot2::element_line(colour = "#333333", linewidth = .4),
                   axis.ticks.length = grid::unit(4, "pt"),
                   axis.text.x = ggplot2::element_text(angle = 45, hjust = 1, vjust = 1,
                                                      margin = ggplot2::margin(t = 8)),
                   axis.text.y = ggplot2::element_text(hjust = 1, margin = ggplot2::margin(r = 8)),
                   legend.key.height = grid::unit(1.15 * opts$base_size, "pt"),
                   legend.key.spacing.y = grid::unit(2, "pt"), legend.spacing.y = grid::unit(3, "pt"),
                   legend.margin = ggplot2::margin(2, 3, 2, 3),
                   plot.title.position = "plot")
  if (length(unique(data$comparison)) > 1L) {
    p <- p + ggplot2::facet_wrap(ggplot2::vars(comparison), ncol = 1, scales = "free")
  }
  p <- sc_add_hierarchy_keys(p, data, meta, opts, legend_only = TRUE)
  subtitle <- paste0("Disease − control (", sign_key, ")\nRanked by absolute species difference")
  if (length(equal)) subtitle <- paste0(subtitle, "\nEqual responses in ", paste(equal, collapse = ", "))
  sc_labels(p, opts, title, subtitle = subtitle)
}

cg_dependency_layout <- function(edges, attributions, opts) {
  edges <- edges[is.finite(edges$estimate) & is.finite(edges$magnitude) & edges$magnitude >= 0 &
                   !is.na(edges$gene) & !is.na(edges$gene_b) & edges$gene != edges$gene_b, , drop = FALSE]
  if (!nrow(edges)) return(NULL)
  order <- order(-edges$magnitude, edges$gene, edges$gene_b, method = "radix")
  edges <- edges[order, , drop = FALSE]
  max_genes <- if (is.null(opts$top_genes)) 18L else max(2L, opts$top_genes)
  genes <- head(unique(as.character(t(as.matrix(edges[, c("gene", "gene_b")])))), max_genes)
  edges <- edges[edges$gene %in% genes & edges$gene_b %in% genes, , drop = FALSE]
  if (!nrow(edges)) return(NULL)
  edges <- head(edges, max(length(genes) * 3L, 12L))
  genes <- sort(unique(c(as.character(edges$gene), as.character(edges$gene_b))))
  circle <- (seq_along(genes) - 1L) / length(genes) * 2 * pi + pi / 2
  nodes <- data.frame(
    context = edges$context[1], name = genes, module = as.character(edges$module[1]),
               x = cos(circle), y = sin(circle), attribution = NA_real_
  )
  if (!is.null(attributions) && nrow(attributions)) {
    for (i in seq_len(nrow(nodes))) {
      values <- attributions$estimate[attributions$gene == nodes$name[i] & is.finite(attributions$estimate)]
      if (length(values)) nodes$attribution[i] <- max(abs(values))
    }
  }
  left <- match(edges$gene, nodes$name)
  right <- match(edges$gene_b, nodes$name)
  edges$x <- nodes$x[left]
  edges$y <- nodes$y[left]
  edges$xend <- nodes$x[right]
  edges$yend <- nodes$y[right]
  list(edges = edges, nodes = nodes)
}

sc_plot_dependency_network <- function(tables, meta, opts) {
  data <- sc_overall_data(tables, "network", c("gene", "gene_b", "estimate", "magnitude", "module"),
                          list(source = NA_character_, cell_type = "", state = ""))
  overall <- data$source %in% "overall"
  groups <- cg_rows(data, c("comparison", "cell_type", "state", "module"))
  data <- data[overall | !groups %in% groups[overall], , drop = FALSE]
  data$cell_scope <- cg_cell_scope(data)
  data$source_display <- cg_source_label(data$source)
  context <- c("cell_scope", "module")
  if (length(unique(data$source)) > 1L) context <- c(context, "source_display")
  if (length(unique(data$comparison)) > 1L) context <- c(context, "comparison")
  data <- cg_context(data, context)
  attribution <- sc_subtype_table(tables$attribution)
  layouts <- lapply(split(data, data$context), function(edges) {
    related <- attribution
    if (!is.null(related) && nrow(related)) {
      comparison <- related[related$comparison == edges$comparison[1], , drop = FALSE]
      related <- comparison
      for (key in c("cell_type", "state")) {
        values <- related[[key]]
        label <- edges[[key]][1]
        if (!is.na(label) && nzchar(label)) related <- related[!is.na(values) & as.character(values) == label, , drop = FALSE]
      }
      if (!nrow(related)) {
        related <- comparison[comparison$cell_type %in% "overall" & comparison$state %in% "overall", , drop = FALSE]
      }
      if ("overall" %in% related$source) related <- related[related$source == "overall", , drop = FALSE]
    }
    cg_dependency_layout(edges, related, opts)
  })
  layouts <- Filter(Negate(is.null), layouts)
  if (!length(layouts)) stop("No evaluated gene-pair contributions match the filters")
  edges <- do.call(rbind, lapply(layouts, "[[", "edges"))
  signed <- !all(edges$source %in% "overall") || any(edges$estimate < 0)
  nodes <- do.call(rbind, lapply(layouts, "[[", "nodes"))
  measured <- nodes[is.finite(nodes$attribution), , drop = FALSE]
  missing <- nodes[!is.finite(nodes$attribution), , drop = FALSE]
  p <- ggplot2::ggplot() +
    ggplot2::geom_segment(data = edges, mapping = ggplot2::aes(x, y, xend = xend, yend = yend,
                                                               colour = estimate, linewidth = magnitude),
                           alpha = .65, lineend = "round") +
    ggplot2::geom_point(data = measured, mapping = ggplot2::aes(x, y, fill = module, size = attribution),
                        shape = 21, color = "#29343A", stroke = .55) +
    ggplot2::geom_point(data = missing, mapping = ggplot2::aes(x, y, fill = module),
                        shape = 21, color = "#29343A", size = 2.5, stroke = .55) +
    ggplot2::geom_text(data = nodes,
                       mapping = ggplot2::aes(1.15*x, 1.15*y, label = name,
                                              hjust = ifelse(x < -.25, 1, ifelse(x > .25, 0, .5)),
                                              vjust = ifelse(y > .25, 0, ifelse(y < -.25, 1, .5))),
                       size = sc_text_size(opts), color = "black") +
    ggplot2::scale_fill_manual(values = sc_colors(meta, "module", nodes$module, opts), name = "Module") +
    ggplot2::scale_size_continuous(range = c(2.3, 5.3), name = "|Attribution|", breaks = scales::breaks_pretty(n = 2)) +
    ggplot2::scale_linewidth_continuous(range = c(.25, 1.6), name = "Edge magnitude", breaks = scales::breaks_pretty(n = 2)) +
    cg_gradient(edges$estimate, "colour", if (signed) "Signed edge" else "Edge contribution",
                compact = TRUE, opts = opts, signed = signed) +
    ggplot2::guides(
      colour = ggplot2::guide_colourbar(position = "top", direction = "horizontal",
                                        title.position = "top", barwidth = grid::unit(34, "mm"),
                                        barheight = grid::unit(2.5, "mm"), order = 1),
      linewidth = ggplot2::guide_legend(position = "top", title.position = "top", nrow = 1, order = 2),
      size = ggplot2::guide_legend(title.position = "top", nrow = 1, order = 3)
    ) +
    ggplot2::coord_cartesian(xlim = c(-1.53, 1.53), ylim = c(-1.5, 1.5), clip = "off") +
    cg_theme(opts) +
    ggplot2::theme(axis.title = ggplot2::element_blank(), axis.text = ggplot2::element_blank(),
                   axis.ticks = ggplot2::element_blank(), panel.grid.major = ggplot2::element_blank(),
                   legend.position = "bottom", legend.box = "horizontal",
                   legend.key.width = grid::unit(0.95, "lines"))
  if (length(unique(nodes$module)) == 1L) p <- p + ggplot2::guides(fill = "none")
  if (length(layouts) > 1L) p <- p + ggplot2::facet_wrap(ggplot2::vars(context),
                                                     labeller = ggplot2::label_wrap_gen(24))
  p <- sc_add_hierarchy_keys(p, edges, meta, opts)
  sc_labels(p, opts, "Gene dependence discordance",
            subtitle = if (length(layouts) == 1L) unique(nodes$context))
}

sc_plot_correlation_response_heatmap <- function(tables, meta, opts) {
  data <- sc_subtype_table(tables$correlations)
  if (!nrow(data)) stop("No saved correlation responses match the filters")
  data$cell_scope <- cg_cell_scope(data)
  context <- c("cell_scope", "module")
  if (length(unique(data$comparison)) > 1L) context <- c(context, "comparison")
  data <- cg_context(data, context)
  a <- data.frame(gene = as.character(data$gene), order = data$order_a, stringsAsFactors = FALSE)
  b <- data.frame(gene = as.character(data$gene_b), order = data$order_b, stringsAsFactors = FALSE)
  ordering <- unique(rbind(a, b))
  gene_order <- unique(ordering$gene[order(ordering$order, ordering$gene)])
  as_character <- as.character(data$panel)
  difference <- as_character %in% "Difference"
  if (all(c("species_a", "species_b") %in% names(data))) {
    named <- difference & !is.na(data$species_a) & !is.na(data$species_b)
    as_character[named] <- paste(data$species_a[named], "\u2212", data$species_b[named])
  }
  panels <- unique(c(as_character[!difference], as_character[difference]))
  data$panel <- factor(as_character, levels = panels)
  data$gene <- factor(as.character(data$gene), levels = rev(gene_order))
  data$gene_b <- factor(as.character(data$gene_b), levels = gene_order)
  status <- tolower(as.character(data$status))
  unsupported <- is.na(data$estimate) | (!is.na(status) & grepl("unavailable|unsupported|missing", status))
  data$estimate[unsupported] <- NA_real_
  axes <- do.call(rbind, lapply(split(data, data$context), function(rows) {
    genes <- unique(c(as.character(rows$gene), as.character(rows$gene_b)))
    do.call(rbind, lapply(unique(rows$panel), function(panel) {
      data.frame(gene = factor(genes, levels = rev(gene_order)), gene_b = factor(genes, levels = gene_order),
                 context = rows$context[1], panel = panel)
    }))
  }))
  p <- ggplot2::ggplot(data, ggplot2::aes(x = gene_b, y = gene, fill = estimate)) +
    ggplot2::geom_blank(data = axes, mapping = ggplot2::aes(x = gene_b, y = gene), inherit.aes = FALSE) +
    ggplot2::geom_tile(colour = "white", linewidth = .27) +
    ggplot2::geom_point(data = data[unsupported, , drop = FALSE], colour = "#516067",
                        shape = 4, size = 1.5, stroke = .45) +
    cg_gradient(data$estimate, name = "Change in Pearson r", opts = opts) +
    cg_heatmap_y(data) +
    cg_theme(opts) +
    ggplot2::theme(panel.grid.major = ggplot2::element_blank(), axis.ticks = ggplot2::element_blank(),
                   axis.text.x = ggplot2::element_text(angle = 90, hjust = 1, vjust = 0.5))
  p <- if (length(unique(data$context)) == 1L) {
    p + ggplot2::facet_wrap(ggplot2::vars(panel), ncol = length(panels))
  } else {
    p + ggplot2::facet_wrap(ggplot2::vars(context, panel), ncol = length(panels), scales = "free",
                          labeller = ggplot2::label_wrap_gen(24))
  }
  p <- sc_add_hierarchy_keys(p, data, meta, opts)
  sc_labels(p + ggplot2::labs(x = NULL, y = NULL), opts,
            "Correlation responses",
            subtitle = if (length(unique(data$context)) == 1L) unique(data$context))
}
