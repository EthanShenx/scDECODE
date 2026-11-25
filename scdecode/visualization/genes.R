# Direct attribution and reporter-independent molecular displays.

CG_SOURCES <- c(composition = "Cell type", state = "Cell state", mean = "Mean expression",
                variability = "Variability", dependence = "Dependence", overall = "Overall")

cg_source_label <- function(values) {
  values <- as.character(values)
  label <- unname(CG_SOURCES[values])
  label[is.na(label)] <- values[is.na(label)]
  label
}

cg_gradient <- function(values, aesthetic = c("fill", "colour"), name, compact = FALSE) {
  aesthetic <- match.arg(aesthetic)
  colors <- sc_diverging()
  values <- values[is.finite(values)]
  limit <- if (length(values)) max(abs(values)) else 0
  breaks <- if (limit == 0) 0 else if (compact) c(-limit, 0, limit) else ggplot2::waiver()
  limit <- if (limit == 0) 1 else limit
  scale <- if (aesthetic == "fill") ggplot2::scale_fill_gradient2 else ggplot2::scale_colour_gradient2
  labels <- if (compact) {
    function(x) vapply(x, function(value) format(signif(value, 2), trim = TRUE), character(1))
  } else {
    scales::label_number()
  }
  scale(low = colors[1], mid = colors[ceiling(length(colors) / 2)], high = tail(colors, 1), midpoint = 0,
        limits = c(-limit, limit), breaks = breaks, na.value = SC_NEUTRAL, name = name,
        labels = labels)
}

cg_selected <- function(values) {
  tolower(as.character(values)) %in% c("true", "1", "yes", "selected", "in panel")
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
  data <- cg_context(tables$attribution)
  data <- data[data$source != "overall", , drop = FALSE]
  if (!nrow(data)) stop("No saved source-specific gene attributions match the filters")
  data <- cg_genes(data, opts)
  ordered <- levels(data$gene)
  data$source <- cg_source_label(data$source)
  data$coordinate <- "Gene attribution"
  data$selected <- cg_selected(data$panel) & is.finite(data$estimate)
  keys <- c("context", "coordinate", "gene", "source", "estimate", "selected")
  data <- data[, keys]
  occupancy <- tables$gene_free
  if (!is.null(occupancy) && nrow(occupancy)) {
    occupancy <- cg_context(occupancy)
    occupancy <- occupancy[occupancy$context %in% data$context & occupancy$source != "overall", , drop = FALSE]
    if (nrow(occupancy)) {
      occupancy$gene <- "Occupancy"
      occupancy$source <- cg_source_label(occupancy$source)
      occupancy$coordinate <- "Gene-free"
      occupancy$selected <- FALSE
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
    ggplot2::geom_point(data = data[data$selected, , drop = FALSE], color = "#1A292F",
                        size = 1.6, shape = 21, stroke = .32, fill = "white") +
    cg_gradient(data$estimate, name = "Signed contribution") +
    cg_theme(opts) +
    ggplot2::theme(panel.grid.major = ggplot2::element_blank(), axis.ticks = ggplot2::element_blank(),
                   axis.text.x = ggplot2::element_text(angle = 25, hjust = 1),
                   strip.text.y = ggplot2::element_text(angle = 0, face = "bold"))
  high_card <- length(unique(data$context)) > 1L
  if (high_card || length(unique(as.character(data$coordinate))) > 1L) {
    p <- if (high_card) {
      p + ggplot2::facet_grid(ggplot2::vars(context, coordinate), scales = "free_y", space = "free_y")
    } else {
      p + ggplot2::facet_grid(ggplot2::vars(coordinate), scales = "free_y", space = "free_y")
    }
  }
  sc_labels(p + ggplot2::labs(x = NULL, y = NULL), opts,
            "Gene attribution by source",
            caption = cg_caption(
              if (any(!is.finite(data$estimate))) "Gray marks unavailable estimates.",
              if (any(data$selected)) "Dots mark panel genes."
            ))
}

sc_plot_top_discordance_genes <- function(tables, meta, opts) {
  data <- cg_context(tables$attribution)
  if (!nrow(data)) stop("No saved gene attributions match the filters")
  by_source <- data[data$source != "overall" & is.finite(data$estimate), , drop = FALSE]
  if ("overall" %in% data$source) data <- data[data$source == "overall", , drop = FALSE]
  data <- cg_genes(data, opts)
  data <- data[is.finite(data$estimate), , drop = FALSE]
  if (!nrow(data)) stop("None of the selected genes has an available contribution")
  by_source <- by_source[by_source$context %in% data$context, , drop = FALSE]
  label_sources <- length(unique(data$context)) == 1L && all(data$source == "overall") && nrow(by_source) > 0L
  if (label_sources) {
    by_source <- by_source[order(-abs(by_source$estimate)), , drop = FALSE]
    dominant <- cg_source_label(by_source$source[match(levels(data$gene), by_source$gene)])
    gene_labels <- setNames(
      ifelse(is.na(dominant), levels(data$gene), paste0(levels(data$gene), " (", dominant, ")")),
      levels(data$gene)
    )
  }
  data$source_display <- cg_source_label(data$source)
  data$context <- cg_rows(data, c("context", "source_display"))
  data$selected <- ifelse(cg_selected(data$panel), "Selected panel", "Other")
  intervals <- data[is.finite(data$lower) & is.finite(data$upper), , drop = FALSE]
  p <- ggplot2::ggplot(data, ggplot2::aes(y = gene)) +
    ggplot2::geom_vline(xintercept = 0, color = "#819199", linewidth = .40, linetype = 2) +
    ggplot2::geom_segment(ggplot2::aes(x = 0, xend = estimate, yend = gene, colour = estimate), linewidth = .58) +
    ggplot2::geom_errorbar(data = intervals, mapping = ggplot2::aes(xmin = lower, xmax = upper),
                          orientation = "y", width = .15, linewidth = .45, color = "#59666C") +
    ggplot2::geom_point(ggplot2::aes(x = estimate, colour = estimate, shape = selected), size = 2.6, stroke = .8) +
    ggplot2::geom_point(data = data[data$estimate == 0, , drop = FALSE],
                        mapping = ggplot2::aes(x = estimate, shape = selected),
                        color = "#46535A", size = 2.6, stroke = .8) +
    cg_gradient(data$estimate, "colour", "Signed contribution") +
    ggplot2::scale_shape_manual(values = c("Selected panel" = 18, "Other" = 16), name = "Membership") +
    cg_theme(opts)
  if (label_sources) p <- p + ggplot2::scale_y_discrete(labels = gene_labels)
  if (length(unique(data$context)) > 1L) {
    p <- p + ggplot2::facet_wrap(ggplot2::vars(context), scales = "free_y")
  }
  sc_labels(p + ggplot2::labs(x = "Contribution to squared discordance", y = NULL), opts,
            "Top discordance genes",
            caption = cg_caption(
              if (label_sources) "Parentheses show the largest absolute source contribution."
            ))
}

sc_plot_gene_response_profile <- function(tables, meta, opts) {
  data <- tables$profiles
  desired <- opts$view
  if (!is.null(desired) && desired %in% c("original", "transported")) {
    data <- data[data$profile == desired, , drop = FALSE]
  }
  if (!nrow(data)) stop("No saved gene response profiles match the filters")
  data$donor <- as.character(data$donor)
  data$gene_b <- as.character(data$gene_b)
  data$display_gene <- as.character(data$gene)
  has_pairs <- !is.na(data$gene_b) & nzchar(data$gene_b)
  data$display_gene[has_pairs] <- paste(data$gene[has_pairs], data$gene_b[has_pairs], sep = " × ")
  if (is.null(opts$top_genes)) {
    display_n <- 8L
  } else {
    display_n <- opts$top_genes
  }
  keep <- head(unique(data$display_gene), display_n)
  data <- data[data$display_gene %in% keep, , drop = FALSE]
  data$display_component <- cg_source_label(data$component)
  data$state_display <- cg_display_label(data$state)
  data$type_display <- cg_display_label(data$cell_type)
  context <- "display_gene"
  if (length(unique(data$cell_type)) > 1L) context <- c(context, "type_display")
  context <- c(context, "state_display")
  if (length(unique(data$component)) > 1L) context <- c(context, "display_component")
  if (length(unique(data$comparison)) > 1L) context <- c(context, "comparison")
  data$context <- cg_rows(data, context, sep = "\n")
  data$condition <- factor(data$condition, levels = c("Control", "Disease"))
  data$context <- factor(data$context, levels = unique(data$context))
  data$profile <- factor(data$profile, levels = c("original", "transported"),
                         labels = c("Original", "Shared reference"))
  predictions <- data[is.finite(data$estimate), , drop = FALSE]
  intervals <- predictions[is.finite(predictions$lower) & is.finite(predictions$upper), , drop = FALSE]
  donors <- data[is.finite(data$value) & !is.na(data$donor) & nzchar(data$donor), , drop = FALSE]
  if (!nrow(predictions) && !nrow(donors)) stop("The saved profiles contain no estimates or donor observations")
  p <- ggplot2::ggplot(data, ggplot2::aes(x = condition, group = species,
                                         color = species, shape = species, linetype = species)) +
    ggplot2::geom_point(data = donors, mapping = ggplot2::aes(y = value), size = 1.55, alpha = .48,
                        position = ggplot2::position_jitter(width = .10, height = 0, seed = 306L)) +
    ggplot2::geom_line(data = predictions, mapping = ggplot2::aes(y = estimate),
                       linewidth = .61, na.rm = TRUE) +
    ggplot2::geom_errorbar(data = intervals, mapping = ggplot2::aes(ymin = lower, ymax = upper),
                          width = .12, linewidth = .53) +
    ggplot2::geom_point(data = predictions, mapping = ggplot2::aes(y = estimate), size = 2.65, stroke = .75) +
    ggplot2::scale_color_manual(values = cg_sc_colors(meta, "species", data$species), name = "Species") +
    ggplot2::scale_shape_manual(values = setNames(rep_len(c(16, 17, 15, 18), length(unique(data$species))),
                                                         unique(data$species)), name = "Species") +
    ggplot2::scale_linetype_manual(values = setNames(rep_len(c("solid", "dashed", "dotdash"), length(unique(data$species))),
                                                            unique(data$species)), name = "Species") +
    ggplot2::scale_x_discrete(drop = FALSE) + cg_theme(opts) +
    ggplot2::facet_grid(ggplot2::vars(context), ggplot2::vars(profile), scales = "free_y") +
    ggplot2::theme(strip.text.y = ggplot2::element_text(angle = 0, face = "bold"))
  units <- unique(as.character(data$scale))
  units <- units[!is.na(units) & nzchar(units)]
  sc_labels(p + ggplot2::labs(x = NULL, y = if (length(units) == 1L) units else "Response coordinate"), opts,
            "Gene response profiles",
            subtitle = cg_caption(
              if (length(unique(data$cell_type)) == 1L) unique(data$type_display),
              if (length(units) > 1L) paste(units, collapse = " / ")
            ),
            caption = if (nrow(donors)) "Faint points show biological replicates.")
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
               x = cos(circle), y = sin(circle), selected = "Other", attribution = NA_real_
  )
  chosen <- c(edges$gene[cg_selected(edges$panel)], edges$gene_b[cg_selected(edges$panel_b)])
  nodes$selected[nodes$name %in% chosen] <- "Selected panel"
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
  data <- tables$network
  if ("overall" %in% data$source) data <- data[data$source == "overall", , drop = FALSE]
  data$state_display <- cg_display_label(data$state)
  data$type_display <- cg_display_label(data$cell_type)
  data$source_display <- cg_source_label(data$source)
  context <- c("type_display", "state_display", "module")
  if (all(data$type_display == data$state_display)) context <- setdiff(context, "state_display")
  if (length(unique(data$source)) > 1L) context <- c(context, "source_display")
  if (length(unique(data$comparison)) > 1L) context <- c(context, "comparison")
  data <- cg_context(data, context)
  attribution <- tables$attribution
  layouts <- lapply(split(data, data$context), function(edges) {
    related <- attribution
    scope <- "state"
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
        scope <- "whole comparison"
      }
      if ("overall" %in% related$source) related <- related[related$source == "overall", , drop = FALSE]
    }
    layout <- cg_dependency_layout(edges, related, opts)
    if (!is.null(layout)) layout$nodes$attribution_scope <- scope
    layout
  })
  layouts <- Filter(Negate(is.null), layouts)
  if (!length(layouts)) stop("No evaluated gene-pair contributions match the filters")
  edges <- do.call(rbind, lapply(layouts, "[[", "edges"))
  nodes <- do.call(rbind, lapply(layouts, "[[", "nodes"))
  measured <- nodes[is.finite(nodes$attribution), , drop = FALSE]
  missing <- nodes[!is.finite(nodes$attribution), , drop = FALSE]
  p <- ggplot2::ggplot() +
    ggplot2::geom_segment(data = edges, mapping = ggplot2::aes(x, y, xend = xend, yend = yend,
                                                               colour = estimate, linewidth = magnitude),
                           alpha = .65, lineend = "round") +
    ggplot2::geom_point(data = measured, mapping = ggplot2::aes(x, y, fill = module, shape = selected, size = attribution),
                        color = "#29343A", stroke = .55) +
    ggplot2::geom_point(data = missing, mapping = ggplot2::aes(x, y, fill = module, shape = selected),
                        color = "#29343A", size = 2.5, stroke = .55) +
    ggplot2::geom_text(data = nodes,
                       mapping = ggplot2::aes(1.15*x, 1.15*y, label = name,
                                              hjust = ifelse(x < -.25, 1, ifelse(x > .25, 0, .5))),
                       size = sc_text_size(opts), color = "#243339", check_overlap = TRUE) +
    ggplot2::scale_fill_manual(values = cg_sc_colors(meta, "module", nodes$module), name = "Module") +
    ggplot2::scale_shape_manual(values = c("Other" = 21, "Selected panel" = 23), name = "Membership") +
    ggplot2::scale_size_continuous(range = c(2.3, 5.3), name = "|Attribution|", breaks = scales::breaks_pretty(n = 2)) +
    ggplot2::scale_linewidth_continuous(range = c(.25, 1.6), name = "Edge magnitude", breaks = scales::breaks_pretty(n = 2)) +
    cg_gradient(edges$estimate, "colour", "Signed edge", compact = TRUE) +
    ggplot2::guides(
      colour = ggplot2::guide_colourbar(title.position = "top", barwidth = grid::unit(34, "mm"),
                                        barheight = grid::unit(2.5, "mm"), order = 1),
      linewidth = ggplot2::guide_legend(title.position = "top", nrow = 1, order = 2),
      size = ggplot2::guide_legend(title.position = "top", nrow = 1, order = 3),
      shape = ggplot2::guide_legend(title.position = "top", nrow = 1, order = 4)
    ) +
    ggplot2::coord_cartesian(xlim = c(-1.53, 1.53), ylim = c(-1.24, 1.24), clip = "off") +
    cg_theme(opts) +
    ggplot2::theme(axis.title = ggplot2::element_blank(), axis.text = ggplot2::element_blank(),
                   axis.ticks = ggplot2::element_blank(), panel.grid.major = ggplot2::element_blank(),
                   legend.position = "bottom", legend.box = "horizontal",
                   legend.key.width = grid::unit(0.95, "lines"))
  if (length(unique(nodes$module)) == 1L) p <- p + ggplot2::guides(fill = "none")
  if (length(layouts) > 1L) p <- p + ggplot2::facet_wrap(ggplot2::vars(context),
                                                     labeller = ggplot2::label_wrap_gen(24))
  sc_labels(p, opts, "Gene dependence discordance",
            subtitle = if (length(layouts) == 1L) unique(nodes$context),
            caption = cg_caption(
              if (any(measured$attribution_scope == "whole comparison")) "Node size can reflect whole-comparison attribution.",
              if (nrow(missing)) "Fixed-size nodes lack a direct estimate."
            ))
}

sc_plot_correlation_response_heatmap <- function(tables, meta, opts) {
  data <- tables$correlations
  if (!nrow(data)) stop("No saved correlation responses match the filters")
  data$state_display <- cg_display_label(data$state)
  data$type_display <- cg_display_label(data$cell_type)
  context <- c("type_display", "state_display", "module")
  if (all(data$type_display == data$state_display)) context <- setdiff(context, "state_display")
  if (length(unique(data$comparison)) > 1L) context <- c(context, "comparison")
  data <- cg_context(data, context)
  a <- data.frame(gene = as.character(data$gene), order = data$order_a, stringsAsFactors = FALSE)
  b <- data.frame(gene = as.character(data$gene_b), order = data$order_b, stringsAsFactors = FALSE)
  ordering <- unique(rbind(a, b))
  gene_order <- unique(ordering$gene[order(ordering$order, ordering$gene)])
  as_character <- as.character(data$panel)
  panels <- c(setdiff(unique(as_character), "Difference"), intersect("Difference", as_character))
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
    cg_gradient(data$estimate, name = "Correlation response") +
    cg_theme(opts) +
    ggplot2::theme(panel.grid.major = ggplot2::element_blank(), axis.ticks = ggplot2::element_blank(),
                   axis.text.x = ggplot2::element_text(angle = 90, hjust = 1, vjust = 0.5))
  p <- if (length(unique(data$context)) == 1L) {
    p + ggplot2::facet_wrap(ggplot2::vars(panel), ncol = length(panels))
  } else {
    p + ggplot2::facet_wrap(ggplot2::vars(context, panel), ncol = length(panels), scales = "free",
                          labeller = ggplot2::label_wrap_gen(24))
  }
  sc_labels(p + ggplot2::labs(x = NULL, y = NULL), opts,
            "Correlation responses",
            subtitle = if (length(unique(data$context)) == 1L) unique(data$context),
            caption = cg_caption(
              if (any(unsupported)) "Crosses mark unavailable estimates."
            ))
}
