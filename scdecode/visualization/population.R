# Population contributions use squared Hellinger units on the fitted count support.
sc_pop_labels <- c(
  total = "Total discrepancy", occupancy = "Cell occupancy", type = "Cell-type abundance",
  within_type = "Subtype abundance within type", molecular = "Within-state expression",
  molecular_location = "Mean expression", molecular_variability = "Within-gene variability and shape",
  molecular_dependence = "Gene–gene dependence", molecular_mean = "One transcript",
  molecular_second_order = "Added by a second transcript",
  molecular_higher_order = "Added beyond two transcripts"
)

sc_pop_range <- function(lo, hi) {
  vapply(seq_along(lo), function(i) {
    if (!is.finite(lo[i]) || !is.finite(hi[i])) return("—")
    if (lo[i] == hi[i]) return(sprintf("%.3g", lo[i]))
    for (digits in c(3, 4, 6, 12, 17)) {
      formatted <- sprintf(paste0("%.", digits, "g"), c(lo[i], hi[i]))
      if (formatted[1] != formatted[2]) break
    }
    paste(formatted, collapse = "–")
  }, character(1))
}

sc_pop_share <- function(opts) {
  any(tolower(c(opts$view, opts$statistic)) %in% c("share", "shares", "percentage share"))
}

sc_pop_components <- function(tables, opts) {
  d <- tables$population_components
  if (is.null(d) || !nrow(d)) stop("No population components in this selection.", call. = FALSE)
  if (anyDuplicated(d[c("comparison", "key")])) {
    stop("Duplicate components for one population comparison.", call. = FALSE)
  }
  # Read earlier plotting tables as well as rows emitted by the current adapter.
  if (is.null(d$is_leaf)) {
    d$is_leaf <- ave(seq_len(nrow(d)), d$comparison, FUN = function(i) {
      !d$key[i] %in% c("total", na.omit(d$parent[i]))
    }) == 1
  }
  if (is.null(d$leaf_count)) d$leaf_count <- ave(as.integer(d$is_leaf), d$comparison, FUN = sum)
  if (is.null(d$interval_method)) d$interval_method <- NA_character_
  if (is.null(d$confidence)) d$confidence <- NA_real_
  share <- sc_pop_share(opts)
  num <- function(key) {
    if (is.null(d[[key]])) rep(NA_real_, nrow(d)) else as.numeric(d[[key]])
  }
  d$value <- num(if (share) "share" else "estimate")
  d$low <- num(if (share) "share_low" else "fitted_low")
  d$high <- num(if (share) "share_high" else "fitted_high")
  d$donor_low <- num("interval_low")
  d$donor_high <- num("interval_high")
  request <- opts$statistic
  if (length(request) && request %in% c("direct", "finite-sample", "finite_sample")) {
    prefix <- if (request == "direct") "direct" else "finite_sample"
    d$interval_method <- if (prefix == "direct") "Direct" else "Finite-sample"
    d$donor_low <- num(paste0(prefix, "_low"))
    d$donor_high <- num(paste0(prefix, "_high"))
  }
  d$has_donor_fit <- is.finite(d$donor_low) & is.finite(d$donor_high)
  if (share) {
    finite <- d$interval_method %in% "Finite-sample"
    d$donor_low <- ifelse(finite, num("finite_sample_share_low"), num("direct_share_low"))
    d$donor_high <- ifelse(finite, num("finite_sample_share_high"), num("direct_share_high"))
  }
  d$display <- sc_pop_labels[d$key]
  d$display[is.na(d$display)] <- d$label[is.na(d$display)]
  d$family <- ifelse(d$key == "total", "total",
                     ifelse(d$key %in% c("type", "within_type", "occupancy"), "occupancy", "molecular"))
  d[order(d$comparison, match(d$key, names(sc_pop_labels))), , drop = FALSE]
}

sc_pop_colors <- function(meta, opts) {
  c(total = SC_INK, sc_colors(meta, "population_family", c("occupancy", "molecular"), opts))
}

sc_pop_intervals <- function(d, meta, opts, title, show_donors, subtitle = NULL) {
  if (!nrow(d)) stop("No source components remain in the selection.", call. = FALSE)
  d$component <- factor(d$display, levels = rev(unique(d$display)))
  d$panel <- "Fitted contribution"
  if (show_donors && any(d$has_donor_fit)) {
    donor <- d
    # Keep the donor panel when some individual rows have no donor interval.
    donor$low <- donor$donor_low
    donor$high <- donor$donor_high
    donor$value <- ifelse(donor$low == donor$high, donor$low, NA_real_)
    donor$panel <- "Donor interval"
    for (group in unique(donor$comparison)) {
      sel <- donor$comparison == group
      obs <- sel & donor$has_donor_fit
      conf <- unique(stats::na.omit(donor$confidence[obs]))
      method <- unique(stats::na.omit(donor$interval_method[obs]))
      if (length(method) == 1L && length(conf) == 1L) {
        donor$panel[sel] <- sprintf("%g%% %s donor interval", 100 * conf, tolower(method))
      }
    }
    d <- rbind(d, donor)
  }
  d$panel <- factor(d$panel, levels = unique(d$panel))
  d$text <- sc_pop_range(d$low, d$high)
  # Centre only the endpoint annotation, leaving the estimate missing for a range.
  d$text_x <- ifelse(is.finite(d$high), (d$low + d$high) / 2, 0)
  empty_panel <- !ave(is.finite(d$low) & is.finite(d$high), d$panel, d$comparison, FUN = any)
  domain <- if (sc_pop_share(opts)) 100 else 1
  d$text_x[empty_panel] <- domain / 2
  d$axis_end <- ifelse(empty_panel, domain, 0)
  p <- ggplot(d, aes(y = component)) +
    geom_blank(aes(x = 0)) + geom_blank(aes(x = axis_end)) +
    geom_segment(aes(x = low, xend = high, yend = component, colour = family),
                 linewidth = 1.6, na.rm = TRUE) +
    geom_point(aes(x = value, colour = family), size = 2.3, na.rm = TRUE) +
    geom_text(aes(x = text_x, label = text), vjust = -1.0, size = sc_text_size(opts) * .78) +
    scale_colour_manual(values = sc_pop_colors(meta, opts), guide = "none") +
    scale_x_continuous(expand = expansion(mult = c(.18, .20))) +
    scale_y_discrete(expand = expansion(add = c(.65, .95))) +
    labs(x = if (sc_pop_share(opts)) "Share of total discrepancy (%)" else "Squared Hellinger distance (H²)", y = NULL) +
    sc_overall_theme(opts)
  if (length(unique(d$comparison)) > 1L) {
    p <- p + facet_grid(rows = vars(comparison), cols = vars(panel), scales = "free_x")
  } else {
    p <- p + facet_grid(cols = vars(panel), scales = "free_x")
    if (is.null(subtitle)) subtitle <- d$comparison[1]
  }
  sc_labels(p, opts, title, subtitle)
}

sc_plot_population_decomposition <- function(tables, meta, opts) {
  sc_pop_intervals(sc_pop_components(tables, opts), meta, opts, "Population response decomposition", TRUE)
}

sc_plot_population_source_forest <- function(tables, meta, opts) {
  d <- sc_pop_components(tables, opts)
  sc_pop_intervals(d[d$is_leaf, , drop = FALSE], meta, opts,
                   "Population source contributions", TRUE)
}

sc_plot_population_source_waterfall <- function(tables, meta, opts) {
  d <- sc_pop_components(tables, opts)
  d <- d[d$is_leaf | d$key == "total", , drop = FALSE]
  groups <- split(d, d$comparison)
  identified <- vapply(groups, function(g) {
    leaves <- g[g$is_leaf, , drop = FALSE]
    total <- g$value[g$key == "total"]
    nrow(leaves) > 0 && nrow(leaves) == g$leaf_count[1] && all(is.finite(leaves$value)) &&
      length(total) == 1L && isTRUE(all.equal(sum(leaves$value), total, tolerance = 1e-11))
  }, logical(1))
  if (!length(groups) || !all(identified)) {
    note <- "Each component shows its fitted point or bounds. A cumulative waterfall requires all contributions to be identified."
    if (length(groups) == 1L) note <- paste(names(groups), note, sep = "\n")
    return(sc_pop_intervals(d, meta, opts, "Population source contributions", FALSE,
                            note))
  }
  d <- do.call(rbind, lapply(groups, function(g) {
    steps <- g[g$is_leaf, , drop = FALSE]
    total <- g[g$key == "total", , drop = FALSE]
    edges <- c(0, cumsum(steps$value))
    g <- rbind(steps, total)
    g$start <- c(head(edges, -1), 0)
    g$end <- c(tail(edges, -1), total$value)
    g
  }))
  d$component <- factor(d$display, levels = rev(unique(d$display)))
  p <- ggplot(d) +
    geom_segment(aes(x = start, xend = end, y = component, yend = component, colour = family),
                 linewidth = 6, lineend = "butt") +
    geom_text(aes(x = end, y = component, label = sprintf("%.3g", value)), hjust = -.12, size = sc_text_size(opts) * .85) +
    scale_colour_manual(values = sc_pop_colors(meta, opts), guide = "none") +
    scale_x_continuous(expand = expansion(mult = c(.02, .18))) +
    labs(x = if (sc_pop_share(opts)) "Cumulative share of total discrepancy (%)" else "Cumulative squared Hellinger distance (H²)",
         y = NULL) + sc_overall_theme(opts)
  if (length(groups) > 1L) p <- p + facet_wrap(vars(comparison), ncol = 1L, scales = "free_y")
  sc_labels(p, opts, "Population source waterfall", if (length(groups) == 1L) d$comparison[1])
}

sc_plot_population_source_heatmap <- function(tables, meta, opts) {
  d <- tables$population_locations
  state_view <- any(opts$view %in% c("subtype", "state")) || (is.null(opts$view) && all(d$level == "state"))
  level <- if (state_view) "state" else "type"
  d <- d[d$level == level, , drop = FALSE]
  if (!nrow(d)) stop("No population location rows for the selected resolution.", call. = FALSE)
  d$location <- if (level == "type") d$cell_type else d$state_label
  if (anyDuplicated(d[c("comparison", "mapping", "location", "key")])) {
    stop("Duplicate source rows for an aligned population location.", call. = FALSE)
  }
  src <- names(sc_pop_labels)[names(sc_pop_labels) %in% d$key]
  columns <- vapply(sc_pop_labels[src], function(x) paste(strwrap(x, 16), collapse = "\n"), character(1))
  d$component <- factor(d$key, levels = src, labels = columns)
  d$location <- factor(d$location, levels = rev(unique(d$location)))
  split_bounds <- any(d$fitted_high > d$fitted_low, na.rm = TRUE)
  d$value <- d$fitted_low
  d$bound <- if (split_bounds) "Fitted lower bound" else "Fitted contribution"
  if (split_bounds) {
    upper <- d
    upper$bound <- "Fitted upper bound"
    upper$value <- upper$fitted_high
    d <- rbind(d, upper)
  }
  d$bound <- factor(d$bound, levels = unique(d$bound))
  d$context <- paste(d$comparison, d$mapping, sep = " / ")
  colors <- sc_brewer_colors(sc_palette_names(opts)$sequential_palette)
  maximum <- max(c(0, d$value), na.rm = TRUE)
  if (maximum <= 0) maximum <- 1
  d$text <- ifelse(is.finite(d$value), sprintf("%.2g", d$value), "—")
  # Set the annotation contrast from the same interpolated palette as the tiles.
  rgb <- grDevices::colorRamp(colors, space = "Lab")(ifelse(is.finite(d$value), d$value / maximum, 0))
  d$ink <- ifelse(is.finite(d$value) & drop(rgb %*% c(.2126, .7152, .0722)) < 138, "white", SC_INK)
  p <- ggplot(d, aes(component, location)) +
    geom_tile(aes(fill = value), colour = "white", linewidth = .45) +
    geom_text(aes(label = text, colour = ink), size = sc_text_size(opts) * .78) +
    scale_colour_identity() +
    scale_y_discrete(labels = function(value) gsub("∅", "unmatched", gsub(" ↔ ", " vs ", value, fixed = TRUE), fixed = TRUE)) +
    scale_fill_gradientn(colours = colors, limits = c(0, maximum), na.value = "#E6E8E9", name = "Fitted H²",
      breaks = scales::breaks_extended(n = 4), guide = guide_colourbar(
        theme = theme(legend.key.width = grid::unit(4.3, "cm"), legend.key.height = grid::unit(.38, "cm")))) +
    facet_grid(rows = vars(context), cols = vars(bound), scales = "free_y", space = "free_y") +
    labs(x = NULL, y = NULL) + sc_overall_theme(opts) +
    theme(legend.position = "bottom", strip.text.y = element_text(angle = 0),
          axis.text.x = element_text(size = opts$base_size * .82))
  if (length(unique(d$context)) == 1L) p <- p + theme(strip.text.y = element_blank())
  sc_labels(p, opts, if (level == "type") "Source contributions by cell type" else "Source contributions by aligned state",
            if (length(unique(d$context)) == 1L) d$context[1])
}
