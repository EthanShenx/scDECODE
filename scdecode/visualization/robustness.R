# Saved contrast diagnostics. No estimator or bootstrap is run here.

sc_plot_reference_sensitivity <- function(tables, meta, opts) {
  data <- sc_panel_table(tables, "references", c("weight", "reference", "source", "value"))
  data <- data[is.finite(data$weight) & is.finite(data$value), , drop = FALSE]
  if (!nrow(data)) stop("No saved reference estimates are available.", call. = FALSE)
  data$lower <- sc_panel_optional(data, "lower", NA_real_)
  data$upper <- sc_panel_optional(data, "upper", NA_real_)
  data$source <- ifelse(tolower(data$source) == "total", "overall", as.character(data$source))
  data$comparison <- factor(data$comparison)
  data$metric <- factor(ifelse(tolower(data$source) == "overall", "Total discordance", "Signed source contributions"),
                        levels = c("Total discordance", "Signed source contributions"))
  data$balanced <- abs(data$weight - .5) < 1e-9
  groups <- interaction(data$comparison, data$source, drop = TRUE)
  data$change <- FALSE
  for (indices in split(seq_len(nrow(data)), groups)) {
    ordered <- indices[order(data$weight[indices])]
    ordered <- ordered[data$value[ordered] != 0]
    if (length(ordered) < 2L) next
    signs <- sign(data$value[ordered])
    changes <- c(FALSE, signs[-1L] * signs[-length(signs)] < 0)
    data$change[ordered[changes]] <- TRUE
  }
  data$leader_change <- FALSE
  for (indices in split(seq_len(nrow(data)), data$comparison)) {
    sources <- indices[data$metric[indices] == "Signed source contributions"]
    leaders <- vapply(sort(unique(data$weight[sources])), function(weight) {
      current <- sources[data$weight[sources] == weight]
      best <- current[data$value[current] == max(data$value[current])]
      if (length(best) == 1L) best else NA_integer_
    }, integer(1L))
    if (length(leaders) > 1L) {
      previous <- head(leaders, -1L)
      following <- tail(leaders, -1L)
      changed <- !is.na(previous) & !is.na(following) &
        data$source[previous] != data$source[following]
      data$leader_change[following[changed]] <- TRUE
    }
  }
  supported <- data[is.finite(data$lower) & is.finite(data$upper), , drop = FALSE]
  zero <- unique(data[data$metric == "Signed source contributions", c("comparison", "metric"), drop = FALSE])
  balanced <- unique(data[data$balanced, c("comparison", "metric"), drop = FALSE])
  zero$guide <- rep(0, nrow(zero))
  balanced$guide <- rep(.5, nrow(balanced))
  colors <- c(sc_colors(meta, "source", setdiff(data$source, "overall")),
              if ("overall" %in% data$source) sc_colors(meta, "total", "overall"))
  weights <- sort(unique(data$weight))
  labels <- scales::label_percent(accuracy = 1)(weights)
  # Use stored reference names where uniquely defined across comparisons.
  for (i in seq_along(weights)) {
    known <- unique(data$reference[data$weight == weights[i] & !is.na(data$reference)])
    if (length(known) == 1L) {
      labels[i] <- if (abs(weights[i] - .5) < 1e-9) "Balanced" else {
        if (weights[i] %in% c(0, 1) && nzchar(known[1])) known[1] else labels[i]
      }
    }
  }
  p <- ggplot(data, aes(weight, value, color = source, group = source)) +
    geom_vline(data = balanced, aes(xintercept = guide),
               color = SC_NEUTRAL, linewidth = .42, linetype = "dotted") +
    geom_hline(data = zero, aes(yintercept = guide),
               color = SC_NEUTRAL, linewidth = .4) +
    geom_line(linewidth = .68, na.rm = TRUE) +
    geom_errorbar(data = supported, aes(ymin = lower, ymax = upper), width = .025,
                  linewidth = .45, alpha = .85, show.legend = FALSE) +
    geom_point(aes(shape = source), size = 2.35) +
    geom_point(data = data[data$change, , drop = FALSE], shape = 21, size = 4,
               color = "black", fill = NA, stroke = .7, show.legend = FALSE) +
    geom_point(data = data[data$leader_change, , drop = FALSE], shape = 22, size = 4.7,
               color = "black", fill = NA, stroke = .7, show.legend = FALSE) +
    scale_color_manual(values = colors, labels = sc_panel_source, name = NULL) +
    scale_shape_manual(values = sc_panel_shapes(data$source), labels = sc_panel_source, name = NULL) +
    scale_x_continuous(breaks = weights, labels = labels) +
    theme_scdecode(opts$base_size) +
    theme(strip.placement = "outside") +
    labs(x = "First-species reference weight", y = "Squared discordance")
  if (nlevels(data$comparison) == 1L) {
    p <- p + facet_grid(rows = vars(metric), scales = "free_y", switch = "y")
  } else {
    p <- p + facet_grid(metric ~ comparison, scales = "free_y", switch = "y")
  }
  markers <- c(if (any(data$change)) "Rings mark sign changes.",
              if (any(data$leader_change)) "Squares mark a new leading source.")
  note <- if (!nrow(supported)) "No intervals available." else NULL
  sc_labels(p, opts, "Sensitivity to the shared control reference",
            caption = paste(c(markers, note), collapse = " "))
}

sc_plot_observed_reconstructed <- function(tables, meta, opts) {
  data <- sc_panel_table(
    tables, "reconstruction",
    c("coordinate", "source", "observed", "reconstructed", "baseline", "panel", "independent")
  )
  validated <- as.logical(data$independent)
  data <- data[!is.na(validated) & validated & is.finite(data$observed) &
                 is.finite(data$reconstructed), , drop = FALSE]
  if (!nrow(data)) stop("No compatible independent reporter measurements and predictions were saved.", call. = FALSE)
  if (!identical(opts$view, "all-sources") && any(data$source == "overall")) {
    data <- data[data$source == "overall", , drop = FALSE]
  }
  data$source <- sc_panel_source(data$source)
  panel_labels <- c(faithful = "Attribution only", reconstruction = "Reconstruction only",
                    joint = "Joint candidate")
  code <- unname(panel_labels[tolower(data$panel)])
  data$panel <- ifelse(is.na(code), as.character(data$panel), code)
  data$improvement <- sc_panel_optional(data, "improvement", NA_real_)
  curves <- rbind(
    transform(data, series = "Selected panel", predicted = reconstructed),
    transform(data[is.finite(data$baseline), , drop = FALSE], series = "Design baseline", predicted = baseline)
  )
  curves$series <- factor(curves$series, levels = c("Selected panel", "Design baseline"))
  guides <- unique(data[is.finite(data$improvement), c("comparison", "panel", "source", "improvement"), drop = FALSE])
  if (nrow(guides)) {
    groups <- interaction(guides$comparison, guides$panel, guides$source, drop = TRUE)
    guides <- guides[!(duplicated(groups) | duplicated(groups, fromLast = TRUE)), , drop = FALSE]
  }
  guides$label <- if (nrow(guides)) {
    paste(scales::label_percent(accuracy = .1)(guides$improvement), "error reduction")
  } else character()
  # Limits are shared across both axes so the identity line retains a 45° slope.
  limits <- range(c(0, curves$observed, curves$predicted), finite = TRUE)
  pad <- max(diff(limits) * .07, 1e-6)
  limits <- limits + c(-pad, pad)
  p <- ggplot(curves, aes(observed, predicted, color = series, shape = series)) +
    geom_abline(slope = 1, intercept = 0, color = SC_NEUTRAL, linetype = "dashed", linewidth = .48) +
    geom_segment(data = data[is.finite(data$baseline), , drop = FALSE],
                 aes(x = observed, xend = observed, y = baseline, yend = reconstructed),
                 inherit.aes = FALSE, color = SC_NEUTRAL, alpha = .24, linewidth = .42) +
    geom_point(size = 2.2) +
    geom_text(data = guides, aes(x = -Inf, y = Inf, label = label), inherit.aes = FALSE,
              hjust = -.08, vjust = 1.5, size = sc_text_size(opts)) +
    scale_color_manual(values = sc_colors(meta, "reporter_series", levels(curves$series)), name = NULL) +
    scale_shape_manual(values = c("Selected panel" = 16, "Design baseline" = 1), name = NULL) +
    scale_x_continuous(n.breaks = 4) +
    scale_y_continuous(n.breaks = 4) +
    coord_equal(xlim = limits, ylim = limits, expand = FALSE) +
    theme_scdecode(opts$base_size) +
    labs(x = "Observed", y = "Predicted")
  facets <- c(if(length(unique(data$comparison)) > 1L) "comparison", "panel",
              if(length(unique(data$source)) > 1L || !identical(unique(data$source), "Overall")) "source")
  p <- p + facet_wrap(facets)
  sc_labels(p, opts, "Held-out reporter discordance", caption = "Coordinates use the frozen scDECODE metric.")
}

sc_support_category <- function(status) {
  key <- gsub("[_-]", " ", tolower(as.character(status)))
  result <- rep("Supported", length(status))
  result[grepl("limited|low support|insufficient|min donors|no donors", key)] <- "Insufficient sampling"
  result[grepl("unsupported|not identif|unidentif|unavailable", key)] <- "Unsupported molecular estimate"
  result[grepl("unresolved|ambiguous|unmatched", key)] <- "Unresolved state"
  result[grepl("undetected|not detected|zero detections", key)] <- "Undetected state"
  result[grepl("missing|unknown|not recorded", key) | is.na(key)] <- "Missing support information"
  result[grepl("genuine zero|true zero|observed zero|practical absence", key)] <- "Observed zero or practical absence"
  result
}

sc_plot_support_missingness <- function(tables, meta, opts) {
  data <- sc_panel_table(tables, "support", c("cell_type", "state", "species", "condition", "donors", "status"))
  data$cells <- sc_panel_optional(data, "cells", NA_real_)
  data$cell_count_scope <- sc_panel_optional(data, "cell_count_scope", "state")
  data$molecular_donors <- sc_panel_optional(data, "molecular_donors", NA_real_)
  data$category <- sc_support_category(data$status)
  data$condition <- factor(data$condition, levels = unique(c("Control", "Disease", as.character(data$condition))))
  data$arm <- paste(data$species, data$condition, sep = "\n")
  arm_order <- order(data$species, data$condition)
  data$arm <- factor(data$arm, levels = unique(data$arm[arm_order]))
  data$state <- as.character(data$state)
  data$state <- ifelse(is.na(data$state) | !nzchar(data$state), "(cell type)", data$state)
  display_type <- gsub("_", " ", data$cell_type)
  display_type[data$cell_type == "__unresolved_type__"] <- "Unresolved cell type"
  display_state <- gsub("^[^:]+::", "", data$state)
  display_state <- gsub("::", " / ", display_state, fixed = TRUE)
  display_state <- gsub("_", " ", display_state, fixed = TRUE)
  display_state[data$state == "__unresolved__"] <- "Unresolved state"
  data$context <- ifelse(data$state == data$cell_type, display_type,
                         paste(display_type, display_state, sep = "  /  "))
  data$context <- factor(data$context, levels = rev(unique(data$context)))
  data$color_value <- ifelse(data$category %in% c("Supported", "Observed zero or practical absence"),
                             data$donors, NA_real_)
  codes <- c("Supported" = "", "Unsupported molecular estimate" = "M",
             "Unresolved state" = "U", "Insufficient sampling" = "L", "Undetected state" = "N",
             "Missing support information" = "?", "Observed zero or practical absence" = "Z")
  data$label <- ifelse(is.finite(data$donors),
                        format(data$donors, big.mark = ",", trim = TRUE), "\u2014")
  molecular_known <- is.finite(data$molecular_donors)
  data$label[molecular_known] <- paste0(data$label[molecular_known], " / ",
                                      format(data$molecular_donors[molecular_known], trim = TRUE))
  well_observed <- is.finite(data$cells)
  scope <- ifelse(data$cell_count_scope %in% c("parent", "parent_type"), "p", "")
  data$label[well_observed] <- paste0(data$label[well_observed], " (",
                                    format(data$cells[well_observed], big.mark = ",", trim = TRUE),
                                    scope[well_observed], ")")
  flagged <- data$category != "Supported"
  labels <- unname(codes[data$category])
  practical <- grepl("practical[ _-]absence", tolower(as.character(data$status)))
  labels[practical] <- "A"
  data$label[flagged] <- paste(data$label[flagged], labels[flagged])
  definitions <- c(M = "molecular estimate unavailable", U = "unresolved", L = "limited sampling",
                   N = "undetected", "?" = "support information missing", Z = "observed zero",
                   A = "practical absence")
  included <- intersect(names(definitions), labels[flagged])
  key <- if (length(included)) paste(sprintf("%s = %s", included, unname(definitions[included])),
                                      collapse = ", ") else NULL
  rows <- tapply(data$context, data$comparison, function(x) length(unique(x)))
  height <- if (is.null(opts$height)) 5.5 else opts$height
  label_size <- min(sc_text_size(opts), height * 13 / (max(rows) * length(rows)))
  hues <- sc_sequential()[1:6]
  max_count <- max(c(1, data$color_value), na.rm = TRUE)
  count_breaks <- seq(0, max_count, by = max(1, ceiling(max_count / 6)))
  p <- ggplot(data, aes(arm, context)) +
    geom_tile(aes(fill = color_value), color = "white", linewidth = .85) +
    geom_tile(data = data[flagged, , drop = FALSE], aes(linetype = category),
              fill = NA, color = SC_NEUTRAL, linewidth = .45, width = .94, height = .94) +
    geom_text(aes(label = label), size = label_size,
              lineheight = .88, color = "#222222") +
    scale_fill_gradientn(colours = hues, name = "Replicates", limits = c(0, max_count),
                         breaks = count_breaks,
                         na.value = scales::alpha(SC_NEUTRAL, .24)) +
    scale_linetype_manual(values = c("Unsupported molecular estimate" = "longdash",
                                      "Unresolved state" = "dotted", "Insufficient sampling" = "dashed",
                                      "Undetected state" = "dotdash",
                                      "Missing support information" = "blank",
                                      "Observed zero or practical absence" = "dotdash"),
                           guide = "none") +
    facet_wrap(vars(comparison), scales = "free", ncol = 1L) +
    theme_scdecode(opts$base_size) +
    theme(panel.grid = element_blank(), axis.ticks = element_blank()) +
    labs(x = NULL, y = "Cell type and state")
  sc_labels(p, opts, "Biological-replicate support and missingness",
            caption = paste("Replicates / molecular-support replicates (captured cells).",
                            if (any(nzchar(scope))) "p = parent-type cells." else NULL,
                            if (!is.null(key)) paste0(key, ".") else NULL))
}
