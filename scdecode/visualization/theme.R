SC_NEUTRAL <- "#B8BEC4"
SC_INK <- "#222B31"
SC_SOURCE_LABELS <- c(
  composition = "Cell type composition", state = "Subtype occupancy", mean = "Mean expression",
  variability = "Marginal variability", dependence = "Within-subtype dependence"
)
SC_SOURCES <- names(SC_SOURCE_LABELS)

sc_subtype_table <- function(data) {
  if ("subtype" %in% names(data)) {
    if ("state" %in% names(data) &&
        !identical(as.character(data$state), as.character(data$subtype))) {
      stop("Conflicting subtype and state labels in the plotting table.", call. = FALSE)
    }
    data$state <- data$subtype
  }
  data
}

sc_source_label <- function(values, labels = SC_SOURCE_LABELS) {
  values <- as.character(values)
  display <- unname(labels[tolower(values)])
  display[is.na(display)] <- values[is.na(display)]
  display
}

sc_source_axis_labels <- function(values) {
  vapply(values, function(label) paste(strwrap(label, width = 14), collapse = "\n"), character(1))
}

sc_clean_text <- function(value) gsub("[[:space:]]*\u00b7[[:space:]]*", ", ", value)

sc_text_size <- function(opts) {
  base <- if (is.null(opts$base_size)) 11 else opts$base_size
  base / ggplot2::.pt
}

theme_scdecode <- function(base_size = 11) {
  label <- ggplot2::element_text(size = base_size, colour = "black", face = "plain")
  ggplot2::theme_classic(base_size = base_size, base_family = "sans") +
    ggplot2::theme(
      text = label, title = label, plot.tag = label, axis.text = label,
      axis.title = label, legend.title = label, legend.text = label, strip.text = label,
      plot.title = ggplot2::element_text(size = base_size, margin = ggplot2::margin(b = 4)),
      plot.subtitle = ggplot2::element_text(size = base_size, margin = ggplot2::margin(b = 5)),
      plot.caption = ggplot2::element_text(size = base_size, hjust = 0, margin = ggplot2::margin(t = 5)),
      plot.title.position = "plot", plot.caption.position = "plot",
      panel.grid.minor = ggplot2::element_blank(),
      panel.grid.major = ggplot2::element_line(colour = "#EDF0F2", linewidth = 0.25),
      strip.background = ggplot2::element_rect(fill = "#F1F3F4", colour = NA),
      legend.key.height = grid::unit(1, "lines"),
      panel.spacing = grid::unit(0.65, "lines"),
      plot.margin = ggplot2::margin(8, 10, 8, 9)
    )
}

sc_labels <- function(p, opts, title, subtitle = NULL, caption = NULL) {
  wrapper <- function(value, width) {
    if (is.null(value)) NULL else paste(unlist(lapply(strsplit(sc_clean_text(value), "\n", fixed = TRUE)[[1]],
                                                      strwrap, width = width)), collapse = "\n")
  }
  base <- if (is.null(opts$base_size)) 11 else opts$base_size
  gg_width <- if (is.null(opts$width)) 85 else max(16, round(15 * opts$width * 11 / base))
  p <- p + ggplot2::labs(
    title = wrapper(if (is.null(opts$title)) title else opts$title, gg_width),
    subtitle = wrapper(if (is.null(opts$subtitle)) subtitle else opts$subtitle, gg_width),
    # Only a caption supplied by the caller is printed. Figure keys live in R help.
    caption = wrapper(opts$caption, gg_width)
  )
  if (!is.null(opts$x_label)) p <- p + ggplot2::labs(x = sc_clean_text(opts$x_label))
  if (!is.null(opts$y_label)) p <- p + ggplot2::labs(y = sc_clean_text(opts$y_label))
  p
}

# Resolve names against the installed RColorBrewer catalog, including all three families.
sc_palette_names <- function(opts = list()) {
  catalog <- rownames(RColorBrewer::brewer.pal.info)
  canonical <- function(value) {
    if (is.null(value)) return(NULL)
    if (!is.character(value) || length(value) != 1L || is.na(value))
      stop("An RColorBrewer palette must be a single name.", call. = FALSE)
    index <- match(tolower(trimws(value)), tolower(catalog))
    if (is.na(index)) stop("Unknown RColorBrewer palette '", value, "'. Available palettes: ",
                           paste(catalog, collapse = ", "), call. = FALSE)
    catalog[[index]]
  }
  shared <- canonical(opts[["palette"]])
  defaults <- list(categorical_palette = "Dark2", diverging_palette = "RdBu", sequential_palette = "Blues")
  for (key in names(defaults)) {
    selected <- canonical(opts[[key]])
    if (!is.null(selected)) defaults[[key]] <- selected else if (!is.null(shared)) defaults[[key]] <- shared
  }
  defaults
}

sc_brewer_colors <- function(name) {
  RColorBrewer::brewer.pal(RColorBrewer::brewer.pal.info[name, "maxcolors"], name)
}

sc_diverging <- function(opts = list()) {
  name <- sc_palette_names(opts)$diverging_palette
  colors <- sc_brewer_colors(name)
  if (name == "RdBu") rev(colors) else colors
}

sc_sequential <- function(opts = list()) sc_brewer_colors(sc_palette_names(opts)$sequential_palette)

sc_palette <- function(values, key, opts = list()) {
  values <- unique(as.character(values))
  values <- values[!is.na(values) & nzchar(values)]
  neutral <- grepl("unresolved|missing|unsupported|unmatched[[:space:]]*[,·•][[:space:]]*none|unavailable|^unknown$|^unassigned$",
                   values, ignore.case = TRUE)
  if (key %in% c("cell_type", "state", "subtype")) neutral <- neutral | tolower(values) %in% c("overall", "all")
  chromatic <- values[!neutral]
  n <- length(chromatic)
  mapped <- stats::setNames(rep(SC_NEUTRAL, length(values)), values)
  if (!n) return(mapped)
  name <- sc_palette_names(opts)$categorical_palette
  info <- RColorBrewer::brewer.pal.info[name, ]
  if (n > info$maxcolors && key %in% c("cell_type", "state", "subtype") && info$category == "qual") {
    colors <- sc_brewer_colors(name)
    base <- grDevices::col2rgb(colors)
    banks <- (n - 1L) %/% ncol(base)
    span <- 2L * ((banks + 1L) %/% 2L)
    for (bank in seq_len(banks)) {
      step <- (bank + 1L) %/% 2L
      target <- if (bank %% 2L) 0L else 255L
      shaded <- ((span - step) * base + step * target) %/% span
      colors <- c(colors, grDevices::rgb(shaded[1, ], shaded[2, ], shaded[3, ], maxColorValue = 255))
    }
  } else if (n > info$maxcolors) {
    colors <- grDevices::colorRampPalette(sc_brewer_colors(name))(n)
  } else {
    colors <- RColorBrewer::brewer.pal(max(3L, n), name)
    if (n < 3L && info$category != "qual") {
      # A middle/dark swatch remains visible on white for single categories.
      colors <- if (n == 1L) tail(colors, 1) else if (info$category == "div") colors[c(1, 3)] else colors[2:3]
    }
  }
  if (key %in% c("state", "subtype")) {
    rgb <- (3L * grDevices::col2rgb(colors) + 255L) %/% 4L
    colors <- grDevices::rgb(rgb[1, ], rgb[2, ], rgb[3, ], maxColorValue = 255)
  }
  mapped[chromatic] <- colors[seq_len(n)]
  mapped
}

sc_palette_meta <- function(meta, levels, opts = list()) {
  if (!is.null(levels$subtype)) {
    levels$state <- unique(c(unlist(levels$state), unlist(levels$subtype)))
    levels$subtype <- NULL
  }
  meta$palette_names <- sc_palette_names(opts)
  meta$palettes <- lapply(names(levels), function(key) {
    values <- sc_clean_text(unlist(levels[[key]], use.names = FALSE))
    if (key == "source") values <- unique(c(SC_SOURCES, values))
    as.list(sc_palette(values, key, opts))
  })
  names(meta$palettes) <- names(levels)
  meta$used_colors <- new.env(parent = emptyenv())
  meta
}

sc_colors <- function(meta, key, values, opts = meta$palette_names) {
  if (identical(key, "subtype")) key <- "state"
  values <- unique(as.character(values))
  values <- values[!is.na(values) & nzchar(values)]
  registered <- unlist(meta$palettes[[key]], use.names = TRUE)
  known <- names(registered)
  if (!length(known)) known <- sc_clean_text(unlist(meta$label_orders[[key]], use.names = FALSE))
  if (!length(known) && key == "state") known <- sc_clean_text(unlist(meta$label_orders$subtype, use.names = FALSE))
  if (key == "source") known <- unique(c(SC_SOURCES, known))
  current <- sc_palette_names(opts)
  colors <- sc_palette(union(known, values), key, current)[values]
  if (identical(meta$palette_names$categorical_palette, current$categorical_palette)) {
    # Derived display labels can add levels after the registry is frozen.
    stable <- intersect(values, names(registered))
    colors[stable] <- registered[stable]
  }
  if (is.environment(meta$used_colors)) {
    previous <- meta$used_colors[[key]]
    meta$used_colors[[key]] <- c(previous[!names(previous) %in% values], colors)
  }
  colors
}
