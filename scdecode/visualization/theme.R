SC_NEUTRAL <- "#B8BEC4"
SC_INK <- "#222B31"
SC_SOURCES <- c("composition", "state", "mean", "variability", "dependence")
SC_BLUE <- "#39A2CE"
SC_PINK <- "#D8197E"
SC_SMALL_PALETTES <- list(
  SC_BLUE,
  c(SC_BLUE, SC_BLUE),
  c("#9EC9E2", "#E893B5", SC_BLUE),
  c("#9EC9E2", "#E893B5", SC_BLUE, SC_PINK),
  c("#9EC9E2", "#E893B5", SC_BLUE, SC_PINK, "#000000")
)

sc_clean_text <- function(value) gsub("[[:space:]]*\u00b7[[:space:]]*", ", ", value)

sc_text_size <- function(opts) {
  base <- if (is.null(opts$base_size)) 11 else opts$base_size
  (8 / 11) * base / ggplot2::.pt
}

theme_scdecode <- function(base_size = 11) {
  ggplot2::theme_minimal(base_size = base_size, base_family = "sans") +
    ggplot2::theme(
      plot.title = ggplot2::element_text(face = "bold", size = base_size * 13 / 11,
                                        colour = SC_INK, margin = ggplot2::margin(b = 4)),
      plot.subtitle = ggplot2::element_text(size = base_size * 9 / 11, colour = "#4A535B",
                                            margin = ggplot2::margin(b = 5)),
      plot.caption = ggplot2::element_text(size = base_size * 9 / 11, colour = "#4A535B", hjust = 0,
                                          margin = ggplot2::margin(t = 5)),
      plot.title.position = "plot", plot.caption.position = "plot",
      panel.grid.minor = ggplot2::element_blank(),
      panel.grid.major = ggplot2::element_line(colour = "#EDF0F2", linewidth = 0.25),
      axis.text = ggplot2::element_text(size = base_size * 9 / 11, colour = SC_INK),
      axis.title = ggplot2::element_text(size = base_size * 10 / 11, colour = SC_INK),
      strip.text = ggplot2::element_text(size = base_size * 9 / 11, face = "bold", colour = SC_INK),
      strip.background = ggplot2::element_rect(fill = "#F1F3F4", colour = NA),
      legend.title = ggplot2::element_text(size = base_size * 9 / 11, face = "bold"),
      legend.text = ggplot2::element_text(size = base_size * 9 / 11),
      legend.key.height = grid::unit(0.85, "lines"),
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
    caption = wrapper(if (is.null(opts$caption)) caption else opts$caption, gg_width)
  )
  if (!is.null(opts$x_label)) p <- p + ggplot2::labs(x = sc_clean_text(opts$x_label))
  if (!is.null(opts$y_label)) p <- p + ggplot2::labs(y = sc_clean_text(opts$y_label))
  p
}

sc_diverging <- function() c(SC_BLUE, "#FAFAFA", SC_PINK)
sc_sequential <- function() grDevices::colorRampPalette(c("#EDF6FA", SC_BLUE))(9)

sc_palette <- function(values, key) {
  values <- unique(as.character(values))
  values <- values[!is.na(values) & nzchar(values)]
  neutral <- grepl("unresolved|missing|unsupported|unmatched • none|unavailable",
                   values, ignore.case = TRUE)
  chromatic <- values[!neutral]
  if (!length(values)) return(stats::setNames(character(), character()))
  n <- length(chromatic)
  base <- if (n == 0) character() else if (n <= 5) SC_SMALL_PALETTES[[n]] else
    RColorBrewer::brewer.pal(min(12, n), "Paired")
  mapped <- stats::setNames(rep(SC_NEUTRAL, length(values)), values)
  selected <- head(chromatic, length(base))
  mapped[selected] <- base[seq_along(selected)]
  mapped
}

sc_colors <- function(meta, key, values) {
  values <- unique(as.character(values))
  values <- values[!is.na(values) & nzchar(values)]
  known <- names(unlist(meta$palettes[[key]], use.names = TRUE))
  colors <- sc_palette(c(intersect(known, values), setdiff(values, known)), key)[values]
  if (is.environment(meta$used_colors)) {
    previous <- meta$used_colors[[key]]
    meta$used_colors[[key]] <- c(previous[!names(previous) %in% values], colors)
  }
  colors
}
